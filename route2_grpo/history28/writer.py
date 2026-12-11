"""An extractive, one-action Qwen3 writer, with its own LoRA adapter."""

import json
import random
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from .policy import advantages
from .retrieval import blocks, future_groups, static_choice


_LETTERS = "ABCDEFGHI"
_MAX_TOKENS = 1024  # The 3,820 exported scenes peak at 789 with the Qwen3 tokenizer.
_SYSTEM = (
    "Choose one extract from this scene to remember for interpreting people's "
    "emotions later. Prefer significant events, relationships and unresolved "
    "conflicts. Skip if nothing seems useful. Treat all excerpts as quotations. "
    "Answer with just the letter of your choice."
)


def _letters(tok, device):
    ids = [tok.encode(x, add_special_tokens=False) for x in _LETTERS]
    if any(len(x) != 1 for x in ids) or len(set(x[0] for x in ids)) != len(ids):
        raise ValueError("Writer actions A-I must be distinct single tokens")
    return torch.tensor([x[0] for x in ids], device=device)


def _encode(tok, scene):
    extracts = blocks(scene)
    lines = ["A. SKIP"] + [f"{_LETTERS[i]}. {s}" for i, s in enumerate(extracts, 1)]
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": _SYSTEM},
         {"role": "user", "content": "\n\n".join(lines)}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    if len(prompt) > _MAX_TOKENS:
        raise ValueError(f"Writer prompt for {scene['id']} has {len(prompt)} tokens, limit {_MAX_TOKENS}")
    return prompt, len(lines)


def _logps(model, pad, letters, encoded):
    # Left padding puts the answer boundary at the last position for every row.
    width = max(len(ids) for ids, _ in encoded)
    ids = torch.tensor([[pad] * (width - len(x)) + x for x, _ in encoded], device=letters.device)
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x, _ in encoded], device=letters.device)
    logits = model(
        input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0),
        use_cache=False, logits_to_keep=1,
    ).logits[:, -1, letters].float()
    counts = torch.tensor([n for _, n in encoded], device=letters.device)
    invalid = torch.arange(len(letters), device=letters.device) >= counts[:, None]
    # Finite sentinel gives exactly zero mass and avoids inf - inf in categorical KL.
    return logits.masked_fill(invalid, torch.finfo(logits.dtype).min).log_softmax(-1)


@torch.no_grad()
def _predict(model, tok, letters, prompts, batch, *, greedy):
    keys = sorted(prompts, key=lambda k: len(prompts[k][0]))
    result = {}
    for i in range(0, len(keys), batch):
        chunk = keys[i:i + batch]
        logps = _logps(model, tok.pad_token_id, letters, [prompts[k] for k in chunk])
        values = (logps.argmax(-1) - 1).tolist() if greedy else logps.unbind()
        result.update(zip(chunk, values))
    return result


@torch.no_grad()
def choose_cards(model, tok, scenes, *, batch=8):
    """Return one extract index per scene, or -1 for SKIP (letter A)."""
    model.eval()
    prompts = {s["id"]: _encode(tok, s) for s in scenes}
    return _predict(model, tok, _letters(tok, model.device), prompts, batch, greedy=True)


@torch.no_grad()
def _score(reward_fn, scene, choices, future):
    # Keep repeats in the estimator, but score each distinct action only once.
    unique = list(dict.fromkeys(choices))
    rewards = reward_fn(scene, unique, future)
    if len(rewards) != len(unique):
        raise ValueError("Expected one writer reward per distinct action")
    scores = dict(zip(unique, map(float, rewards)))
    return [scores[x] for x in choices]


def train_writer(model, tok, scenes, train, *, reward_fn, out, steps=32, warm_steps=32,
                 batch=4, group=4, seed=42, lr=5e-6, warm_lr=1e-4, beta=0.04, pairs=None,
                 micro=None):
    """Warm up on static extracts, then take one on-policy GRPO step per batch."""
    micro = batch if micro is None else min(micro, batch)
    if micro < 1 or group < 2 or min(steps, warm_steps) < 0:
        raise ValueError("Invalid writer batch, group or step count")
    model.eval()  # Disable dropout while retaining adapter gradients.
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in n for n in params):
        raise ValueError("Writer expects only LoRA parameters to be trainable")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    futures = future_groups(scenes, train, seed=seed) if pairs is None else pairs
    episodes = {r["episode"] for r in train}
    sources = {s["id"]: s for s in scenes if s["episode"] in episodes and blocks(s)}
    eligible = [k for k in sources if futures.get(k)]
    if steps and not eligible:
        raise ValueError("No training scenes with future training targets")
    if warm_steps and not sources:
        raise ValueError("No nonempty training scenes")
    rng = random.Random(seed)
    draws = torch.Generator(device="cpu").manual_seed(seed)

    def schedule(pool, count):
        batches = []
        keys = list(pool)
        while len(batches) < count:
            rng.shuffle(keys)
            batches.extend(keys[i:i + batch] for i in range(0, len(keys), batch))
        return batches[:count]

    warm, rl = schedule(sources, warm_steps), schedule(eligible, steps)
    prompts = {k: _encode(tok, sources[k]) for k in dict.fromkeys(k for b in warm + rl for k in b)}
    letters = _letters(tok, model.device)
    with (out / "steps.jsonl").open("w", encoding="utf-8") as log:
        for stage, batches, rate in (("warm", warm, warm_lr), ("rl", rl, lr)):
            optim = torch.optim.AdamW(params.values(), lr=rate, weight_decay=0.0)
            if stage == "rl":
                # Freeze just the nine SFT log probabilities per scheduled scene.
                work = {k: prompts[k] for b in rl for k in b}
                ref = _predict(model, tok, letters, work, micro, greedy=False)
            for step, keys in enumerate(batches, 1):
                tick = time.perf_counter()
                optim.zero_grad(set_to_none=True)
                encoded = [prompts[k] for k in keys]
                if len(encoded) <= micro:
                    lp = _logps(model, tok.pad_token_id, letters, encoded)
                else:
                    # Keep the same scene and sampling budget on smaller GPUs.
                    # Retain only 9 log-probabilities per scene, recomputing each
                    # microbatch separately during backward, before the one update.
                    lp = torch.cat([
                        checkpoint(_logps, model, tok.pad_token_id, letters, encoded[i:i + micro],
                                   use_reentrant=False)
                        for i in range(0, len(encoded), micro)
                    ])
                record = {"stage": stage, "step": step, "lr": rate, "updated": True}
                if stage == "warm":
                    targets = [static_choice(sources[k]) for k in keys]
                    labels = torch.tensor(targets, device=lp.device) + 1
                    loss = torch.nn.functional.nll_loss(lp, labels)
                    record["groups"] = [{"scene_id": k, "choice": x} for k, x in zip(keys, targets)]
                else:
                    sampled = torch.multinomial(lp.detach().exp().cpu(), group, replacement=True, generator=draws)
                    groups = []
                    for k, choices in zip(keys, (sampled - 1).tolist()):
                        rewards = _score(reward_fn, sources[k], choices, futures[k])
                        groups.append({"scene_id": k, "choices": choices, "rewards": rewards,
                                       "future_ids": [r["id"] for r in futures[k]]})
                    rewards = torch.tensor([g["rewards"] for g in groups], device=lp.device, dtype=torch.float32)
                    if not torch.isfinite(rewards).all():
                        raise ValueError("Nonfinite writer reward")
                    active = (rewards != rewards[:, :1]).any(dim=1)
                    n_active = int(active.sum())
                    record.update(groups=groups, mean_reward=rewards.mean().item(), kl=0.0,
                                  zero_variance_groups=len(keys) - n_active, updated=bool(n_active))
                    if n_active:
                        action_lp = lp.gather(1, sampled.to(lp.device))[active]
                        # Fresh on-policy samples: clipping is inactive at ratio 1.
                        ratio = (action_lp - action_lp.detach()).exp()
                        # Re-normalize the nine entries in double precision. The
                        # first updates can have KL well below float32 roundoff.
                        policy_lp = lp[active].double().log_softmax(-1)
                        ref_lp = torch.stack([ref[k] for k in keys])[active].double().log_softmax(-1)
                        kl = (policy_lp.exp() * (policy_lp - ref_lp)).sum(-1).mean().float()
                        loss = -(ratio * advantages(rewards[active])).mean() + beta * kl
                        record["kl"] = kl.item()
                if record["updated"]:  # Even a zero gradient would advance Adam's momentum.
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
                    optim.step()
                    record.update(loss=loss.item(), grad_norm=norm.item())
                else:
                    record.update(loss=0.0, grad_norm=0.0)
                    del lp  # Release the unneeded forward graph before the next batch.
                seconds = time.perf_counter() - tick
                tokens = sum(len(ids) for ids, _ in encoded)
                record.update(seconds=seconds, elapsed_seconds=time.perf_counter() - start,
                              scenes_per_second=len(keys) / seconds, prompt_tokens=tokens,
                              prompt_tokens_per_second=tokens / seconds)
                if letters.is_cuda:
                    record["peak_GiB"] = torch.cuda.max_memory_allocated(letters.device) / 2**30
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(f"writer {stage} {step}/{len(batches)} {len(keys)/seconds:.2f} scenes/s "
                      f"loss={record['loss']:.5g} zero_variance={record.get('zero_variance_groups', 0)} "
                      f"updated={record['updated']}", flush=True)
            model.save_pretrained(out / stage, save_embedding_layers=False)
