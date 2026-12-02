"""Online fold-isolated GRPO for the two-step recognizer and its independent dialog-only control."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import gc
import itertools
import math
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory
from typing import Any, Literal

FRIENDS = Path(__file__).resolve().parents[2]
if str(FRIENDS) not in sys.path:
    sys.path.insert(0, str(FRIENDS))

from memory_engine.prompts import EMOTIONS
from memory_engine.store import _directory_lock
from route2_grpo.models import recognizer as rec
from route2_grpo.models.scorer import (
    _cast_trainable_params_to_fp32,
    disable_backbone_training_hooks,
    load_fp32_adapter,
)
from route2_grpo.protocol.episode_manifest import digest, file_hash, read_json, require, write_json
from route2_grpo.training import infer_recognizer_oof as infer
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic
from route2_grpo.training.export_recognizer_bundle import EVAL, SNAPSHOT, VAULT, FROZEN_SHA256, RECOGNIZER, verify_frozen
from route2_grpo.training.train_recognizer_sft import MODEL, _validation_logits, select_training_rows
from route2_grpo.training.train_scorer import StandaloneGoldVault, seed_everything


def compute_class_weights(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    counts = Counter(r["gold_emotion"] for r in rows)
    require(counts and counts.keys() <= set(EMOTIONS), "Expected training rows with known emotions")
    scale = len(counts) / sum(1 / n for n in counts.values())
    return {label: scale / count for label, count in counts.items()}


def compute_recognizer_reward(pred_emotion, gold_emotion, *, searched: bool, r1_action: str,
                              r1_strict_ok: bool, r2_strict_ok: bool | None,
                              reward_mode: Literal["accuracy", "class_balanced"] = "accuracy",
                              class_weights: Mapping[str, float] | None = None,
                              lambda_bad: float = 1., lambda_search: float = 0.) -> dict[str, Any]:
    require(gold_emotion in EMOTIONS and reward_mode in ("accuracy", "class_balanced"), "Invalid reward settings")
    weight = 1.
    if reward_mode == "class_balanced":
        require(class_weights is not None and gold_emotion in class_weights, "Missing training-fold class weight")
        weight = class_weights[gold_emotion]
    invalid = r1_action == "invalid" or pred_emotion not in EMOTIONS
    correct = pred_emotion == gold_emotion
    reward = weight * correct - lambda_bad * invalid - lambda_search * searched
    return dict(reward=reward, correct=correct, invalid=invalid, searched=searched,
                format_ok=bool(r1_strict_ok and (not searched or r2_strict_ok)))


def compute_group_advantages(rewards: Sequence[float], *, mode: Literal["dr_grpo", "grpo_std"] = "dr_grpo",
                             eps: float = 1e-6) -> list[float]:
    require(len(rewards) > 0 and mode in ("dr_grpo", "grpo_std") and eps > 0, "Invalid advantage settings")
    if min(rewards) == max(rewards):
        return [0.] * len(rewards)
    mean = math.fsum(rewards) / len(rewards)
    centered = [r - mean for r in rewards]
    if mode == "dr_grpo":
        return centered
    std = math.sqrt(math.fsum(x * x for x in centered) / len(rewards))
    return [x / max(std, eps) for x in centered]


def build_rollout_training_sample(tokenizer, messages, *, tools, max_seq_len=12288) -> dict[str, Any]:
    return rec.build_sft_token_labels(tokenizer, messages, tools=tools, max_seq_len=max_seq_len)


def load_policy_and_ref_peft(base_path, policy_adapter_dir, ref_adapter_dir):
    import torch
    from peft import LoraConfig, PeftModelForCausalLM
    from transformers import AutoModelForCausalLM

    class PolicyAndReference(PeftModelForCausalLM):
        def set_adapter(self, adapter_name):
            # PEFT 0.14 normally makes any newly selected adapter trainable.
            super().set_adapter(adapter_name)
            for key, param in self.named_parameters():
                param.requires_grad_(adapter_name == "policy" and ".policy." in key)

    cuda = torch.cuda.is_available()
    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16 if cuda else torch.float32,
                                              attn_implementation="sdpa").to("cuda" if cuda else "cpu")
    base.requires_grad_(False)
    config = LoraConfig.from_pretrained(policy_adapter_dir)
    config.inference_mode = False
    model = PolicyAndReference(base, config, adapter_name="policy")
    load_fp32_adapter(model, policy_adapter_dir, "policy", is_trainable=True)
    load_fp32_adapter(model, ref_adapter_dir, "sft_ref", is_trainable=False)
    model.set_adapter("policy")
    _cast_trainable_params_to_fp32(model)
    return model.eval()


def compute_sequence_token_logprobs(model, input_ids, attention_mask, labels, *, chunk_size=128):
    """Shifted [batch, length-1] log probabilities, zero outside supervised positions.

    Run the Qwen decoder once. Apply the vocabulary head only to selected hidden
    states. During backward, recompute each head chunk to bound saved FP32 tensors.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    require(chunk_size > 0 and input_ids.shape == attention_mask.shape == labels.shape, "Invalid token batch")
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    targets = labels[:, 1:]
    mask = (targets != -100) & attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()
    selected = hidden[:, :-1][mask]
    output = hidden.new_zeros(targets.shape, dtype=torch.float32)
    if not selected.numel():
        return output

    def score(states, ids):
        logits = base.get_output_embeddings()(states).float()
        return logits.log_softmax(-1).gather(-1, ids[:, None]).squeeze(-1)

    values = []
    for states, ids in zip(selected.split(chunk_size), targets[mask].split(chunk_size), strict=True):
        if torch.is_grad_enabled() and selected.requires_grad:
            values.append(checkpoint(score, states, ids, use_reentrant=False))
        else:
            values.append(score(states, ids))
    return output.masked_scatter(mask, torch.cat(values))


def _objective(new_logprobs, old_logprobs, ref_logprobs, advantages, mask, clip_eps, beta_kl):
    import torch
    require(new_logprobs.shape == old_logprobs.shape == ref_logprobs.shape == mask.shape, "Logprob shape mismatch")
    mask = mask.bool()
    # Mask before exponentiation so even extreme padding values have zero gradient.
    new = new_logprobs.masked_fill(~mask, 0.)
    ratio = (new - old_logprobs.detach().masked_fill(~mask, 0.)).exp()
    diff = ref_logprobs.detach().masked_fill(~mask, 0.) - new
    kl = diff.expm1() - diff
    advantage = torch.as_tensor(advantages, dtype=new.dtype, device=new.device).detach()
    if advantage.ndim == new.ndim - 1:
        advantage = advantage.unsqueeze(-1)
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage)
    counts = mask.sum(-1)
    require(bool((counts > 0).all()), "Empty assistant token mask")
    def reduce(values):
        return (values.masked_fill(~mask, 0.).sum(-1) / counts).mean()
    return (reduce(-surrogate + beta_kl * kl), reduce(kl.detach()),
            reduce(((ratio.detach() - 1).abs() > clip_eps).to(new.dtype)))


def compute_grpo_policy_loss(new_logprobs, old_logprobs, ref_logprobs, advantages, mask, *,
                             clip_eps=0.2, beta_kl=0.02):
    """Mean over assistant tokens per trajectory, then equal weight per trajectory."""
    return _objective(new_logprobs, old_logprobs, ref_logprobs, advantages, mask, clip_eps, beta_kl)[0]


def sample_group_rollouts(row, store, generate, *, group_size=4, mode="two_step"):
    """Sample one prompt group. generate returns raw text and the unretokenized sampled IDs per turn."""
    require(mode in ("two_step", "dialog_only") and group_size > 0, "Invalid rollout settings")
    dialog = mode == "dialog_only"
    builder = rec.build_dialog_only_inference_messages if dialog else rec.build_round1_inference_messages
    prompt = builder(row["local_dialogue"], row["target"])
    group, pending = [], []
    for _, turn in zip(range(group_size), generate([prompt] * group_size), strict=True):
        raw = turn["text"]
        first = rec.parse_dialog_only_output(raw) if dialog else rec.parse_round1_output(raw)
        searched = first["action"] == "search_memory"
        # Keep the exact sampled text (including malformed actions and JSON whitespace).
        # Qwen serializes an assistant content string verbatim before the tool observation.
        messages = prompt + [{"role": "assistant", "content": raw}]
        result = dict(messages=messages, turns=[turn], r1_raw=raw, r2_raw=None, query=first.get("query"),
                      searched=searched, r1_action=first["action"], r1_strict_ok=first["strict_format_ok"],
                      r2_strict_ok=None, pred_emotion=first["emotion"])
        if searched:
            result.update(infer.replay(row, first["query"], store))
            messages.append({"role": "tool", "name": "search_memory", "content": result["tool_output"]})
            pending.append(result)
        group.append(result)
    if pending:
        for result, turn in zip(pending, generate([r["messages"] for r in pending]), strict=True):
            raw = turn["text"]
            second = rec.parse_round2_output(raw)
            result["turns"].append(turn)
            result["messages"].append({"role": "assistant", "content": raw})
            result.update(r2_raw=raw, r2_strict_ok=second["strict_format_ok"], pred_emotion=second["emotion"])
    return group


def _generator(model, tokenizer, tools, args, *, sample=True):
    import torch
    from transformers import GenerationConfig
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    params = dict(temperature=args.temperature, top_p=args.top_p, top_k=0) if sample else {}
    config = GenerationConfig(do_sample=sample, num_beams=1, use_cache=True, eos_token_id=eos,
                              pad_token_id=tokenizer.pad_token_id, max_new_tokens=args.max_new_tokens, **params)
    def generate(conversations):
        rendered = [tokenizer.apply_chat_template(m, tools=tools, tokenize=False,
                                                  add_generation_prompt=True) for m in conversations]
        inputs = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        width = inputs.input_ids.size(1)
        require(width + args.max_new_tokens <= args.max_seq_len, "Generation exceeds max_seq_len")
        model.eval()
        with torch.inference_mode():
            tokens = model.generate(**inputs, generation_config=config)[:, width:].tolist()
        results = []
        for ids, prompt, mask in zip(tokens, inputs.input_ids.tolist(), inputs.attention_mask.tolist(), strict=True):
            end = next((i for i, t in enumerate(ids) if t in stops), len(ids))
            results.append(dict(text=tokenizer.decode(ids[:end], skip_special_tokens=False,
                                                      clean_up_tokenization_spaces=False),
                                sampled_ids=ids[:end + 1], prompt_ids=[t for t, use in zip(prompt, mask) if use]))
        return results
    return generate


def _turn_batches(tokenizer, rollout, tools, args, device):
    """Score the exact prompt_ids and sampled_ids produced by model.generate().

    Using the unretokenized sampled IDs directly avoids BPE boundary merge
    failures when high-temperature rollouts emit leading newlines or malformed tags.
    """
    import torch
    del tokenizer, tools
    batches = []
    for turn in rollout["turns"]:
        prefix = turn["prompt_ids"]
        sampled = turn["sampled_ids"]
        require(prefix and sampled and len(prefix) + len(sampled) <= args.max_seq_len,
                "Invalid generated sequence length")
        ids = torch.tensor([prefix + sampled], dtype=torch.long, device=device)
        labels = ids.clone()
        labels[:, :len(prefix)] = -100
        batches.append(dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels))
    require(batches, "Rollout produced no supervised turns")
    return batches


def _token_scores(model, batch):
    return compute_sequence_token_logprobs(model, **batch)[batch["labels"][:, 1:] != -100]


def _make_step(rows, model, tokenizer, generate, store, tools, args, weights):
    records, work = [], []
    for row in rows:
        group = sample_group_rollouts(row, store, generate, group_size=args.group_size, mode=args.mode)
        for trajectory in group:
            trajectory.update(compute_recognizer_reward(
                trajectory["pred_emotion"], row["gold_emotion"], searched=trajectory["searched"],
                r1_action=trajectory["r1_action"], r1_strict_ok=trajectory["r1_strict_ok"],
                r2_strict_ok=trajectory["r2_strict_ok"], reward_mode=args.reward_mode, class_weights=weights,
                lambda_bad=args.lambda_bad, lambda_search=args.lambda_search))
        advantages = compute_group_advantages([r["reward"] for r in group], mode=args.advantage_mode)
        skip = not any(advantages)
        for tr, advantage in zip(group, advantages, strict=True):
            tr.update(advantage=advantage, skipped_zero_variance=skip)
            batches = _turn_batches(tokenizer, tr, tools, args, model.device)
            del tr["messages"]
            tr["sampled_token_ids"] = [t["sampled_ids"] for t in tr.pop("turns")]
            work.append((tr, batches))
        records.append(dict(sample_id=row["sample_id"], fold=row["fold"], episode_group=row["episode_group"],
                            gold_emotion=row["gold_emotion"], trajectories=group))
    return records, work


def _update(model, optimizer, work, args):
    import torch
    model.eval()
    # Snapshot all old/ref probabilities before the first optimizer step. Probe
    # skipped groups too, so their logged KL is a measurement even at zero variance.
    with torch.inference_mode():
        model.set_adapter("sft_ref")
        ref = [[_token_scores(model, b).cpu() for b in batches] for _, batches in work]
        model.set_adapter("policy")
        old = [[_token_scores(model, b).cpu() for b in batches] for _, batches in work]
    active = sum(not tr["skipped_zero_variance"] for tr, _ in work)
    for epoch in range(args.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        model.train()
        # Keep the sampled and teacher-forced policies deterministic for a fixed prefix.
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()
        for (tr, batches), old_turns, ref_turns in zip(work, old, ref, strict=True):
            n_tokens = sum(x.numel() for x in old_turns)
            kl = clipped = loss_value = 0.
            for batch, previous, reference in zip(batches, old_turns, ref_turns, strict=True):
                share = previous.numel() / n_tokens
                previous, reference = previous.to(model.device), reference.to(model.device)
                update = not tr["skipped_zero_variance"]
                with torch.set_grad_enabled(update):
                    new = _token_scores(model, batch) if update or epoch else previous
                    loss, k, c = _objective(new, previous, reference, tr["advantage"],
                                            torch.ones_like(new, dtype=torch.bool), args.clip_eps, args.beta_kl)
                    if update:
                        (loss * (share / active)).backward()
                kl += share * k.item()
                clipped += share * c.item()
                loss_value += share * loss.item()
            tr.setdefault("ppo", []).append(dict(epoch=epoch + 1, kl=kl, clip_fraction=clipped, loss=loss_value))
        if active:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                          args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    return args.ppo_epochs if active else 0


def _step_metrics(records):
    trajectories = [t for r in records for t in r["trajectories"]]
    def mean(values):
        return sum(values) / len(values) if values else None
    metrics = dict(groups=len(records), reward=mean([t["reward"] for t in trajectories]),
                   search_rate=mean([t["searched"] for t in trajectories]),
                   format_rate=mean([t["format_ok"] for t in trajectories]),
                   zero_variance_groups=sum(r["trajectories"][0]["skipped_zero_variance"] for r in records))
    for key in ("kl", "clip_fraction"):
        metrics[key] = mean([epoch[key] for t in trajectories for epoch in t["ppo"]])
    for neutral, key in ((True, "gold_neutral"), (False, "gold_non_neutral")):
        hits = [t["correct"] for r in records if (r["gold_emotion"] == "neutral") == neutral for t in r["trajectories"]]
        metrics[key] = dict(count=len(hits), correct=sum(hits), accuracy=mean(hits))
    return metrics


def _checkpoint_paths(args, fold):
    name = f"checkpoint_fold{fold}"
    policy = args.sft_checkpoint or args.sft_checkpoint_dir / name
    root = args.sft_ref_dir or policy.parent
    if (root / "adapter_config.json").is_file():
        return policy, root
    reference = root / (name + "_sft_ref")
    if not reference.is_dir():
        reference = root / name if args.sft_ref_dir else policy
    return policy, reference


def _check_adapter(path, fold, mode, vault_sha):
    meta = read_json(path / "sft_meta.json")
    task = "dialog_only" if mode == "dialog_only" else "recognizer"
    template = rec.DIALOG_ONLY_RECOGNIZER_TEMPLATE_VERSION if task == "dialog_only" else rec.RECOGNIZER_TEMPLATE_VERSION
    require(meta["task"] == task and meta["template_version"] == template and meta["fold"] == fold
            and type(meta["fold"]) is type(fold) and meta["vault_sha256"] == vault_sha
            and meta["reload_max_abs_diff"] == 0., f"Wrong mode, fold or unverified SFT checkpoint: {path}")
    if task == "recognizer":
        require(meta["data_sha256"] == FROZEN_SHA256[RECOGNIZER], "Incorrect two-step SFT source")
    _check_files(path, meta)
    return meta


def _check_files(path, meta):
    for name, key in (("adapter_model.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256")):
        require(file_hash(path / name) == meta[key], f"Adapter checksum mismatch: {path / name}")


def _tokenizer(args, meta):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    require(tokenizer.pad_token_id is not None and
            digest([tokenizer.chat_template, tokenizer.get_vocab()]) == meta["tokenizer_sha256"],
            "SFT tokenizer mismatch")
    return tokenizer


def _save_policy(model, directory):
    model.save_pretrained(directory, selected_adapters=["policy"], save_embedding_layers=False)
    return directory / "policy"  # PEFT stores a named adapter in its own subdirectory.


def _save_progress(model, opt, workdir, completed, signature, log):
    import torch
    with TemporaryDirectory(dir=workdir) as tmp:
        stage = _save_policy(model, Path(tmp))
        torch.save(dict(optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()), stage / "training.pt")
        write_json(stage / "progress.json", dict(completed=completed, signature=signature,
                   log_sha256=file_hash(log), training_sha256=file_hash(stage / "training.pt"),
                   adapter_sha256=file_hash(stage / "adapter_model.safetensors"),
                   adapter_config_sha256=file_hash(stage / "adapter_config.json")))
        stage.rename(workdir / f"groups_{completed:09d}")


def _publish(model, tokenizer, output, parent, run, log, rows):
    disable_backbone_training_hooks(model)
    probe = tokenizer("Please identify the speaker's emotion.", return_tensors="pt").input_ids.to(model.device)
    model.eval()
    expected = _validation_logits(model, probe)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = _save_policy(model, Path(tmp))
        load_fp32_adapter(model, stage, "reload_check", is_trainable=False)
        model.set_adapter("reload_check")
        try:
            diff = (_validation_logits(model, probe).float() - expected.float()).abs().max().item()
            require(diff == 0., f"GRPO adapter reload logits mismatch: {diff}")
        finally:
            model.set_adapter("policy")
            model.delete_adapter("reload_check")
        hashes = dict(adapter_sha256=file_hash(stage / "adapter_model.safetensors"),
                      adapter_config_sha256=file_hash(stage / "adapter_config.json"), reload_max_abs_diff=diff)
        # The 026 reader checks data_sha256 against the *parent SFT* corpus.
        # Record the distinct online training population and its checksum separately.
        compatible = {k: parent[k] for k in ("task", "fold", "data_sha256", "vault_sha256",
                                             "tokenizer_sha256", "template_version")}
        write_json(stage / "sft_meta.json", dict(**compatible, stage="grpo",
                   grpo_data_sha256=run["inputs"]["eval"], **hashes))
        write_json(stage / "grpo_meta.json", dict(**run, **hashes, train_rows=len(rows),
                   log_sha256=file_hash(log), train_ids_sha256=digest([r["sample_id"] for r in rows])))
        stage.rename(output)


def _archive(output):
    with TemporaryDirectory(dir=output.parent) as tmp:
        archive = shutil.make_archive(str(Path(tmp) / output.name), "zip", output.parent, output.name)
        Path(archive).replace(output.with_suffix(".zip"))


def _restore_history(checkpoint, log, signature, num_groups):
    """Align the atomic rollout journal to the last durable optimizer checkpoint."""
    state = read_json(checkpoint / "progress.json")
    completed = state["completed"]
    require(state["signature"] == signature and checkpoint.name == f"groups_{completed:09d}"
            and 0 < completed <= num_groups, "Resume checkpoint mismatch")
    _check_files(checkpoint, state)
    require(file_hash(checkpoint / "training.pt") == state["training_sha256"], "Optimizer/RNG checksum mismatch")
    history = [r for r in iter_jsonl(log) if r["completed_groups"] <= completed]
    require(history and history[-1]["completed_groups"] == completed, "Incomplete checkpoint log")
    with TemporaryDirectory(dir=log.parent) as tmp:
        restored = Path(tmp) / log.name
        write_jsonl_atomic(restored, history)
        require(file_hash(restored) == state["log_sha256"], "Checkpoint/log checksum mismatch")
        restored.replace(log)
    return completed, history


def _train_fold(args, fold, rows, store, inputs, workdir):
    import torch
    name = f"checkpoint_fold{fold}"
    output = args.out_dir / name
    log = workdir / "grpo_rollout_log.jsonl"
    policy, reference = _checkpoint_paths(args, fold)
    parent = _check_adapter(policy, fold, args.mode, inputs["vault"])
    ref_meta = _check_adapter(reference, fold, args.mode, inputs["vault"])
    require(parent == ref_meta and parent.get("stage") != "grpo", "Expected matching initial policy and frozen SFT")
    settings = {k: v for k, v in vars(args).items() if k not in
                ("resume", "out_dir", "fold", "zip_checkpoints", "sft_checkpoint_dir", "sft_checkpoint",
                 "sft_ref_dir", "eval_data", "memory_snapshot", "vault", "dialog_oof_only", "eval_batch_size",
                 "model_name_or_path")}
    run = dict(fold=fold, inputs=inputs, sft_meta_sha256=file_hash(policy / "sft_meta.json"),
               policy_source=str(policy), reference_source=str(reference),
               model_name_or_path=args.model_name_or_path, settings=settings,
               implementation_sha256=file_hash(Path(__file__)))
    signature = digest({k: v for k, v in run.items()
                        if k not in ("policy_source", "reference_source", "model_name_or_path")})
    if output.exists():
        require(args.resume, f"Checkpoint already exists: {output}")
        final = read_json(output / "grpo_meta.json")
        require(final["signature"] == signature and final["log_sha256"] == file_hash(log),
                "Completed run provenance mismatch")
        _check_adapter(output, fold, args.mode, inputs["vault"])
        if args.zip_checkpoints:
            _archive(output)
        return
    snapshots = sorted(workdir.glob("groups_[0-9]*"))
    marker = workdir / "run.json"
    if marker.exists():
        require(args.resume and read_json(marker)["signature"] == signature, "Existing run: resume/signature mismatch")
    else:
        require(not snapshots and not log.exists(), "Existing artifacts without a run identity")
        write_json(marker, {"signature": signature})
    completed, history = 0, []
    checkpoint = policy
    if snapshots:
        checkpoint = snapshots[-1]
        completed, history = _restore_history(checkpoint, log, signature, args.num_groups)
    elif log.exists():
        write_jsonl_atomic(log, [])
    seed = args.seed + (fold if isinstance(fold, int) else 3)
    seed_everything(seed)
    weights = compute_class_weights(rows)
    rng = random.Random(seed)
    schedule = []
    while len(schedule) < args.num_groups:
        schedule.extend(rng.sample(range(len(rows)), min(len(rows), args.num_groups - len(schedule))))
    tokenizer = _tokenizer(args, parent)
    model = load_policy_and_ref_peft(args.model_name_or_path, checkpoint, reference)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.)
    if snapshots:
        saved = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
    tools = None if args.mode == "dialog_only" else rec.QWEN_SEARCH_MEMORY_TOOLS
    generate = _generator(model, tokenizer, tools, args)
    while completed < args.num_groups:
        end = min(completed + args.groups_per_step, args.num_groups)
        records, work = _make_step([rows[i] for i in schedule[completed:end]], model, tokenizer, generate,
                                   store, tools, args, weights)
        updates = _update(model, optimizer, work, args)
        del work
        metrics = _step_metrics(records)
        history.append(dict(step=len(history) + 1, held_out_fold=fold, completed_groups=end,
                            optimizer_updates=updates, metrics=metrics, groups=records))
        write_jsonl_atomic(log, history)
        if end // args.save_every > completed // args.save_every or end == args.num_groups:
            _save_progress(model, optimizer, workdir, end, signature, log)
        print(f"fold={fold} groups={end}/{args.num_groups} reward={metrics['reward']:.4f} "
              f"KL={metrics['kl']:.5g}", flush=True)
        completed = end
    _publish(model, tokenizer, output, parent, dict(**run, signature=signature, completed_groups=completed,
             optimizer_updates=sum(x["optimizer_updates"] for x in history), class_weights=weights), log, rows)
    if args.zip_checkpoints:
        _archive(output)


def _dialog_oof(args, rows, folds, vault, vault_sha):
    """Greedy M1 OOF counterpart to 026's tool-enabled infer_recognizer_oof."""
    from peft import PeftModel
    from route2_grpo.training.train_recognizer_sft import load_backbone
    results = {}
    for fold in folds:
        policy, _ = _checkpoint_paths(args, fold)
        meta = _check_adapter(policy, fold, "dialog_only", vault_sha)
        tokenizer = _tokenizer(args, meta)
        selected = [r for r in rows if r["fold"] == fold]
        model = PeftModel.from_pretrained(load_backbone(args.model_name_or_path), policy).eval()
        generate = _generator(model, tokenizer, None, args, sample=False)
        eval_bs = getattr(args, "eval_batch_size", 16)
        for start in range(0, len(selected), eval_bs):
            batch = selected[start:start + eval_bs]
            prompts = [rec.build_dialog_only_inference_messages(r["local_dialogue"], r["target"]) for r in batch]
            for r, turn in zip(batch, generate(prompts), strict=True):
                sid = r["sample_id"]
                require(r["gold_emotion"] == vault.get_gold(sid), f"OOF gold mismatch: {sid}")
                parsed = rec.parse_dialog_only_output(turn["text"])
                results[sid] = dict(**r, pred_emotion=parsed["emotion"], raw=turn["text"],
                                    strict_format_ok=parsed["strict_format_ok"], adapter_sha256=meta["adapter_sha256"])
        del generate, model
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    suffix = str(len(results)) if len(folds) == 3 else f"fold{folds[0]}"
    write_jsonl_atomic(args.out_dir / f"oof_m1_indep_{suffix}.jsonl",
                       (results[r["sample_id"]] for r in rows if r["sample_id"] in results))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("two_step", "dialog_only"), default="two_step")
    p.add_argument("--dialog-only", dest="mode", action="store_const", const="dialog_only")
    p.add_argument("--fold", choices=("0", "1", "2", "all", "full"), default="all")
    p.add_argument("--eval-data", type=Path, default=Path(EVAL))
    p.add_argument("--memory-snapshot", type=Path, default=Path(SNAPSHOT))
    p.add_argument("--vault", type=Path, default=Path(VAULT))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--sft-checkpoint-dir", type=Path)
    source.add_argument("--sft-checkpoint", type=Path)
    p.add_argument("--sft-ref-dir", type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--model-name-or-path", default=MODEL)
    p.add_argument("--num-groups", type=int, default=768)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--groups-per-step", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--clip-eps", type=float, default=.2)
    p.add_argument("--beta-kl", type=float, default=.02)
    p.add_argument("--max-grad-norm", type=float, default=1.)
    p.add_argument("--reward-mode", choices=("accuracy", "class_balanced"), default="accuracy")
    p.add_argument("--advantage-mode", choices=("dr_grpo", "grpo_std"), default="dr_grpo")
    p.add_argument("--lambda-bad", type=float, default=1.)
    p.add_argument("--lambda-search", type=float, choices=(0., .01, .03), default=0.)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--top-p", type=float, default=1.)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--max-seq-len", type=int, default=12288)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=128, help="Checkpoint interval in prompt groups")
    p.add_argument("--zip-checkpoints", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dialog-oof-only", action="store_true",
                   help="Greedy OOF evaluation of independent dialog-only SFT or GRPO adapters")
    p.add_argument("--eval-batch-size", type=int, default=16)
    args = p.parse_args(argv)
    require(args.sft_checkpoint is None or args.fold != "all", "Single checkpoint requires one fold")
    require(not args.dialog_oof_only or (args.fold != "full" and args.mode == "dialog_only"),
            "M1 OOF requires dialog_only and held-out folds")
    require(min(args.group_size, args.num_groups, args.groups_per_step, args.ppo_epochs, args.save_every) > 0
            and 0 < args.max_new_tokens < args.max_seq_len and 0 < args.top_p <= 1 and args.temperature > 0
            and args.lr > 0 and args.beta_kl >= 0 and 0 <= args.clip_eps < 1 and args.max_grad_norm > 0
            and args.lambda_bad >= 0, "Invalid GRPO hyperparameters")
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Training and generation require BF16 CUDA")
    inputs = dict(vault=verify_frozen(args.vault, VAULT), eval=file_hash(args.eval_data))
    vault = StandaloneGoldVault.load(args.vault)
    rows = list(iter_jsonl(args.eval_data))
    require(len(rows) == len({r["sample_id"] for r in rows}) == 9638 and len({r["episode_group"] for r in rows}) == 129,
            "Incomplete training population")
    for r in rows:
        require(type(r["fold"]) is int and vault.fold_of(r["sample_id"]) == r["fold"], "OOF fold mismatch")
    folds = [0, 1, 2] if args.fold == "all" else ["full" if args.fold == "full" else int(args.fold)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dialog_oof_only:
        _dialog_oof(args, rows, folds, vault, inputs["vault"])
        return
    store = None
    if args.mode == "two_step":
        inputs["snapshot"] = file_hash(args.memory_snapshot)
        manifest = args.eval_data.with_name("bundle_manifest.json")
        if manifest.is_file():
            files = read_json(manifest)["files"]
            require(inputs["snapshot"] == files[SNAPSHOT]["sha256"] and inputs["eval"] == files[EVAL]["sha256"],
                    "Bundle checksum mismatch")
        store = rec.load_composite_store_snapshot(args.memory_snapshot)
    # Serialize writers targeting this output. Fold logs are independently resumable.
    with _directory_lock(args.out_dir, exclusive=True):
        for fold in folds:
            training = select_training_rows(rows, "dialog_only" if args.mode == "dialog_only" else "recognizer",
                                            fold, vault)
            workdir = args.out_dir / f"run_fold{fold}"
            workdir.mkdir(exist_ok=True)
            _train_fold(args, fold, training, store, inputs, workdir)
            gc.collect()
            torch.cuda.empty_cache()
        logs = [args.out_dir / f"run_fold{fold}/grpo_rollout_log.jsonl" for fold in folds]
        write_jsonl_atomic(args.out_dir / "grpo_rollout_log.jsonl", itertools.chain.from_iterable(map(iter_jsonl, logs)))


if __name__ == "__main__":
    main()
