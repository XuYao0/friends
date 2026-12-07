"""One trainer and frozen SFT KL reference on GPU 0, synchronized TRL server on GPU 1."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from route2_grpo.qwen3.data import fingerprint, read_rows
from .common import bind, frozen, load, save, save_rows, signature, token_limit, tokenizer, valid_files
from .protocol import REASON, THINK, decode, parse, prefix, reward


class Rollouts:
    def __init__(self, tok, mode, folder, n, prompts):
        self.tok, self.mode, self.folder, self.n, self.prompts = tok, mode, folder, n, prompts
        self.seen = set()
        self.step = 0
        self.generated_tokens = 0

    def score(self, completions, completion_ids, sample_id, gold_emotion, open_think, **kwargs):
        if len(completion_ids) != self.n * self.prompts:
            raise ValueError("Generation batch does not match one optimizer update")
        groups, rewards = [], []
        for i in range(0, len(completion_ids), self.n):
            sid = sample_id[i]
            if sid in self.seen or sample_id[i : i + self.n] != [sid] * self.n:
                raise ValueError("Repeated or partial prompt group")
            self.seen.add(sid)
            attempts = []
            for j in range(i, i + self.n):
                ids = completion_ids[j]
                end = next(
                    (k for k, t in enumerate(ids) if t in (self.tok.eos_token_id, self.tok.pad_token_id)),
                    len(ids),
                )
                raw = decode(self.tok, ids[:end])
                score = reward(raw, gold_emotion[j], self.mode, open_think[j])
                attempts.append(
                    dict(
                        raw=raw,
                        token_ids=ids[:end],
                        prediction=parse(raw, self.mode, open_think[j]),
                        reward=score,
                    )
                )
                rewards.append(score)
            groups.append(
                dict(sample_id=sid, gold_emotion=gold_emotion[i], open_think=open_think[i], attempts=attempts)
            )
        self.generated_tokens = sum(
            len(answer["token_ids"]) for group in groups for answer in group["attempts"]
        )
        self.step += 1
        save_rows(self.folder / f"step-{self.step:03}.jsonl", groups)
        print(
            f"rollout step={self.step} prompts={len(groups)} reward={sum(rewards) / len(rewards):.3f}",
            flush=True,
        )
        return rewards


def benchmark(policy, reference, tok, prompts, rollouts, total):
    """Time the policy backward pass and frozen KL forward on real SFT probe completions."""
    import torch
    from route2_grpo.qwen3_thinking.performance import fastest, representatives
    from trl.trainer.utils import selective_log_softmax

    replies = []
    for row in read_rows(rollouts):
        prompt_ids = prompts[row["sample_id"]]
        for attempt in row["attempts"]:
            reply = tok.encode(attempt["raw"], add_special_tokens=False) + [tok.eos_token_id]
            replies.append((prompt_ids, reply))
    probes = representatives(sorted(replies, key=lambda x: len(x[0]) + len(x[1])), 8)
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.train()

    def measure(size):
        for start in range(0, len(probes), size):
            group = probes[start : start + size]
            # Match TRL's left-padded prompts and right-padded generated IDs.
            batch = tok.pad({"input_ids": [p for p, _ in group]}, padding=True, return_tensors="pt").to(
                policy.device
            )
            width = max(len(r) for _, r in group)
            replies = torch.tensor(
                [r + [tok.pad_token_id] * (width - len(r)) for _, r in group], device=policy.device
            )
            mask = torch.tensor(
                [[1] * len(r) + [0] * (width - len(r)) for _, r in group], device=policy.device
            )
            kwargs = dict(
                input_ids=torch.cat([batch.input_ids, replies], dim=1),
                attention_mask=torch.cat([batch.attention_mask, mask], dim=1),
                use_cache=False,
                logits_to_keep=width + 1,
            )
            with torch.no_grad():
                ref = selective_log_softmax(reference(**kwargs).logits[:, :-1], replies)
            logp = selective_log_softmax(policy(**kwargs).logits[:, :-1], replies)
            diff = ref - logp
            loss = ((-logp + 0.04 * (diff.exp() - diff - 1)) * mask).sum() / mask.sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite policy/reference benchmark")
            loss.backward()
            policy.zero_grad(set_to_none=True)
        return len(probes)

    size, timings = fastest([n for n in (1, 2, 4, 8) if total % n == 0], measure, "sampled completions")
    policy.zero_grad(set_to_none=True)
    return size, timings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "adapter", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/grpo_1024.jsonl"))
    p.add_argument(
        "--probe-rollouts", type=Path, help="Use real probe replies to benchmark the GRPO microbatch"
    )
    p.add_argument("--protocol", choices=(REASON, THINK), required=True)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--group-port", type=int, default=51250)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--check", action="store_true", help="Exit 3 if training still required")
    a = p.parse_args()
    limit = a.max_new_tokens or token_limit(a.protocol)
    rows = frozen(a.data)
    total = a.generations * a.prompts_per_step
    if (
        a.generations < 2
        or a.prompts_per_step < 1
        or limit < 1
        or a.temperature <= 0
        or a.beta < 0
        or a.steps * a.prompts_per_step > len(rows)
        or (a.micro_batch is not None and (a.micro_batch < 1 or total % a.micro_batch))
        or a.steps < 1
        or len({r["sample_id"] for r in rows}) != len(rows)
    ):
        p.error("Invalid group sizes, prompt coverage or accumulation")
    cfg = signature(
        a.model,
        a.protocol,
        a.data,
        a.adapter,
        steps=a.steps,
        prompts_per_step=a.prompts_per_step,
        generations=a.generations,
        lr=a.lr,
        beta=a.beta,
        temperature=a.temperature,
        max_new_tokens=limit,
        micro_batch=a.micro_batch,
        context=a.context,
        probe_sha256=fingerprint(a.probe_rollouts) if a.probe_rollouts else None,
    )
    bind(a.out, cfg)
    marker = a.out / "grpo_meta.json"
    if marker.exists() and valid_files(a.out, load(marker)["artifacts"]):
        print(f"Verified GRPO: {a.out}", flush=True)
        return
    if a.check:
        raise SystemExit(3)

    import torch
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from trl.extras.vllm_client import VLLMClient
    from vllm.transformers_utils.tokenizer import get_tokenizer
    from route2_grpo.qwen3.train import adapter, training_args

    if torch.cuda.device_count() != 1:
        p.error("Expose only the training GPU")
    set_seed(42)
    tok = tokenizer(a.model)
    tok.padding_side = "left"
    engine_tok = get_tokenizer(str(a.model))
    records = []
    for r in rows:
        pr = prefix(tok, r, a.protocol)
        if (
            pr.ids != tok.encode(pr.text)
            or pr.ids != engine_tok.encode(pr.text)
            or len(pr.ids) + limit > a.context
        ):
            raise ValueError(f"HF/vLLM prefix or context mismatch: {r['sample_id']}")
        records.append(
            dict(
                sample_id=r["sample_id"],
                prompt=pr.text,
                open_think=pr.open_think,
                gold_emotion=r["gold_emotion"],
            )
        )
    probes = [
        next(x["prompt"] for x, r in zip(records, rows) if r["has_memory"] == flag) for flag in (True, False)
    ]
    opts = SimpleNamespace(model=a.model, seed=42, dtype=torch.bfloat16, cpu=False, micro_batch=a.micro_batch)
    policy = adapter(opts, a.adapter, trainable=True).to("cuda")
    policy.enable_input_require_grads()
    reference = adapter(opts, a.adapter).requires_grad_(False).eval().to("cuda")
    timings = []
    if a.micro_batch is None and a.probe_rollouts:
        opts.micro_batch, timings = benchmark(
            policy,
            reference,
            tok,
            {r["sample_id"]: tok.encode(r["prompt"]) for r in records},
            a.probe_rollouts,
            total,
        )
    else:
        opts.micro_batch = a.micro_batch or (2 if total % 2 == 0 else 1)
    save(a.out / "batch_benchmark.json", dict(micro_batch=opts.micro_batch, timings=timings))
    set_seed(42)
    args = GRPOConfig(
        **training_args(opts, a.out),
        learning_rate=a.lr,
        max_steps=a.steps,
        gradient_accumulation_steps=total // opts.micro_batch,
        steps_per_generation=total // opts.micro_batch,
        num_generations=a.generations,
        beta=a.beta,
        loss_type="grpo",
        num_iterations=1,
        max_prompt_length=None,
        max_completion_length=limit,
        temperature=a.temperature,
        top_p=1,
        top_k=None,
        use_vllm=True,
        vllm_mode="server",
        vllm_server_base_url=f"http://127.0.0.1:{a.port}",
        save_strategy="no",
    )
    audit = Rollouts(tok, a.protocol, a.out / "rollouts", a.generations, a.prompts_per_step)
    steps = sorted({s for s in (32, 64, a.steps) if s <= a.steps})

    class SaveAdapter(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            self.started = perf_counter()

        def on_step_end(self, args, state, control, model=None, **kwargs):
            torch.cuda.synchronize()
            seconds = perf_counter() - self.started
            state.log_history.append(
                dict(
                    step=state.global_step,
                    step_seconds=seconds,
                    prompts_per_second=a.prompts_per_step / seconds,
                    generated_tokens_per_second=audit.generated_tokens / seconds,
                    trainer_peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                )
            )
            print(
                f"GRPO {state.global_step}/{a.steps} {audit.generated_tokens / seconds:.1f} generated tokens/s",
                flush=True,
            )
            if state.global_step in steps:
                dest = a.out / f"step-{state.global_step}" / "adapter"
                getattr(model, "module", model).save_pretrained(dest)
                tok.save_pretrained(dest)

    class CheckedTrainer(GRPOTrainer):
        def _move_model_to_vllm(self):
            super()._move_model_to_vllm()
            step = self.state.global_step
            if step > 1:
                return
            tokens = self.vllm_client.generate(probes, n=1, temperature=0, max_tokens=1)
            checks = []
            for text, generated in zip(probes, tokens, strict=True):
                batch = tok(text, return_tensors="pt", add_special_tokens=False).to(self.accelerator.device)
                with torch.inference_mode():
                    logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                checks.append(
                    dict(
                        hf=logits.argmax().item(),
                        vllm=generated[0],
                        gap=(logits.max() - logits[generated[0]]).item(),
                    )
                )
            save(a.out / f"vllm_sync_step{step}.json", checks)
            if any(c["gap"] > 0.5 for c in checks):
                raise ValueError("HF/vLLM first-token sync failed")

    with patch("trl.trainer.grpo_trainer.VLLMClient", partial(VLLMClient, group_port=a.group_port)):
        trainer = CheckedTrainer(
            model=policy,
            processing_class=tok,
            args=args,
            train_dataset=Dataset.from_list(records),
            reward_funcs=audit.score,
            callbacks=[SaveAdapter()],
        )
    trainer.ref_model = trainer.accelerator.prepare_model(reference, evaluation_mode=True)
    trainer.train()
    if (
        trainer.state.global_step != a.steps
        or audit.step != a.steps
        or len(audit.seen) != a.steps * a.prompts_per_step
    ):
        raise ValueError("Incomplete GRPO coverage")
    save(a.out / "training_log.json", trainer.state.log_history)
    files = ["training_log.json", "batch_benchmark.json"] + [
        f"vllm_sync_step{i}.json" for i in range(min(a.steps, 2))
    ]
    files += [f"rollouts/step-{i:03}.jsonl" for i in range(1, a.steps + 1)]
    files += [
        f"step-{s}/adapter/{n}" for s in steps for n in ("adapter_config.json", "adapter_model.safetensors")
    ]
    save(
        marker,
        dict(
            steps=a.steps,
            sft_checkpoint=str(a.adapter),
            checkpoints={str(s): f"step-{s}/adapter" for s in steps},
            artifacts={n: fingerprint(a.out / n) for n in files},
        ),
    )


if __name__ == "__main__":
    main()
