"""Run one 32-step Stage-2 GRPO chunk with independent policy init and fixed KL reference."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from route2_grpo.qwen3.data import fingerprint, read_rows
from route2_grpo.qwen3_2507.common import (
    adapter_signature,
    bind,
    load,
    save,
    token_limit,
    tokenizer,
    valid_files,
)
from route2_grpo.qwen3_2507.grpo import Rollouts
from route2_grpo.qwen3_2507.protocol import REASON, THINK, prefix


def _chunk_signature(model, mode, data, adapter, ref_adapter, **settings):
    weights = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(model.glob("*.safetensors"))}
    configs = {p.name: fingerprint(p) for p in sorted(model.glob("*.json"))}
    return dict(
        model=str(model.resolve()),
        model_files=weights,
        configs=configs,
        mode=mode,
        code={p.name: fingerprint(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        data_sha256=fingerprint(data),
        adapter=adapter_signature(adapter),
        ref_adapter=adapter_signature(ref_adapter),
        **settings,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "adapter", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--ref-adapter", type=Path, help="Frozen KL reference adapter (defaults to --adapter)")
    p.add_argument("--protocol", choices=(REASON, THINK), required=True)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--port", type=int, default=8052)
    p.add_argument("--group-port", type=int, default=51252)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--check", action="store_true", help="Exit 3 if training still required")
    a = p.parse_args()

    ref_adapter = a.ref_adapter or a.adapter
    limit = a.max_new_tokens or token_limit(a.protocol)
    rows = read_rows(a.data)
    total = a.generations * a.prompts_per_step
    if (
        a.generations < 2
        or a.prompts_per_step < 1
        or limit < 1
        or a.temperature <= 0
        or a.beta < 0
        or a.steps < 1
        or a.steps * a.prompts_per_step > len(rows)
        or (a.micro_batch is not None and (a.micro_batch < 1 or total % a.micro_batch))
        or len({r["sample_id"] for r in rows}) != len(rows)
    ):
        p.error("Invalid group sizes, prompt coverage or accumulation")

    cfg = _chunk_signature(
        a.model,
        a.protocol,
        a.data,
        a.adapter,
        ref_adapter,
        seed=a.seed,
        steps=a.steps,
        prompts_per_step=a.prompts_per_step,
        generations=a.generations,
        lr=a.lr,
        beta=a.beta,
        temperature=a.temperature,
        max_new_tokens=limit,
        micro_batch=a.micro_batch,
        context=a.context,
    )
    bind(a.out, cfg)
    marker = a.out / "chunk_meta.json"
    if marker.exists() and valid_files(a.out, load(marker)["artifacts"]):
        print(f"Verified Stage-2 GRPO chunk: {a.out}", flush=True)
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
    set_seed(a.seed)
    tok = tokenizer(a.model)
    tok.padding_side = "left"
    engine_tok = get_tokenizer(str(a.model))
    records = []
    for r in rows[: a.steps * a.prompts_per_step]:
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
    opts = SimpleNamespace(model=a.model, seed=a.seed, dtype=torch.bfloat16, cpu=False, micro_batch=a.micro_batch)
    policy = adapter(opts, a.adapter, trainable=True).to("cuda")
    policy.enable_input_require_grads()
    reference = adapter(opts, ref_adapter).requires_grad_(False).eval().to("cuda")

    opts.micro_batch = a.micro_batch or (2 if total % 2 == 0 else 1)
    save(a.out / "batch_benchmark.json", dict(micro_batch=opts.micro_batch, source="inherited_or_default"))

    set_seed(a.seed)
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

    class ChunkCallback(TrainerCallback):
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
                f"GRPO-cont {state.global_step}/{a.steps} {audit.generated_tokens / seconds:.1f} gen tok/s",
                flush=True,
            )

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
            callbacks=[ChunkCallback()],
        )
    trainer.ref_model = trainer.accelerator.prepare_model(reference, evaluation_mode=True)
    trainer.train()

    if (
        trainer.state.global_step != a.steps
        or audit.step != a.steps
        or len(audit.seen) != a.steps * a.prompts_per_step
    ):
        raise ValueError("Incomplete Stage-2 GRPO chunk coverage")

    dest = a.out / "adapter"
    getattr(trainer.model, "module", trainer.model).save_pretrained(dest)
    tok.save_pretrained(dest)
    save(a.out / "training_log.json", trainer.state.log_history)

    files = ["training_log.json", "batch_benchmark.json"] + [
        f"vllm_sync_step{i}.json" for i in range(min(a.steps, 2))
    ]
    files += [f"rollouts/step-{i:03}.jsonl" for i in range(1, a.steps + 1)]
    files += [f"adapter/{n}" for n in ("adapter_config.json", "adapter_model.safetensors")]
    save(
        marker,
        dict(
            seed=a.seed,
            steps=a.steps,
            init_adapter=str(a.adapter),
            ref_adapter=str(ref_adapter),
            lr=a.lr,
            beta=a.beta,
            artifacts={n: fingerprint(a.out / n) for n in files},
        ),
    )


if __name__ == "__main__":
    main()
