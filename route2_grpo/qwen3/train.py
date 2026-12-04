"""Train and compare SFT and GRPO policies using the same Qwen3 chat prefix."""

import argparse
import fcntl
import gc
import json
import math
import os
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from .data import EMOTIONS, dumps, fingerprint, parse, prompt, read_rows, write_rows
from .evaluate import metrics, paired_report, predictions

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_json(path):
    return json.loads(path.read_text())


@contextmanager
def stage(path, settings):
    """Publish complete runs atomically. A retry skips a matching completed run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / (path.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            if load_json(path / "settings.json") != settings:
                raise ValueError(f"Run settings changed. Choose a separate run directory: {path}")
            print(f"Already complete: {path}", flush=True)
            yield None
            return
        with TemporaryDirectory(dir=path.parent, prefix="." + path.name + "-") as tmp:
            dest = Path(tmp) / "result"
            dest.mkdir()
            yield dest
            save_json(dest / "settings.json", settings)
            dest.rename(path)


def backbone(args):
    return AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=args.dtype, attn_implementation="sdpa"
    )


def adapter(args, checkpoint, trainable=False):
    return PeftModel.from_pretrained(backbone(args), str(checkpoint), is_trainable=trainable)


def get_rows(args, name):
    path = args.data / (name + ".jsonl")
    if fingerprint(path) != args.data_manifest["sha256"][path.name]:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    return read_rows(path)


def rendered(tok, row):
    text = prompt(tok, row)
    ids = tok.encode(text, add_special_tokens=False)
    # TRL sends the rendered string to vLLM. A tokenizer that adds a BOS by
    # default would make the generation and loss prefixes differ.
    if ids != tok.encode(text):
        raise ValueError("Inconsistent generation prefix with tokenizer defaults")
    return text, ids


def sft_tokens(tok, row):
    _, prefix = rendered(tok, row)
    answer = dumps({"reason": row["final_reason"], "emotion": row["gold_emotion"]})
    reply = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
    return {
        "input_ids": prefix + reply,
        "attention_mask": [1] * (len(prefix) + len(reply)),
        "labels": [-100] * len(prefix) + reply,
    }


def training_args(args, folder):
    return {
        "output_dir": str(folder),
        "seed": args.seed,
        "data_seed": args.seed,
        "bf16": args.dtype == torch.bfloat16,
        "use_cpu": args.cpu,
        "report_to": "none",
        "dataloader_num_workers": 0,
        "per_device_train_batch_size": args.micro_batch,
        "remove_unused_columns": False,
        "lr_scheduler_type": "constant",
        "weight_decay": 0.0,
        "optim": "adamw_torch",
        "gradient_checkpointing": not args.cpu,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 1,
    }


def fit_sft(args, tok, out):
    records = get_rows(args, "sft")
    dataset = Dataset.from_list([sft_tokens(tok, r) for r in records])
    model = get_peft_model(
        backbone(args),
        LoraConfig(task_type="CAUSAL_LM", r=32, lora_alpha=64, lora_dropout=0.0, target_modules=MODULES),
    )
    model.config.use_cache = False
    if max(map(len, dataset["input_ids"])) > model.config.max_position_embeddings:
        raise ValueError("SFT example exceeds the model context")
    config = TrainingArguments(
        **training_args(args, out),
        num_train_epochs=2,
        learning_rate=1e-4,
        gradient_accumulation_steps=args.prompts_per_step // args.micro_batch,
        save_strategy="epoch",
        save_only_model=True,
        label_names=["labels"],
    )
    trainer = Trainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tok,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, return_tensors="pt"),
    )
    trainer.train()
    steps = len(records) // args.prompts_per_step
    if trainer.state.global_step != 2 * steps:
        raise ValueError(f"Unexpected SFT update count: {trainer.state.global_step}")
    save_json(out / "training_log.json", trainer.state.log_history)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    rows = get_rows(args, "selector")
    epochs = {}
    for epoch in (1, 2):
        cp = out / f"checkpoint-{epoch * steps}"
        model = adapter(args, cp).to(args.device)
        guesses = predictions(model, tok, rows, True, args.max_new_tokens, args.eval_batch)
        write_rows(out / f"selector_epoch{epoch}.jsonl", guesses)
        epochs[epoch] = dict(
            checkpoint=cp.name,
            weights_sha256=fingerprint(cp / "adapter_model.safetensors"),
            **metrics(guesses),
        )
        del model
    save_json(out / "epochs.json", epochs)


def select_epoch(args):
    results = {}
    for seed in args.seeds:
        base = args.run / f"sft-{seed}"
        if load_json(base / "settings.json") != {**args.shared, "stage": "sft", "seed": seed}:
            raise ValueError(f"Incompatible SFT run: {base}")
        results[seed] = load_json(base / "epochs.json")
    means = {
        e: sum(table[str(e)]["weighted_f1"] for table in results.values()) / len(results) for e in (1, 2)
    }
    epoch = max((1, 2), key=means.get)
    return {
        "epoch": epoch,
        "mean_selector_wf1": means,
        "checkpoints": {
            str(s): {
                "directory": f"sft-{s}/" + results[s][str(epoch)]["checkpoint"],
                "sha256": results[s][str(epoch)]["weights_sha256"],
            }
            for s in args.seeds
        },
    }


def selected(args):
    source = args.run / "selection"
    meta = load_json(source / "settings.json")
    if meta != {**args.shared, "stage": "select", "seeds": args.seeds}:
        raise ValueError("Selection belongs to a different experiment or seed list")
    selected_cp = load_json(source / "selection.json")["checkpoints"][str(args.seed)]
    path = args.run / selected_cp["directory"]
    if fingerprint(path / "adapter_model.safetensors") != selected_cp["sha256"]:
        raise ValueError("SFT checkpoint changed after selection")
    return path


class Diagnostics(TrainerCallback):
    def __init__(self, out, model, tok, rows, args):
        self.out, self.tok, self.rows, self.args = out, tok, rows, args
        self.step = 0
        self.start = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.baseline = None

    def reward(self, completions, sample_id, gold_emotion, **_):
        preds = [parse(c) for c in completions]
        results = [float(p == g) for p, g in zip(preds, gold_emotion, strict=True)]
        k = self.args.generations
        groups = Counter()
        seen = set()
        with (self.out / "rollouts.jsonl").open("a") as f:
            for i in range(0, len(results), k):
                sid = sample_id[i]
                if sample_id[i : i + k] != [sid] * k or sid in seen:
                    raise ValueError("TRL returned an incomplete or duplicated group")
                seen.add(sid)
                correct = int(sum(results[i : i + k]))
                groups["all_wrong" if correct == 0 else "all_correct" if correct == k else "mixed"] += 1
                f.write(
                    dumps(
                        {
                            "step": self.step + 1,
                            "sample_id": sid,
                            "gold": gold_emotion[i],
                            "answers": completions[i : i + k],
                            "predictions": preds[i : i + k],
                            "rewards": results[i : i + k],
                        }
                    )
                    + "\n"
                )
        gold, counts = Counter(gold_emotion), Counter(preds)
        stat = dict(
            step=self.step + 1,
            **{name: groups[name] for name in ("all_wrong", "all_correct", "mixed")},
            reward=sum(results) / len(results),
            format_failure=counts[None] / len(results),
            pred_share={e: counts[e] / len(results) for e in EMOTIONS},
            gold_neutral_share=gold["neutral"] / len(results),
            recall={
                e: sum(g == p == e for g, p in zip(gold_emotion, preds)) / gold[e] if gold[e] else None
                for e in EMOTIONS
            },
            nonneutral_as_neutral=sum(p == "neutral" and g != p for p, g in zip(preds, gold_emotion)),
        )
        with (self.out / "reward_metrics.jsonl").open("a") as f:
            f.write(dumps(stat) + "\n")
        return results

    def on_step_end(self, args, state, control, model, **kwargs):
        self.step = state.global_step
        if self.step % self.args.diag_every:
            return
        num = den = 0.0
        for n, p in model.named_parameters():
            if n in self.start:
                start = self.start[n]
                num += (p.detach().float().cpu() - start).square().sum().item()
                den += start.square().sum().item()
        rows = predictions(model, self.tok, self.rows, True, self.args.max_new_tokens, self.args.eval_batch)
        write_rows(self.out / f"diagnostic-{self.step}.jsonl", rows)
        save_json(
            self.out / f"diagnostic-{self.step}.json",
            dict(
                lora_relative_change=math.sqrt(num / den),
                **metrics(rows),
                neutral_share=sum(r["prediction"] == "neutral" for r in rows) / len(rows),
                sft_neutral_share=self.baseline,
            ),
        )
        model.train()


def fit_grpo(args, tok, out):
    from trl import GRPOConfig, GRPOTrainer

    cp = selected(args)
    policy = adapter(args, cp, trainable=True)
    records = get_rows(args, "grpo")
    rows = []
    limit = policy.config.max_position_embeddings
    if args.backend == "vllm":
        limit = min(limit, args.server_context)
    for row in records:
        text, ids = rendered(tok, row)
        if len(ids) + args.max_new_tokens > limit:
            raise ValueError(f"{row['sample_id']} exceeds the selected context limit {limit}")
        rows.append({"sample_id": row["sample_id"], "prompt": text, "gold_emotion": row["gold_emotion"]})
    diag = Diagnostics(out, policy, tok, get_rows(args, "diagnostic"), args)
    accumulation = args.prompts_per_step * args.generations // args.micro_batch
    config = GRPOConfig(
        **training_args(args, out),
        learning_rate=args.grpo_lr,
        gradient_accumulation_steps=accumulation,
        num_train_epochs=1,
        num_generations=args.generations,
        beta=0.04,
        loss_type="grpo",
        max_prompt_length=None,
        max_completion_length=args.max_new_tokens,
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        num_iterations=1,
        use_vllm=args.backend == "vllm",
        vllm_mode="server",
        vllm_server_base_url=args.server_url,
        save_strategy="no",
    )
    tok.padding_side = "left"
    client_config = nullcontext()
    trainer_class = GRPOTrainer
    if args.backend == "vllm":
        from functools import partial
        from unittest.mock import patch

        from trl.extras.vllm_client import VLLMClient
        from vllm.transformers_utils.tokenizer import get_tokenizer

        # TRL 0.18.2 exposes the NCCL port on VLLMClient, but not on GRPOConfig.
        # Scope the constructor override to startup so independent GPU pairs can coexist.
        client_config = patch(
            "trl.trainer.grpo_trainer.VLLMClient", partial(VLLMClient, group_port=args.group_port)
        )
        engine_tok = get_tokenizer(str(args.model))
        probes = [next(r for r in records if r["has_memory"] == flag) for flag in (True, False)]
        probe_texts = [prompt(tok, r) for r in probes]
        for row, text in zip(probes, probe_texts, strict=True):
            _, train_ids = rendered(tok, row)
            if text != prompt(engine_tok, row) or train_ids != engine_tok.encode(text):
                raise ValueError(f"vLLM tokenizer differs for {row['sample_id']}")

        class CheckedGRPOTrainer(GRPOTrainer):
            def _move_model_to_vllm(self):
                super()._move_model_to_vllm()
                if self.state.global_step > 1:
                    return
                # Compare deterministic next tokens on both devices after TRL
                # transmits the policy and resets the engine's prefix cache.
                engine = self.vllm_client.generate(probe_texts, n=1, temperature=0.0, max_tokens=1)
                samples = []
                for row, text, token_ids in zip(probes, probe_texts, engine, strict=True):
                    batch = tok(
                        text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False
                    ).to(self.accelerator.device)
                    with torch.inference_mode():
                        scores = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    token = token_ids[0]
                    gap = (scores.max() - scores[token]).item()
                    samples.append(
                        {
                            "sample_id": row["sample_id"],
                            "input_text": text,
                            "input_ids": batch.input_ids[0].tolist(),
                            "hf_token": int(scores.argmax()),
                            "vllm_token": token,
                            "logit_gap": gap,
                        }
                    )
                save_json(out / f"vllm_sync_step{self.state.global_step}.json", samples)
                if any(r["logit_gap"] > 0.5 for r in samples):
                    raise ValueError(
                        "After weight sync vLLM selected a token >0.5 logits below the policy maximum"
                    )

        trainer_class = CheckedGRPOTrainer
    with client_config:
        trainer = trainer_class(
            model=policy,
            processing_class=tok,
            args=config,
            train_dataset=Dataset.from_list(rows),
            reward_funcs=diag.reward,
            callbacks=[diag],
        )
    # TRL's PEFT default disables the adapter. The experiment needs the frozen
    # *trained SFT* policy for KL, including its selected adapter.
    ref = adapter(args, cp).requires_grad_(False).eval()
    trainer.ref_model = trainer.accelerator.prepare_model(ref, evaluation_mode=True)
    base_rows = predictions(ref, tok, diag.rows, True, args.max_new_tokens, args.eval_batch)
    write_rows(out / "diagnostic-sft.jsonl", base_rows)
    diag.baseline = sum(r["prediction"] == "neutral" for r in base_rows) / len(base_rows)
    trainer.train()
    trainer.save_model(str(out / "adapter"))
    logs = read_rows(out / "rollouts.jsonl")
    if trainer.state.global_step != len(records) // args.prompts_per_step or Counter(
        r["sample_id"] for r in logs
    ) != Counter(r["sample_id"] for r in records):
        raise ValueError("GRPO did not consume every prompt once")
    save_json(out / "training_log.json", trainer.state.log_history)


def evaluate_seed(args, tok, out):
    rows = get_rows(args, "fold0")
    grpo = args.run / f"grpo-{args.seed}"
    if load_json(grpo / "settings.json") != grpo_settings(args):
        raise ValueError("GRPO checkpoint provenance mismatch")
    for name, cp in (("sft", selected(args)), ("grpo", grpo / "adapter")):
        model = adapter(args, cp).to(args.device)
        for mode, allow in (("memory", True), ("dialogue", False)):
            guesses = predictions(model, tok, rows, allow, args.max_new_tokens, args.eval_batch)
            write_rows(out / f"{name}-{mode}.jsonl", guesses)
        del model


def grpo_settings(args):
    cp = selected(args)
    return {
        **args.shared,
        "stage": "grpo",
        "seed": args.seed,
        "sft_sha256": fingerprint(cp / "adapter_model.safetensors"),
        "generations": args.generations,
        "backend": args.backend,
        "learning_rate": args.grpo_lr,
        "diagnostic_interval": args.diag_every,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sft", "select", "grpo", "evaluate", "report"])
    for flag in ("model", "data", "run"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--diag-every", type=int, default=16)
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--server-url", default="http://127.0.0.1:8000")
    p.add_argument("--group-port", type=int, default=51216)
    p.add_argument("--server-context", type=int, default=8192)
    p.add_argument("--bootstrap", type=int, default=10000)
    args = p.parse_args()
    if (
        len(set(args.seeds)) != len(args.seeds)
        or args.seed not in args.seeds
        or min(
            args.micro_batch,
            args.prompts_per_step,
            args.eval_batch,
            args.max_new_tokens,
            args.diag_every,
            args.bootstrap,
        )
        < 1
        or args.prompts_per_step % args.micro_batch
        or args.generations < 2
    ):
        p.error("Invalid seeds, batch or generation settings")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        p.error("Launch one training process per seed")
    args.data_manifest = load_json(args.data / "manifest.json")
    for name in ("sft", "grpo"):
        if args.data_manifest["rows"][name] % args.prompts_per_step:
            p.error(f"{name} must have a whole number of prompt batches")
    args.device = "cpu" if args.cpu else "cuda"
    args.dtype = torch.float32 if args.cpu else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template or tok.eos_token_id is None:
        raise ValueError("Expected the Qwen3 tokenizer and its chat template")
    weights = sorted(args.model.glob("*.safetensors"))
    if not weights:
        raise ValueError("Expected a local model snapshot with safetensors weights")
    args.shared = {
        "code": {p.name: fingerprint(p) for p in Path(__file__).parent.glob("*.py")},
        "model_files": {
            x.name: fingerprint(x)
            for x in weights + sorted(args.model.glob("*.json")) + sorted(args.model.glob("*.jinja"))
        },
        "data_manifest": fingerprint(args.data / "manifest.json"),
        "cpu": args.cpu,
        "micro_batch": args.micro_batch,
        "prompts_per_step": args.prompts_per_step,
        "max_new_tokens": args.max_new_tokens,
    }
    set_seed(args.seed)
    if args.stage in ("select", "report"):
        settings = {**args.shared, "stage": args.stage, "seeds": args.seeds}
        if args.stage == "report":
            settings.update(
                iterations=args.bootstrap,
                generations=args.generations,
                backend=args.backend,
                learning_rate=args.grpo_lr,
                diagnostic_interval=args.diag_every,
            )
        with stage(args.run / ("selection" if args.stage == "select" else "report"), settings) as out:
            if out is not None:
                if args.stage == "select":
                    save_json(out / "selection.json", select_epoch(args))
                else:
                    runs = {}
                    for seed in args.seeds:
                        args.seed = seed
                        folder = args.run / f"eval-{seed}"
                        if load_json(folder / "settings.json") != {
                            **grpo_settings(args),
                            "stage": "evaluate",
                        }:
                            raise ValueError(f"Evaluation provenance mismatch: {folder}")
                        for when in ("sft", "grpo"):
                            for mode in ("memory", "dialogue"):
                                runs[seed, when, mode] = read_rows(folder / f"{when}-{mode}.jsonl")
                    save_json(out / "metrics.json", paired_report(runs, args.bootstrap))
        return
    settings = {**args.shared, "stage": "sft", "seed": args.seed}
    folder = f"{args.stage}-{args.seed}"
    if args.stage != "sft":
        settings = {**grpo_settings(args), "stage": args.stage}
        if args.stage == "evaluate":
            folder = f"eval-{args.seed}"
    with stage(args.run / folder, settings) as out:
        if out is not None:
            {"sft": fit_sft, "grpo": fit_grpo, "evaluate": evaluate_seed}[args.stage](args, tok, out)


if __name__ == "__main__":
    main()
