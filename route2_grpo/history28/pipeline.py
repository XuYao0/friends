"""Friends 058. Train memory policies with out-of-fold Reader rewards."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.metadata
import math
from pathlib import Path
import time

from .preflight import (encode_teachers, load, load_reader_aux, reward_folds, save, sha,
                        training_data, verify_inputs)

STAGES = ("writer_sft", "retriever_sft", "reader_sft", "retriever_grpo", "writer_grpo")
DEFAULT_BATCH = dict(micro=2, generate_batch=8, train_tokens=8192, generate_tokens=16384)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "bench", "train", "report", "compare", "all"),
                   help="all trains the five stages; report and compare read archived formal predictions")
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpus", type=int, choices=(1, 2), help="Default: up to two visible GPUs")
    p.add_argument("--through", choices=STAGES)
    p.add_argument("--writer-tokens", type=int, default=512)
    p.add_argument("--retriever-tokens", type=int, default=384)
    p.add_argument("--epochs", type=int, default=2, help="Epochs per supervised adapter")
    p.add_argument("--steps", type=int, default=64, help="Rollout batches per GRPO stage")
    p.add_argument("--contrast-lambda", "--lambda", type=float, default=1.0,
                   help="Nonnegative emotion contrast penalty. 0 = plain GRPO, 1 = main method")
    args = p.parse_args()
    if args.through and args.action != "train":
        p.error("--through applies only to train")
    if min(args.epochs, args.steps, args.writer_tokens, args.retriever_tokens) < 1:
        p.error("Expected positive training and generation limits")
    if not math.isfinite(args.contrast_lambda) or args.contrast_lambda < 0:
        p.error("--contrast-lambda must be finite and nonnegative")
    return args


def reward_dir(root, strength):
    # Round-trip arbitrary floats without letting two coefficients share a run.
    suffix = "0" if strength == 0 else "1" if strength == 1 else repr(float(strength))
    return root / f"lambda-{suffix}"


def reward_config(root, strength):
    return dict(contrast_lambda=strength, inputs=sha(root / "inputs.json"),
                sft={stage: sha(root / stage / "complete.json") for stage in STAGES[:3]})


def fingerprints(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p != folder / "complete.json"}


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)


def bind(path, signature):
    if path.is_file():
        if load(path) != signature:
            raise ValueError(f"Inputs or settings changed at {path}. Use a separate OUT directory.")
    else:
        if path.parent.exists() and any(path.parent.iterdir()):
            raise ValueError(f"Unidentified result directory: {path.parent}. Use another OUT.")
        path.parent.mkdir(exist_ok=True, parents=True)
        save(path, signature)


class Pipeline:
    def __init__(self, args, files, teachers):
        import torch
        from transformers import AutoTokenizer, set_seed

        self.args, self.teachers = args, teachers
        self.data, self.root = args.experiment / "data", args.out / "reward-training"
        self.out = reward_dir(self.root, args.contrast_lambda)
        self.labels, self.scenes, self.train, self.targets, self.local_targets = training_data(self.data)
        self.reader_aux, self.aux_targets = load_reader_aux(self.data, self.labels, self.train)
        self.fold_by_id = reward_folds(self.train)
        self.ngpu = args.gpus or min(torch.cuda.device_count(), 2)
        if not self.ngpu or self.ngpu > torch.cuda.device_count():
            raise RuntimeError("Expected one or two visible CUDA devices")
        for i in range(self.ngpu):
            with torch.cuda.device(i):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError(f"BF16 required on GPU {i}")
        self.scorer = f"cuda:{self.ngpu - 1}"
        original = load(args.experiment / "base_model.json")
        for name, digest in original.items():
            if sha(args.model / name) != digest:
                raise ValueError(f"Expected original Qwen3-4B. Check {name}")
        cfg = load(args.model / "config.json")
        set_seed(42)
        self.tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.limits = dict(writer=args.writer_tokens, retriever=args.retriever_tokens)
        self.examples, audit = encode_teachers(self.tok, teachers, self.scenes, self.train,
                                               self.limits, cfg["max_position_embeddings"])
        self.inputs = dict(
            data=files, model=original, template=self.tok.chat_template,
            deps={p: importlib.metadata.version(p) for p in
                  ("torch", "peft", "transformers", "accelerate", "tokenizers", "numpy")},
            code={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            seed=42, limits=self.limits, epochs=args.epochs, steps=args.steps,
            adapters=dict(rank=16, alpha=32, dropout=0), audit=audit,
            writer_pair_source="059 training actions", thinking=False,
            reader_held_out_fold=self.fold_by_id,
            reader_auxiliary="original 339 with greedy SFT Retriever queries",
        )
        self.config = DEFAULT_BATCH.copy()
        probe = args.out / "reward-training-benchmark.json"
        if args.action != "bench" and probe.is_file():
            measured = load(probe)
            if measured["inputs"] != self.inputs or measured["gpu"] != torch.cuda.get_device_name(0):
                raise ValueError("Benchmark belongs to different inputs or hardware. Use another OUT.")
            self.config = {k: measured[k] for k in DEFAULT_BATCH}
        self.batch = self.config["generate_batch"]
        self.budget = self.config["generate_tokens"]
        if args.action != "bench":
            bind(self.root / "inputs.json", dict(self.inputs, batch=self.config))
        print("058", self.ngpu, "GPU(s)", self.config, audit, "lambda", args.contrast_lambda,
              flush=True)

    def stage_dir(self, stage):
        return (self.root if stage.endswith("_sft") else self.out) / stage

    def cache_dir(self, name):
        return (self.root if "_sft_" in name else self.out) / "cache" / name

    def make(self, source=None, train=True, device="cuda:0"):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(
            self.args.model, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": device})
        if source is None:
            config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                "gate_proj", "up_proj", "down_proj"],
                                task_type="CAUSAL_LM")
            model = get_peft_model(base, config)
        else:
            model = PeftModel.from_pretrained(base, str(source), is_trainable=train,
                                              local_files_only=True)
        if not train:
            return model.eval().requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model.train()

    def reader(self, source=None, device="cuda:0"):
        from .reader import Reader

        model = self.make(source, train=source is None, device=device)
        reader = Reader(model, self.tok, self.labels, batch=self.batch, token_budget=self.budget,
                        head_path=source / "head.safetensors" if source is not None else None)
        return reader.freeze() if source is not None else reader

    def scoring_reader(self):
        from .fold_scorer import FoldScorer

        checkpoints = {fold: self.stage_dir("reader_sft") / fold / "adapter" for fold in "ABC"}
        return FoldScorer(self.reader(checkpoints["A"], self.scorer), checkpoints, self.fold_by_id)

    def materialize(self, stage, split, source):
        """Generate deterministic actions once. Each finished chunk survives a disconnect."""
        import torch
        from .actions import prompt_ids
        from .generation import decode, generate

        role = stage.split("_")[0]
        folder = self.cache_dir(f"{stage}_{split}")
        bind(folder / "source.json", dict(stage=sha(self.stage_dir(stage) / "complete.json"),
                                          ids=[r["id"] for r in source]))
        marker = folder / "complete.json"
        if marker.exists() and load(marker) != fingerprints(folder):
            raise ValueError(f"Cached actions changed. Restore the recorded chunks in {folder}.")
        result, models = {}, []
        start, n, tokens = time.monotonic(), 0, 0

        def process(device, prompts):
            with torch.cuda.device(device):
                return generate(models[device], self.tok, prompts, sample=False,
                                limit=self.limits[role], batch=self.batch, token_budget=self.budget)

        with ThreadPoolExecutor(max_workers=self.ngpu) as workers:
            for offset in range(0, len(source), 128):
                chunk = source[offset:offset + 128]
                path = folder / f"{offset:05}.json"
                if path.exists():
                    records = load(path)
                else:
                    if not models:
                        for i in range(self.ngpu):
                            models.append(self.make(self.stage_dir(stage) / "adapter", train=False,
                                                    device=f"cuda:{i}"))
                    prompts = [prompt_ids(self.tok, role, r) for r in chunk]
                    order = sorted(range(len(chunk)), key=lambda i: len(prompts[i]))
                    groups = [order[i::self.ngpu] for i in range(self.ngpu)]
                    jobs = [workers.submit(process, i, [prompts[j] for j in group])
                            for i, group in enumerate(groups)]
                    records = [None] * len(chunk)
                    for group, job in zip(groups, jobs, strict=True):
                        for j, turn in zip(group, job.result(), strict=True):
                            records[j] = dict(id=chunk[j]["id"], **decode(self.tok, turn, role))
                    save(path, records)
                    n += len(chunk)
                    tokens += sum(r["output_tokens"] for r in records)
                    dt = time.monotonic() - start
                    print(stage, split, f"{offset + len(chunk)}/{len(source)}",
                          f"{n/dt:.2f} rows/s {tokens/dt:.1f} generated tokens/s", flush=True)
                if [r["id"] for r in records] != [r["id"] for r in chunk]:
                    raise ValueError(f"Wrong cached IDs at {path}")
                result.update({r["id"]: r for r in records})
        models.clear()
        release()
        if len(result) != len(source) or not any(r["valid"] for r in result.values()):
            raise ValueError(f"Empty, duplicate or entirely invalid {stage} output. Inspect {folder}")
        if not marker.exists():
            save(marker, fingerprints(folder))
        print(stage, split, "invalid", sum(not r["valid"] for r in result.values()), flush=True)
        return result

    def bank(self, version):
        records = self.materialize(f"writer_{version}", "scenes", self.scenes)
        bank = {uid: r["summary"] for uid, r in records.items()}
        stats = dict(count=len(records), mean_input_tokens=sum(r["input_tokens"]
                     for r in records.values()) / len(records))
        return bank, stats

    def run_stage(self, stage, dest):
        from transformers import set_seed
        from .retrieval import Index, future_groups, parse_query
        from .rewards import RetrievalReward, WriterReward
        from .training import supervise_actions, train_policy

        role = stage.split("_")[0]
        training = dict(micro=self.config["micro"], budget=self.config["train_tokens"])
        if stage in ("writer_sft", "retriever_sft"):
            set_seed(42)
            supervise_actions(self.make(), self.tok, self.examples[role], dest, role=role,
                              epochs=self.args.epochs, **training)
            return
        index = Index(self.scenes, self.bank("sft")[0])
        if stage in ("reader_sft", "writer_grpo"):
            teacher_queries = {uid: parse_query(r["final"]) for uid, r in self.teachers["retriever"].items()}
        if stage == "reader_sft":
            self.train_readers(index, teacher_queries, dest)
            return
        audit = dest / "credit.jsonl"
        scoring = dict(local_targets=self.local_targets, contrast_lambda=self.args.contrast_lambda)
        if stage == "writer_grpo":
            # Pin the question pool before using this arm's optimized Retriever.
            # Otherwise a change in lambda also changes which scenes the Writer trains on.
            pairs = future_groups(self.scenes, self.train, teacher_queries, limit=2, seed=42)
            if not pairs:
                raise ValueError("No Writer training pairs from 059 actions")
            save(dest / "pairs.json", {sid: [q["id"] for q in qs] for sid, qs in pairs.items()})
            records = self.materialize("retriever_grpo", "train", self.train)
            queries = {uid: r["query"] for uid, r in records.items()}
            items = [s for s in self.scenes if s["id"] in pairs]
            reward = WriterReward(self.scoring_reader(), index, self.targets, audit,
                                  pairs=pairs, queries=queries,
                                  train_episodes={r["episode"] for r in self.train}, **scoring)
        else:
            items = self.train
            reward = RetrievalReward(self.scoring_reader(), index, self.targets, audit, **scoring)
        source = self.stage_dir(f"{role}_sft") / "adapter"
        actor = self.make(source)
        ref = self.make(source, train=False, device=self.scorer)
        set_seed(42)
        train_policy(role, actor, ref, self.tok, items, reward, dest, limit=self.limits[role],
                     batch=self.batch, generate_budget=self.budget, steps=self.args.steps, **training)

    def train_readers(self, index, teacher_queries, dest):
        from transformers import set_seed
        from .training import supervise_reader

        # 059 covers only policy questions. The 339 auxiliary rows get actual
        # memory from the cold-start Retriever without exposing their labels.
        auxiliary = self.materialize("retriever_sft", "reader_aux", self.reader_aux)
        queries = teacher_queries | {uid: row["query"] for uid, row in auxiliary.items()}
        targets = self.targets | self.aux_targets
        cache_hashes = {name: sha(self.cache_dir(name) / "complete.json")
                        for name in ("retriever_sft_reader_aux", "writer_sft_scenes")}
        for fold in "ABC":
            folder = dest / fold
            folder.mkdir(exist_ok=True)
            marker = folder / "complete.json"
            fit = [r for r in self.train if self.fold_by_id[r["id"]] != fold] + self.reader_aux
            split = dict(held_out_fold=fold, fit_ids=[r["id"] for r in fit],
                         score_ids=[r["id"] for r in self.train if self.fold_by_id[r["id"]] == fold])
            settings = dict(inputs=sha(self.root / "inputs.json"), caches=cache_hashes, split=split)
            if marker.exists():
                if load(marker) != dict(settings=settings, files=fingerprints(folder)):
                    raise ValueError(f"Changed Reader {fold} inputs or checkpoint in {folder}")
                continue
            print(f"Reader {fold}: {len(fit)} fit questions, {len(split['score_ids'])} reward questions",
                  flush=True)
            set_seed(42)
            fit_targets = {uid: targets[uid] for uid in split["fit_ids"]}
            supervise_reader(self.reader(), fit, fit_targets, queries, index, folder,
                             epochs=self.args.epochs, micro=self.config["micro"],
                             budget=self.config["train_tokens"])
            require_adapter(folder, reader=True)
            save(marker, dict(settings=settings, files=fingerprints(folder)))
            release()

    def stages(self):
        chain = sha(self.root / "inputs.json")
        for stage in STAGES:
            if stage == "retriever_grpo":
                config = self.out / "reward.json"
                bind(config, reward_config(self.root, self.args.contrast_lambda))
                chain = sha(config)
            dest = self.stage_dir(stage)
            marker = dest / "complete.json"
            caches = []
            if stage in ("reader_sft", "retriever_grpo", "writer_grpo"):
                caches.append("writer_sft_scenes")
            if stage == "reader_sft":
                caches.append("retriever_sft_reader_aux")
            if stage == "writer_grpo":
                caches.append("retriever_grpo_train")

            def dependencies():
                return {name: sha(self.cache_dir(name) / "complete.json") for name in caches}

            if marker.exists():
                record = load(marker)
                if (record["parent"] != chain or record["files"] != fingerprints(dest)
                        or record["cache"] != dependencies()):
                    raise ValueError(f"Changed weights or records: {dest}. Restore original files.")
                print(stage, "complete", flush=True)
            else:
                dest.mkdir(exist_ok=True)
                print("Starting", stage, flush=True)
                self.run_stage(stage, dest)
                release()
                if stage == "reader_sft":
                    for fold in "ABC":
                        require_adapter(dest / fold, reader=True)
                else:
                    require_adapter(dest)
                save(marker, dict(parent=chain, files=fingerprints(dest), cache=dependencies()))
            chain = sha(marker)
            if stage == self.args.through:
                return


def require_adapter(folder, *, reader=False):
    names = ["adapter_model.safetensors", "adapter_config.json"]
    if reader:
        names.append("head.safetensors")
    for name in names:
        path = folder / "adapter" / name
        if not path.stat().st_size:
            raise ValueError(f"Empty checkpoint file: {path}")


def prediction_dir(root, strength):
    """Check reward and training provenance without needing the archived weights."""
    out = reward_dir(root, strength)
    if load(out / "reward.json") != reward_config(root, strength):
        raise ValueError(f"Wrong coefficient, inputs or SFT checkpoints in {out}")
    parent = sha(out / "reward.json")
    for stage in STAGES[3:]:
        path = out / stage / "complete.json"
        record = load(path)
        if record["parent"] != parent:
            raise ValueError(f"Wrong upstream stage in {path}")
        if stage == "writer_grpo" and sha(out / stage / "pairs.json") != record["files"]["pairs.json"]:
            raise ValueError(f"Writer pairs changed in {out}")
        parent = sha(path)
    if load(out / "predictions" / "source.json")["stages"] != parent:
        raise ValueError(f"Predictions from another run in {out}")
    return out


def main():
    args = arguments()
    data = args.experiment / "data"
    if args.action not in ("report", "compare"):
        files, teachers = verify_inputs(data)
        if args.action == "check":
            labels, _, train, _, _ = training_data(data)
            load_reader_aux(data, labels, train)
            reward_folds(train)
            print("HISTORY28_DATA_OK")
            return
        pipe = Pipeline(args, files, teachers)
        if args.action == "bench":
            from .benchmark import benchmark_batches
            save(args.out / "reward-training-benchmark.json",
                 dict(inputs=pipe.inputs, **benchmark_batches(pipe)))
            return
        pipe.stages()
    if args.action in ("report", "compare"):
        from .evaluation import compare_rewards, report
        root = args.out / "formal"
        if sha(data / "manifest.json") != load(root / "inputs.json")["data"]["manifest.json"]:
            raise ValueError("Scoring inventory differs from the training run")
        frozen = load(data / "manifest.json")["output_sha256"]
        for name in ("test.jsonl", "test_labels.jsonl", "labels.json"):
            if sha(data / name) != frozen[name]:
                raise ValueError(f"Changed scoring file: {name}")
        if args.action == "compare":
            plain, contrast = (prediction_dir(root, lam) for lam in (0.0, 1.0))
            if sha(plain / "writer_grpo/pairs.json") != sha(contrast / "writer_grpo/pairs.json"):
                raise ValueError("Reward ablation requires identical Writer training pairs")
            compare_rewards(data, plain, contrast, root)
            print("HISTORY28_COMPARISON_OK")
            return
        report(data, prediction_dir(root, args.contrast_lambda), contrast_lambda=args.contrast_lambda)
        print("HISTORY28_REPORT_OK")


if __name__ == "__main__":
    main()
