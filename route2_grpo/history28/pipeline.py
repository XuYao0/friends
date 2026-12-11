"""Friends 058. Train three independent adapters, then reuse one frozen Reader."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.metadata
from pathlib import Path
import time

from .preflight import encode_teachers, load, rows, save, sha, training_data, verify_inputs

STAGES = ("writer_sft", "retriever_sft", "reader_sft", "retriever_grpo", "writer_grpo")
DEFAULT_BATCH = dict(micro=2, generate_batch=8, train_tokens=8192, generate_tokens=16384)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "bench", "train", "evaluate", "report", "all"))
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpus", type=int, choices=(1, 2), help="Default: up to two visible GPUs")
    p.add_argument("--through", choices=STAGES)
    p.add_argument("--writer-tokens", type=int, default=512)
    p.add_argument("--retriever-tokens", type=int, default=384)
    p.add_argument("--epochs", type=int, default=2, help="Epochs per supervised adapter")
    p.add_argument("--steps", type=int, default=64, help="Rollout batches per GRPO stage")
    args = p.parse_args()
    if args.through and args.action != "train":
        p.error("--through applies only to train")
    if min(args.epochs, args.steps, args.writer_tokens, args.retriever_tokens) < 1:
        p.error("Expected positive training and generation limits")
    return args


def fingerprints(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "complete.json"}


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
        self.data, self.out = args.experiment / "data", args.out / "formal"
        self.labels, self.scenes, self.train, self.targets = training_data(self.data)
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
        )
        self.config = DEFAULT_BATCH.copy()
        probe = args.out / "benchmark.json"
        if args.action != "bench" and probe.is_file():
            measured = load(probe)
            if measured["inputs"] != self.inputs or measured["gpu"] != torch.cuda.get_device_name(0):
                raise ValueError("Benchmark belongs to different inputs or hardware. Use another OUT.")
            self.config = {k: measured[k] for k in DEFAULT_BATCH}
        self.batch = self.config["generate_batch"]
        self.budget = self.config["generate_tokens"]
        if args.action != "bench":
            bind(self.out / "inputs.json", dict(self.inputs, batch=self.config))
        print("058", self.ngpu, "GPU(s)", self.config, audit, flush=True)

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

    def reader(self, frozen=False, device="cuda:0"):
        from .reader import Reader

        source = self.out / "reader_sft" / "adapter" if frozen else None
        model = self.make(source, train=not frozen, device=device)
        reader = Reader(model, self.tok, self.labels, batch=self.batch, token_budget=self.budget,
                        head_path=source / "head.safetensors" if frozen else None)
        return reader.freeze() if frozen else reader

    def materialize(self, stage, split, source):
        """Generate deterministic actions once. Each finished chunk survives a disconnect."""
        import torch
        from .actions import prompt_ids
        from .generation import decode, generate

        role = stage.split("_")[0]
        folder = self.out / "cache" / f"{stage}_{split}"
        bind(folder / "source.json", dict(stage=sha(self.out / stage / "complete.json"),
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
                            models.append(self.make(self.out / stage / "adapter", train=False,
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
        from .training import supervise_actions, supervise_reader, train_policy

        role = stage.split("_")[0]
        training = dict(micro=self.config["micro"], budget=self.config["train_tokens"])
        if stage in ("writer_sft", "retriever_sft"):
            set_seed(42)
            supervise_actions(self.make(), self.tok, self.examples[role], dest,
                              epochs=self.args.epochs, **training)
            return
        index = Index(self.scenes, self.bank("sft")[0])
        if stage == "reader_sft":
            queries = {uid: parse_query(r["final"]) for uid, r in self.teachers["retriever"].items()}
            set_seed(42)
            supervise_reader(self.reader(), self.train, self.targets, queries, index, dest,
                             epochs=self.args.epochs, **training)
            return
        audit = dest / "credit.jsonl"
        if stage == "writer_grpo":
            records = self.materialize("retriever_grpo", "train", self.train)
            queries = {uid: r["query"] for uid, r in records.items()}
            pairs = future_groups(self.scenes, self.train, queries, limit=2, seed=42)
            if not pairs:
                raise ValueError("Frozen Retriever found no training pairs. Inspect cached queries.")
            save(dest / "pairs.json", {sid: [q["id"] for q in qs] for sid, qs in pairs.items()})
            items = [s for s in self.scenes if s["id"] in pairs]
            reward = WriterReward(self.reader(True, self.scorer), index, self.targets, audit,
                                  pairs=pairs, queries=queries,
                                  train_episodes={r["episode"] for r in self.train})
        else:
            items = self.train
            reward = RetrievalReward(self.reader(True, self.scorer), index, self.targets, audit)
        source = self.out / f"{role}_sft" / "adapter"
        actor = self.make(source)
        ref = self.make(source, train=False, device=self.scorer)
        set_seed(42)
        train_policy(role, actor, ref, self.tok, items, reward, dest, limit=self.limits[role],
                     batch=self.batch, generate_budget=self.budget, steps=self.args.steps, **training)

    def stages(self, *, train):
        chain = sha(self.out / "inputs.json")
        for stage in STAGES:
            dest = self.out / stage
            marker = dest / "complete.json"
            caches = []
            if stage in ("reader_sft", "retriever_grpo", "writer_grpo"):
                caches.append("writer_sft_scenes")
            if stage == "writer_grpo":
                caches.append("retriever_grpo_train")

            def dependencies():
                return {name: sha(self.out / "cache" / name / "complete.json") for name in caches}

            if marker.exists():
                record = load(marker)
                if (record["parent"] != chain or record["files"] != fingerprints(dest)
                        or record["cache"] != dependencies()):
                    raise ValueError(f"Changed weights or records: {dest}. Restore original files.")
                print(stage, "complete", flush=True)
            elif not train:
                raise ValueError(f"Training incomplete: {dest}")
            else:
                dest.mkdir(exist_ok=True)
                print("Starting", stage, flush=True)
                self.run_stage(stage, dest)
                release()
                expected = ["adapter_model.safetensors", "adapter_config.json"]
                if stage == "reader_sft":
                    expected.append("head.safetensors")
                for name in expected:
                    if not (dest / "adapter" / name).stat().st_size:
                        raise ValueError(f"Empty {name}")
                save(marker, dict(parent=chain, files=fingerprints(dest), cache=dependencies()))
            chain = sha(marker)
            if stage == self.args.through:
                return

    def predict(self):
        from .evaluation import evaluate

        test = rows(self.data / "test.jsonl")
        if (len(test) != 339 or len({r["episode"] for r in test}) != 45
                or {r["episode"] for r in test} & {r["episode"] for r in self.train}):
            raise ValueError("Unexpected test split")
        banks, stats, queries = {}, {}, {}
        for version in ("sft", "grpo"):
            banks[version], stats[version] = self.bank(version)
            queries[version] = self.materialize(f"retriever_{version}", "test", test)
        caches = ("writer_sft_scenes", "writer_grpo_scenes", "retriever_sft_test", "retriever_grpo_test")
        bind(self.out / "predictions" / "source.json",
             dict(stages=sha(self.out / STAGES[-1] / "complete.json"),
                  cache={name: sha(self.out / "cache" / name / "complete.json") for name in caches}))
        save(self.out / "writer_tokens.json", stats)
        evaluate(out=self.out, test=test, scenes=self.scenes, reader=self.reader(True),
                 banks=banks, queries=queries, batch=self.batch)


def main():
    args = arguments()
    data = args.experiment / "data"
    if args.action != "report":
        files, teachers = verify_inputs(data)
        if args.action == "check":
            training_data(data)
            print("HISTORY28_DATA_OK")
            return
        pipe = Pipeline(args, files, teachers)
        if args.action == "bench":
            from .benchmark import benchmark_batches
            save(args.out / "benchmark.json", dict(inputs=pipe.inputs, **benchmark_batches(pipe)))
            return
        pipe.stages(train=args.action in ("train", "all"))
        if args.action in ("evaluate", "all"):
            pipe.predict()
    if args.action in ("report", "all"):
        from .evaluation import report
        frozen = load(data / "manifest.json")["output_sha256"]
        for name in ("test.jsonl", "test_labels.jsonl", "labels.json"):
            if sha(data / name) != frozen[name]:
                raise ValueError(f"Changed scoring file: {name}")
        report(data, args.out / "formal")
        print("HISTORY28_REPORT_OK")


if __name__ == "__main__":
    main()
