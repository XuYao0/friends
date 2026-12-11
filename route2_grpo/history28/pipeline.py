"""Run the single-device Friends experiment. No network, no automatic test selection."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .reader import Reader
from .retrieval import Index, cards_from_choices
from .training import WriterReward, supervised, train_policy
from .writer import choose_cards, train_writer

STAGES = ("d0", "d1", "t0", "t1", "q0", "reason_only", "q1", "writer")


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprints(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "complete.json"}


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "smoke", "bench", "train", "evaluate", "report", "all"))
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu-test", action="store_true", help="Only for smoke with a tiny Qwen3 checkpoint")
    p.add_argument("--through", choices=STAGES, help="Stop train after this stage")
    p.add_argument("--micro", type=int)
    p.add_argument("--generate-batch", type=int)
    args = p.parse_args()
    if args.cpu_test and args.action != "smoke":
        p.error("--cpu-test only supports smoke")
    if args.through and args.action != "train":
        p.error("--through only applies to train")
    return args


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.data = args.experiment / "data"
        self.smoke = args.action == "smoke"
        self.out = args.out / ("cpu-smoke" if args.cpu_test else "gpu-smoke" if self.smoke else "formal")
        self.out.mkdir(exist_ok=True, parents=True)
        hashes = load(self.data / "manifest.json")["output_sha256"]
        for name, digest in hashes.items():
            if name != "test_labels.jsonl" and sha(self.data / name) != digest:
                raise ValueError(f"Frozen input changed: {name}")
        self.labels = load(self.data / "labels.json")
        self.scenes = rows(self.data / "scenes.jsonl")
        self.train = rows(self.data / "train.jsonl")
        self.targets = {r["id"]: self.labels.index(r["sol"]) for r in rows(self.data / "train_labels.jsonl")}
        if len(self.targets) != 1353 or set(self.targets) != {r["id"] for r in self.train}:
            raise ValueError("Training ID mismatch")
        self.cards = cards_from_choices(self.scenes)
        self.index = Index(self.cards)
        self.device = "cpu" if args.cpu_test else "cuda"
        if not args.cpu_test and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("A BF16-capable GPU is required")
        cfg = load(args.model / "config.json")
        if cfg.get("model_type") != "qwen3" or (not args.cpu_test and
                (cfg.get("hidden_size"), cfg.get("num_hidden_layers")) != (2560, 36)):
            raise ValueError("Expected original Qwen3-4B; tiny models only with --cpu-test")
        if args.cpu_test and cfg["hidden_size"] > 256:
            raise ValueError("Refusing large CPU training")
        self.tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.reason_tokens = 4 if args.cpu_test else 96
        self.query_tokens = 3 if args.cpu_test else 18
        self.batch = 1 if self.smoke else (args.generate_batch or 8)
        self.micro = 1 if self.smoke else (args.micro or 2)
        self.steps = 2 if self.smoke else 64
        self.group = 2 if self.smoke else 4
        self.prompts = 1 if self.smoke else 4
        if min(self.micro, self.batch) < 1:
            raise ValueError("Batch sizes must be positive")
        weights = list(args.model.glob("*.safetensors"))
        if not weights:
            raise ValueError("No local safetensors weights")
        model_files = {p.name: sha(p) for p in sorted(weights + list(args.model.glob("*.json")))}
        # The known checkpoint can be validated without requiring any online access.
        if not args.cpu_test:
            original = load(args.experiment / "base_model.json")
            for name, checksum in original.items():
                if model_files.get(name) != checksum:
                    raise ValueError(f"Expected original Qwen3-4B from experiment 031. Check {name}")
        self.inputs = dict(data=hashes, model=model_files,
                           deps={p: importlib.metadata.version(p) for p in
                                 ("torch", "peft", "transformers", "accelerate", "tokenizers", "numpy")},
                           code={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                           seed=42, cpu_test=args.cpu_test, smoke=self.smoke)
        print("Input audit OK", len(self.scenes), "scenes", len(self.train), "targets",
              self.device if args.cpu_test else torch.cuda.get_device_name(), flush=True)

    def make(self, source=None, train=True):
        set_seed(42)
        dtype = torch.float32 if self.args.cpu_test else torch.bfloat16
        base = AutoModelForCausalLM.from_pretrained(
            self.args.model, local_files_only=True, torch_dtype=dtype,
            attn_implementation="sdpa", device_map={"": self.device})
        if source is not None:
            return PeftModel.from_pretrained(base, str(source), is_trainable=train,
                                              local_files_only=True).eval()
        adapter = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                             "up_proj", "gate_proj", "down_proj"],
                             task_type="CAUSAL_LM")
        return get_peft_model(base, adapter).eval()

    def reader(self, stage=None, train=False):
        source = self.out / stage / "adapter" if stage else None
        model = self.make(source, train=train)
        return Reader(model, self.tok, self.labels, reason_tokens=self.reason_tokens,
                      query_tokens=self.query_tokens, batch=self.batch,
                      head_path=source / "head.safetensors" if source else None)

    def training(self, name, path):
        if name in ("d0", "d1", "t0", "t1", "q0"):
            warm = name == "q0"
            reader = self.reader("t1" if warm else None, train=True)
            supervised(reader, self.train, self.targets, self.index,
                       "fixed" if name.endswith("1") else "none", name.startswith("t"), path,
                       epochs=1 if warm or self.smoke else 2, effective=1 if self.smoke else 16,
                       micro=self.micro, limit=2 if self.smoke else None, query_only=warm)
        elif name in ("q1", "reason_only"):
            reader = self.reader("q0", train=True)
            train_policy(reader, self.train, self.targets, self.index, path, steps=self.steps,
                         prompts=self.prompts, group_size=self.group, micro=self.micro,
                         query_credit=name == "q1")
        elif name == "writer":
            reader = self.reader("q1")
            model = self.make()
            reward = WriterReward(reader, self.cards, self.targets, path / "credit.jsonl")
            pairs = None if self.smoke else reward.reachable(self.scenes, self.train, path / "pairs.json")
            train_writer(model, self.tok, self.scenes, self.train, reward_fn=reward, out=path,
                         batch=self.prompts, micro=self.micro, steps=self.steps, warm_steps=self.steps,
                         group=self.group, pairs=pairs)
            rl = [r for r in rows(path / "steps.jsonl") if r["stage"] == "rl"]
            changes = sum(r["updated"] for r in rl)
            save(path / "updates.json", dict(attempts=len(rl), updates=changes,
                                             zero_variance_groups=sum(r["zero_variance_groups"] for r in rl)))
            if not changes:
                print("NO_WRITER_SIGNAL: all writer groups tied. No RL improvement can be claimed.")
        else:
            raise KeyError(name)

    def verify_or_run(self, name, *, allow_train):
        path = self.out / name
        done = path / "complete.json"
        if done.exists():
            if load(done)["files"] != fingerprints(path):
                raise RuntimeError(f"Missing or changed checkpoint at {path}")
            print("Verified", name, flush=True)
            return
        if not allow_train:
            raise RuntimeError(f"Missing trained stage {name}")
        path.mkdir(exist_ok=True)
        print("Starting", name, flush=True)
        start = time.monotonic()
        self.training(name, path)
        clear_memory()
        files = fingerprints(path)
        required = (["warm/adapter_model.safetensors", "rl/adapter_model.safetensors"] if name == "writer"
                    else ["adapter/head.safetensors", "adapter/adapter_model.safetensors"])
        if not all(f in files for f in required):
            raise RuntimeError(f"Incomplete stage {name}")
        save(done, dict(files=files, seconds=time.monotonic() - start))

    def bank(self, name):
        path = self.out / f"bank_{name}.json"
        scenes = self.scenes[:12] if self.smoke else self.scenes
        if not path.exists():
            writer = self.make(self.out / "writer" / name, train=False)
            choices = choose_cards(writer, self.tok, scenes, batch=self.batch)
            save(path, choices)
        return load(path)

    def run(self):
        if self.args.action == "check":
            print("CHECK_OK")
            return
        settings = self.out / "run.json"
        benchmark = self.out / "benchmark.json"
        if self.args.action in ("bench", "all") and not settings.exists() and not benchmark.exists():
            from .benchmark import benchmark_batches
            save(benchmark, dict(inputs=self.inputs, **benchmark_batches(self)))
            clear_memory()
        if benchmark.exists():
            bench = load(benchmark)
            if bench["inputs"] != self.inputs:
                raise ValueError("Benchmark belongs to other code, model or data. Choose a new OUT.")
            self.micro = self.args.micro or bench["micro"]
            self.batch = self.args.generate_batch or bench["generate_batch"]
        if self.args.action == "bench":
            if not benchmark.exists():
                raise RuntimeError("Training already configured without bench. Choose a separate OUT.")
            print("BENCH_OK", self.micro, self.batch)
            return
        if not self.smoke and self.args.action == "train" and not benchmark.exists():
            raise ValueError("Run bench or all first")
        signature = dict(**self.inputs, micro=self.micro, generate_batch=self.batch, steps=self.steps,
                         prompts=self.prompts, group=self.group, reason_tokens=self.reason_tokens,
                         query_tokens=self.query_tokens)
        if settings.exists() and load(settings) != signature:
            raise ValueError("Experiment changed; give the new run a fresh OUT directory.")
        if not settings.exists():
            save(settings, signature)
        for name in STAGES:
            self.verify_or_run(name, allow_train=self.args.action != "evaluate")
            if name == self.args.through:
                return
        if self.args.action == "train":
            return
        choices = {name: self.bank(name) for name in ("warm", "rl")}
        clear_memory()
        if self.smoke:
            reader = self.reader("q1")
            sample = self.train[:2]
            results = reader.predict(sample, Index(cards_from_choices(self.scenes[:12], choices["rl"])),
                                     "query", True)
            if len(results) != 2 or not all(abs(sum(r["probs"]) - 1) < 1e-4 for r in results):
                raise RuntimeError("Reload check failed")
            save(self.out / "reload.json", results)
            print("CPU_TINY_OK" if self.args.cpu_test else "HISTORY28_GPU_SMOKE_OK")
            return
        from .evaluation import evaluate
        evaluate(out=self.out, test=rows(self.data / "test.jsonl"), scenes=self.scenes,
                 load_reader=self.reader, writer_choices=choices, batch=self.batch)
        if self.args.action == "all":
            score_outputs(self.args)


def score_outputs(args):
    from .evaluation import report
    data = args.experiment / "data"
    expected = load(data / "manifest.json")["output_sha256"]
    for name in ("test_labels.jsonl", "test.jsonl", "labels.json"):
        if sha(data / name) != expected[name]:
            raise ValueError("Changed scoring data: " + name)
    report(data, args.out / "formal")
    print("HISTORY28_REPORT_OK", flush=True)


def main():
    args = arguments()
    if args.action == "report":
        return score_outputs(args)
    if args.cpu_test:
        torch.set_num_threads(4)
    Pipeline(args).run()


if __name__ == "__main__":
    main()
