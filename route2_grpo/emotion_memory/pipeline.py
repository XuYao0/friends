"""061 training and offline evaluation. One policy GPU and a local A3B service."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from ..history28.pipeline import Pipeline as Qwen3, release as release_cuda
from ..history28.preflight import load, save, sha
from ..history28.retrieval import Index
from .dataset import GAP, SEED, inputs

STAGES = ("writer_sft", "retriever_sft", "background", "writer_grpo", "bank",
          "retriever_grpo", "queries")
# These two files commit all adapter and generation chunk digests from the school run.
WRITER_058 = "7407fe09cdb7758c4dbdee0280721ddb6d75b1e126b36a74e018ffdb90e8a41e"
BANK_058 = "144e7d33b4b3554aa2a8b29742999e19449d10040bd7a2ea3ba6ea307e003124"


def release():
    # Reusing a Writer adapter or a cached bank is CPU-only. The preflight
    # process and llama-server do not initialize this process's CUDA allocator.
    import torch
    if torch.cuda.is_initialized():
        release_cuda()


def bind(folder, source):
    path = folder / "source.json"
    folder.mkdir(exist_ok=True, parents=True)
    if path.is_file():
        if load(path) != source:
            raise ValueError(f"Configuration changed at {path}. Select a new OUT.")
    elif any(folder.iterdir()):
        raise ValueError(f"Missing manifest in nonempty folder {folder}")
    else:
        save(path, source)


def check_files(directory, files):
    for name, digest in files.items():
        if sha(directory / name) != digest:
            raise ValueError(f"Checksum mismatch at {directory/name}")


def recover_writer(old, folder):
    marker = old / "writer_sft/complete.json"
    weights = old / "writer_sft/adapter/adapter_model.safetensors"
    if not weights.is_file():
        print("058 Writer adapter unavailable. Training from the 016 demonstrations.", flush=True)
        return False
    if sha(marker) != WRITER_058:
        raise ValueError("Unrecognized 058 Writer. Check its files or select --fresh-writer")
    files = load(marker)["files"]
    keys = ("adapter_config.json", "adapter_model.safetensors")
    check_files(marker.parent, {"adapter/" + k: files["adapter/" + k] for k in keys})
    (folder / "adapter").mkdir(exist_ok=True)
    for key in keys:
        shutil.copy2(weights.parent / key, folder / "adapter" / key)
    print("Reusing verified 058 Writer SFT adapter", flush=True)
    return True


def recover_bank(old, scenes):
    bank = old / "cache/writer_sft_scenes"
    if not (bank / "complete.json").exists():
        return None
    if sha(bank / "complete.json") != BANK_058:
        raise ValueError("Unrecognized 058 memory bank")
    check_files(bank, load(bank / "complete.json"))
    source = load(bank / "source.json")
    records = [row for path in sorted(bank.glob("[0-9]*.json")) for row in load(path)]
    ids = [r["id"] for r in scenes]
    if source != dict(stage=WRITER_058, ids=ids) or [r["id"] for r in records] != ids:
        raise ValueError("058 cache and Writer differ")
    return {r["id"]: r for r in records}


def bank_stats(records):
    count = sum(r["valid"] and r["summary"] != "SKIP" for r in records.values())
    if not count:
        raise RuntimeError("No valid nonempty scene summaries")
    return dict(scenes=len(records), memories=count,
                invalid=sum(not r["valid"] for r in records.values()))


def query_stats(train, records, index):
    valid = sum(r["valid"] for r in records.values())
    hits = sum(bool(index.search(q, records[q["id"]]["query"])) for q in train
               if records[q["id"]]["valid"])
    if not valid or not hits:
        raise RuntimeError(f"No usable retrieval: {valid}/{len(train)} valid, {hits} hits")
    return dict(questions=len(train), valid=valid, nonempty=hits,
                distinct=len({r["raw"] for r in records.values() if r["valid"]}))


def read_bank(folder):
    return {uid: row["summary"] for uid, row in load(folder / "memories.json").items()}


def progress(args, stage, state, **details):
    folder = args.out / "progress"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{args.pairing}.json"
    data = load(path) if path.exists() else {"completed": {}}
    if state == "done":
        data["completed"][stage] = details
    data.update(stage=stage, state=state, details=details,
                time=datetime.now(timezone.utc).isoformat(), pid=os.getpid())
    save(path, data)
    print(f"061 {stage}: {state}", details, flush=True)
    if args.sync and state in ("checkpoint", "done", "failed"):
        try:
            subprocess.run(["bash", str(args.experiment / "publish-progress.sh"), str(path)],
                           check=True, timeout=55)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Progress push failed, local results retained: {exc}", flush=True)


class Experiment(Qwen3):
    """Only inherit the original Qwen3-4B/LoRA loader. No 058 Reader or folds."""
    def __init__(self, args):
        from transformers import AutoTokenizer
        from .reader import FrozenReader

        self.args = args
        self.data = next(args.experiment.parent.glob("058_Friends*/data"))
        self.old = self.data.parent / "server_result/reward-training"
        self.main = args.out / "main"
        self.branch = args.out / args.pairing
        (self.labels, self.scenes, self.train, self.teachers, self.votes, self.pairs,
         hashes) = inputs(self.data, random_pairs=args.pairing == "random")
        self.tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.reader = FrozenReader(args.url, self.labels, args.out, args.workers)
        root = Path(__file__).parent.parent
        files = [*Path(__file__).parent.glob("*.py"), root / "evaluation/frozen_emotion.py",
                 *(root / "history28").glob("*.py")]
        signature = dict(code={str(p.relative_to(root)): sha(p) for p in sorted(files)},
                         model=load(self.data.parent / "base_model.json"), data=hashes,
                         reader=self.reader.identity, gap=GAP, seed=SEED, steps=args.steps,
                         micro=args.micro, epochs=args.epochs, fresh_writer=args.fresh_writer,
                         deps={n: importlib.metadata.version(n)
                               for n in ("torch", "transformers", "peft", "accelerate")})
        bind(args.out / "config", signature)
        self.signature = sha(args.out / "config/source.json")

    def folder(self, stage):
        common = stage in ("writer_sft", "retriever_sft", "background", "retriever_grpo", "queries")
        return (self.main if common else self.branch) / stage

    def adapter(self, stage):
        return self.folder(stage) / "adapter"

    def index(self, stage):
        return Index(self.scenes, read_bank(self.folder(stage)))

    def generate(self, role, source, stage, dest, **options):
        from .actors import greedy
        result = greedy(self.make, self.tok, role, source,
                        self.adapter(stage) if stage else None, dest, **options)
        release()
        return result

    def execute(self, stage, dest):
        from .actors import fit
        from .optimize import optimize
        from .rewards import Feedback
        a = self.args
        role = stage.split("_")[0]
        if stage.endswith("_sft"):
            reused = (role == "writer" and not a.fresh_writer and a.epochs == 2
                      and recover_writer(self.old, dest))
            if not reused:
                fit(self.make, self.tok, role, self.teachers[role],
                    self.scenes if role == "writer" else self.train, dest, a.micro, a.epochs)
            return dict(reused_058=reused, rows=len(self.teachers[role]), epochs=a.epochs)
        if stage in ("background", "bank"):
            sft = stage == "background"
            use_cache = sft and load(self.folder("writer_sft") / "complete.json")["stats"]["reused_058"]
            records = recover_bank(self.old, self.scenes) if use_cache else None
            if not records:
                records = self.generate("writer", self.scenes, "writer_sft" if sft else "writer_grpo",
                                        dest / "scenes", benchmark=True)
            stats = bank_stats(records)
            save(dest / "memories.json", records)
            if sft:
                searches = self.generate("retriever", self.train, "retriever_sft",
                                         dest / "searches", benchmark=True)
                save(dest / "queries.json", searches)
                stats.update(query_stats(self.train, searches, self.index(stage)))
            return stats
        if stage == "queries":
            records = self.generate("retriever", self.train, "retriever_grpo", dest / "searches")
            save(dest / "queries.json", records)
            return query_stats(self.train, records, self.index("bank"))

        writer = role == "writer"
        if writer:
            save(dest / "pairs.json", self.pairs)
        bg = self.folder("background")
        feedback = Feedback(self.reader, self.labels, self.train, self.votes,
                            self.index("background" if writer else "bank"),
                            pairs=self.pairs if writer else None,
                            background=load(bg / "queries.json") if writer else None)
        items = [s for s in self.scenes if s["id"] in self.pairs] if writer else self.train
        source = self.adapter(role + "_sft")
        measured = bg / ("scenes" if writer else "searches") / "batch.json"
        batch = load(measured)["batch"] if measured.exists() else 8
        return optimize(role, self.make(source), self.make(source, train=False), self.tok, items,
                        feedback, dest, steps=a.steps, micro=a.micro, batch=batch, patience=a.patience,
                        report=lambda **stats: progress(a, stage, "checkpoint", **stats))

    def run(self):
        a = self.args
        parent = self.signature
        if a.pairing == "random":
            # Both controls need the same final Retriever, trained on the main Writer.
            for stage in STAGES:
                root = self.main / stage
                marker = root / "complete.json"
                if not marker.is_file() or load(marker)["parent"] != parent:
                    raise RuntimeError(f"Complete main training first. Missing or mismatched {marker}")
                if stage in ("writer_grpo", "bank", "retriever_grpo"):
                    check_files(root, load(marker)["files"])
                parent = sha(marker)
            parent = self.signature
        for stage in STAGES:
            folder = self.folder(stage)
            marker = folder / "complete.json"
            if marker.is_file():
                info = load(marker)
                if info["parent"] != parent:
                    raise ValueError(f"Wrong parent for {stage}")
                check_files(folder, info["files"])
                print("Verified", stage, info["stats"], flush=True)
            else:
                if a.action != "train" or (a.pairing == "random" and folder.parent == self.main):
                    raise RuntimeError(f"Complete main training first. Missing {marker}")
                bind(folder, dict(parent=parent, stage=stage, branch=folder.parent.name))
                progress(a, stage, "running")
                start = time.monotonic()
                stats = self.execute(stage, folder)
                release()
                stats["elapsed_s"] = round(time.monotonic() - start, 1)
                files = [p for p in folder.rglob("*") if p.is_file() and
                         p.name not in ("resume.pt", "complete.json") and p.suffix not in (".part",".tmp")]
                save(marker, dict(parent=parent, stats=stats,
                                  files={str(p.relative_to(folder)): sha(p) for p in sorted(files)}))
                progress(a, stage, "done", **stats)
            parent = sha(marker)
            if stage == a.through or (stage == "bank" and a.pairing == "random"):
                return
        if a.action == "train":
            print("061 training complete. No test answer was used.", flush=True)


def check_dependencies(parent):
    """Inspect the actual training interpreter before hashing files or starting A3B."""
    import inspect
    import sys
    import torch
    from peft import PeftModel
    from torch.utils.checkpoint import checkpoint
    from transformers.generation.utils import GenerationMixin
    from . import actors, optimize  # Import the training path without loading weights.

    packages = ("torch", "transformers", "peft", "accelerate", "tokenizers", "numpy", "safetensors")
    versions = {name: importlib.metadata.version(name) for name in packages}
    print("061 Python", sys.version.split()[0], "Torch CUDA", torch.version.cuda, versions, flush=True)
    record = parent / "server_result/reward-training/inputs.json"
    if record.is_file():
        previous = load(record)["deps"]
        changes = {n: (v, versions[n]) for n, v in previous.items() if n in versions and versions[n] != v}
        print("061 version differences from 058 (old, current)", changes, flush=True)
    checks = (
        (GenerationMixin.generate, "use_model_defaults"),
        (PeftModel.from_pretrained, "is_trainable"),
        (PeftModel.save_pretrained, "save_embedding_layers"),
        (checkpoint, "use_reentrant"),
        (torch.load, "weights_only"),
        (actors.supervise_actions, "role"),
        (optimize.grpo_loss, "weights"),
    )
    for function, name in checks:
        params = inspect.signature(function).parameters
        if name not in params and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            raise RuntimeError(f"061 incompatible API: {function.__qualname__} lacks {name}")
    print("061 dependency interfaces OK", flush=True)


def validate(a):
    import torch
    from transformers import AutoTokenizer
    import peft
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16 policy GPU to Python")
    parent = next(a.experiment.parent.glob("058_Friends*/data")).parent
    check_dependencies(parent)
    print("061 checking Qwen3-4B files on disk (SHA-256)", flush=True)
    check_files(a.model, load(parent / "base_model.json"))
    inputs(parent / "data")
    print("policy", torch.cuda.get_device_name(), torch.__version__, "peft", peft.__version__,
          "transformers", importlib.metadata.version("transformers"),
          "tokenizer", AutoTokenizer.from_pretrained(a.model, local_files_only=True).__class__.__name__)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "train", "eval", "export", "baselines"))
    for arg in ("experiment", "out", "model"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:8061")
    p.add_argument("--through", choices=STAGES)
    p.add_argument("--pairing", choices=("main", "random"), default="main")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--fresh-writer", action="store_true",
                   help="Train Writer SFT from scratch instead of reusing the verified 058 adapter")
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--patience", type=int, default=8, help="0 disables the zero-update guard")
    p.add_argument("--sync", action="store_true", help="Publish the status JSON only")
    args = p.parse_args(argv)
    if min(args.steps, args.epochs, args.micro, args.workers) <= 0 or args.patience < 0:
        p.error("Invalid training budget")
    if args.through and args.action != "train":
        p.error("--through requires train")
    if args.pairing == "random" and (args.action not in ("train", "eval") or
                                     args.through not in (None, "writer_grpo", "bank")):
        p.error("The random control reuses both SFT policies and the main Retriever")
    return args


def main():
    args = parse_args()
    if args.action == "check":
        validate(args)
        return
    try:
        pipe = Experiment(args)
        pipe.run()
        if args.action in ("eval", "export", "baselines"):
            from .evaluation import evaluate
            progress(args, args.action, "running")
            summary = evaluate(pipe)
            progress(args, args.action, "done", **summary)
    except Exception as exc:
        path = args.out / "progress" / (args.pairing + ".json")
        last = load(path) if path.exists() else {}
        active = last.get("pid") == os.getpid() and last.get("state") in ("running", "checkpoint")
        stage = last["stage"] if active else args.action
        # Record the failing line before the synchronous Git push. Keep message text on CPFS.
        stats = last["details"] if active else {}
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        where = f"{Path(frame.filename).name}:{frame.lineno} {frame.name}"
        print(f"{type(exc).__name__} at {where}: {exc}", flush=True)
        progress(args, stage, "failed", error_type=type(exc).__name__, location=where, **stats)
        raise


if __name__ == "__main__":
    main()
