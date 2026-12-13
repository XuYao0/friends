"""063 retrain Retriever with fixed memories and evaluate paired card visibility."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import subprocess
import time

from ..emotion_memory.evaluation import questions
from ..emotion_memory.pipeline import bind, check_dependencies, check_files, release
from ..emotion_memory.dataset import GAP, SEED
from ..history28.pipeline import Pipeline as Qwen3
from ..history28.preflight import load, save, sha
from ..history28.retrieval import parse_query
from . import evaluation
from .data import Corpus, replay


def tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def check(a, corpus):
    stats = replay(corpus)
    if stats != dict(source_hits=1130, questions_with_cards=1214, cards=2799):
        raise ValueError("Search differs from the frozen 062 training replay")
    if a.action == "audit":
        return
    import torch
    from .training import examples
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one BF16 policy GPU to Python")
    check_dependencies(corpus.data.parent)
    print("063 checking Qwen3-4B files on disk (SHA-256)", flush=True)
    check_files(a.model, load(corpus.data.parent / "base_model.json"))
    turns = examples(corpus, tokenizer(a.model))
    print("063 validated", len(turns), "targets, longest", max(len(t.response) for t in turns), flush=True)


def signature(a, corpus, reader):
    root = Path(__file__).resolve().parents[1]
    code = [root / "evaluation/frozen_emotion.py"]
    for folder in ("history28", "emotion_memory", "retriever_cards"):
        code.extend((root / folder).glob("*.py"))
    return dict(code={str(p.relative_to(root)): sha(p) for p in sorted(code)},
                model=load(corpus.data.parent / "base_model.json"), data=corpus.hashes,
                reader=reader.identity, gap=GAP, seed=SEED, epochs=a.epochs,
                steps=a.steps, smoke=a.action == "smoke",
                deps={n: importlib.metadata.version(n) for n in
                      ("torch", "transformers", "peft", "accelerate", "tokenizers", "numpy")})


class Experiment(Qwen3):
    """Reuse only the original Qwen3 LoRA factory. Own all 063 artifacts."""

    def __init__(self, a, corpus):
        from ..emotion_memory.reader import FrozenReader
        self.args, self.corpus = a, corpus
        self.main = a.out / "main"
        self.tok = tokenizer(a.model)
        self.reader = FrozenReader(a.url, corpus.labels, a.out, 8)
        bind(a.out / "config", signature(a, corpus, self.reader))

    def progress(self, stage, state, **details):
        path = self.args.out / "progress/main.json"
        path.parent.mkdir(exist_ok=True)
        record = load(path) if path.exists() else dict(completed={})
        if state == "done":
            record["completed"][stage] = details
        record.update(stage=stage, state=state, details=details, pid=os.getpid(),
                      time=datetime.now(timezone.utc).isoformat())
        save(path, record)
        print(f"063 {stage}: {state}", details, flush=True)
        if self.args.sync and state in ("checkpoint", "done", "failed"):
            try:
                subprocess.run(["bash", str(self.args.experiment / "publish-progress.sh"), str(path)],
                               check=True, timeout=55)
            except (OSError, subprocess.SubprocessError) as exc:
                print("Cannot push progress. Local outputs retained.", exc, flush=True)

    def stage(self, name, fn, *, require=False):
        dest = self.main / name
        marker = dest / "complete.json"
        if require and not marker.is_file():
            raise RuntimeError(f"Missing {marker}. Use all to train before evaluating.")
        bind(dest, dict(parent=self.parent, stage=name))
        if marker.exists():
            record = load(marker)
            if record["parent"] != self.parent:
                raise ValueError(f"Wrong parent at {marker}")
            check_files(dest, record["files"])
            print("063 verified completed", name, flush=True)
        else:
            self.progress(name, "running")
            start = time.monotonic()
            try:
                stats = fn(self, dest)
                release()
                stats["elapsed_s"] = round(time.monotonic() - start, 1)
                files = {str(p.relative_to(dest)): sha(p) for p in sorted(dest.rglob("*"))
                         if p.is_file() and p.suffix not in (".tmp", ".part", ".pt")}
                save(marker, dict(parent=self.parent, stats=stats, files=files))
            except Exception as exc:
                self.progress(name, "failed", error_type=type(exc).__name__)
                raise
            self.progress(name, "done", **stats)
        self.parent = sha(marker)

    def run(self):
        from .training import grpo, sft
        self.parent = sha(self.args.out / "config/source.json")
        mode = self.args.action
        self.stage("retriever_sft", sft, require=mode == "eval")
        if mode == "smoke":
            self.stage("smoke_reader", smoke_reader)
            return
        self.stage("retriever_grpo", grpo, require=mode == "eval")
        if mode in ("all", "eval"):
            self.stage("test", evaluate)


def smoke_reader(pipe, dest):
    # Two real training items with past cards. Exercise the paired Reader path
    # with known-valid teacher calls even if a two-update policy is still malformed.
    from ..emotion_memory.actors import greedy
    corpus, test, demos = pipe.corpus, [], {}
    for row in corpus.train:
        uid = row["id"]
        query = parse_query(corpus.teachers[uid]["final"])
        scenes, cards = corpus.search.retrieve(row, query)
        if cards and scenes:
            test.append(row)
            demos[uid] = dict(id=uid, query=query, valid=True, input_tokens=0, output_tokens=0)
        if len(test) == 2:
            break
    if len(test) != 2:
        raise ValueError("Missing smoke examples")
    sampled = greedy(pipe.make, pipe.tok, "retriever", test, pipe.main / "retriever_sft/adapter",
                     dest / "searches")
    release()
    evaluation.infer(corpus, pipe.reader, test, demos, dest)
    evaluation.verify(corpus, test, dest)
    return dict(train_pairs=len(test), valid_student_queries=sum(v["valid"] for v in sampled.values()))


def evaluate(pipe, dest):
    from ..emotion_memory.actors import greedy
    corpus = pipe.corpus
    test = questions(corpus)
    src = pipe.main / "retriever_grpo"
    folder = dest / "searches"
    folder.mkdir(exist_ok=True)
    save(folder / "batch.json", load(src / "batch.json"))  # No tuning on test inputs.
    queries = greedy(pipe.make, pipe.tok, "retriever", test, src / "adapter", folder, benchmark=True)
    release()
    evaluation.infer(corpus, pipe.reader, test, queries, dest)
    return evaluation.score(corpus, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("all", "train", "eval", "smoke", "check", "audit", "score"))
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8063")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--sync", action="store_true", help="Publish aggregate stage progress only")
    a = parser.parse_args()
    a.experiment = a.experiment.resolve()
    a.out = a.out or a.experiment / ("smoke_result" if a.action == "smoke" else "server_result")
    if a.action == "smoke" and a.out.resolve() == a.experiment / "server_result":
        parser.error("smoke requires separate output")
    if min(a.epochs, a.steps) < 1 or a.patience < 0:
        parser.error("epochs and steps must be positive, patience nonnegative")
    if a.action not in ("score", "audit") and not a.model:
        parser.error("--model required on school GPU")
    corpus = Corpus(a.experiment)
    if a.action in ("audit", "check"):
        check(a, corpus)
    elif a.action == "score":
        evaluation.score(corpus, a.out / "main/test")
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        Experiment(a, corpus).run()


if __name__ == "__main__":
    main()
