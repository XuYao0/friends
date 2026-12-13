"""063: complete the three-policy x two-card evaluation from frozen queries."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .emotion_memory.evaluation import questions, write_rows
from .emotion_memory.pipeline import check_files
from .emotion_memory.reader import FrozenReader
from .history28 import metrics
from .history28.preflight import load, rows, save, sha
from .retriever_cards import evaluation
from .retriever_cards.data import Corpus
from .retriever_cards.pipeline import Experiment


# The completed four-arm run in gp ff64c54. Its training code is hash-bound.
FOUR = "0ecc34ab6e6cfbc30cf1da6c06ea722beeef888c780398ddb5b45a93cc96434a"
STAGE = "nocards_test"
WITH = ("SFT", "Original", "WithCards")
WITHOUT = ("SFTNoCards", "OriginalNoCards", "NoCards")
SCORE = ("id", "receipt", "pred", "probs", "input_tokens", "thinking_tokens", "forced_close")


def key(row):
    return row["id"], row["text"]


def remember(cache, identity, request, result):
    uid, text = request
    digest = sha256(json.dumps([identity, uid, text]).encode()).hexdigest()
    if result["id"] != uid or result["receipt"] != digest:
        raise ValueError(f"Wrong Reader receipt for {uid}")
    # Never copy another policy's query, token count for retrieval or ranking.
    score = {k: result[k] for k in SCORE}
    if cache.setdefault(request, score) != score:
        raise ValueError(f"Conflicting predictions for {uid}")


def verify_row(expected, actual):
    if any(actual[k] != v for k, v in expected.items()):
        raise ValueError(f"Unpaired input at {expected['id']}")


def prepare(corpus, out):
    folder = out / "main/dynamic_test"
    if sha(folder / "complete.json") != FOUR:
        raise ValueError("Expected the completed 063 four-arm evaluation from gp ff64c54")
    check_files(folder, {k: v for k, v in load(folder / "complete.json")["files"].items()
                         if "/" not in k})
    config = load(out / "config/source.json")
    check_files(Path(__file__).parent, config["code"])
    identity = sha256(json.dumps(load(out / "reader.json"), sort_keys=True).encode()).hexdigest()
    if identity != config["reader"] or config["data"] != corpus.hashes:
        raise ValueError("063 Reader or data changed")
    test = questions(corpus)
    arms = evaluation.verify(corpus, test, folder)
    plans, cache = {}, {}
    for rich, plain in zip(WITH[:2], WITHOUT[:2], strict=True):
        calls = rows(folder / f"{rich}_queries.jsonl")
        if len(calls) != len(test):
            raise ValueError(f"Incomplete {rich} queries")
        pairs = evaluation.pairs(corpus, test, {q["id"]: q for q in calls})
        arms[rich] = rows(folder / f"{rich}.jsonl")
        for (_, expected), actual in zip(pairs, arms[rich], strict=True):
            verify_row(expected, actual)
        plans[plain] = [a for a, _ in pairs]
    for arm in arms.values():
        for row in arm:
            remember(cache, identity, key(row), row)
    return identity, arms, plans, cache


def missing(plans, cache):
    todo = {}
    for name, arm in plans.items():
        keys = [key(r) for r in arm if key(r) not in cache]
        print(f"063 {name}: {len(arm)-len(keys)} reused from four arms, {len(keys)} missing")
        todo.update(dict.fromkeys(keys))
    print(f"063 unique Reader inputs to supplement: {len(todo)}", flush=True)
    return list(todo)


def infer(reader, identity, todo, cache, plans, dest):
    if reader.identity != identity:
        raise ValueError("A3B build, labels, seed or Thinking settings differ from 063")
    for start in range(0, len(todo), 32):
        batch = todo[start:start + 32]
        for request, result in zip(batch, reader.batch(batch), strict=True):
            remember(cache, identity, request, result)
        print(f"063 nocards: {start+len(batch)}/{len(todo)} unique inputs", flush=True)
    for name, arm in plans.items():
        write_rows(dest / f"{name}.jsonl", ({**r, **cache[key(r)]} for r in arm))


def score(corpus, identity, arms, plans, cache, dest):
    for name, plan in plans.items():
        arms[name] = rows(dest / f"{name}.jsonl")
        for expected, pred in zip(plan, arms[name], strict=True):
            verify_row(expected, pred)
            remember(cache, identity, key(expected), pred)
    # Do not consult any holdout answer until both new arms pass blind verification.
    labels = corpus.data / "test_labels.jsonl"
    if sha(labels) != load(corpus.data / "manifest.json")["output_sha256"][labels.name]:
        raise ValueError("Frozen test labels changed")
    conditions = {n: metrics.score(corpus.data, arms[n]) for n in (*WITH, *WITHOUT)}
    comparisons = {}
    for a, b, c in (WITHOUT, WITH):
        for first, second in ((a, b), (a, c), (b, c)):
            comparisons[first, second] = metrics.compare(corpus.data, arms[first], arms[second])
    for a, b in zip(WITHOUT, WITH, strict=True):
        comparisons[a, b] = metrics.compare(corpus.data, arms[a], arms[b])
    report = dict(conditions=conditions, comparisons={f"{a}->{b}": v for (a, b), v in comparisons.items()})
    for name, result in conditions.items():
        sol = result["sol"]
        print(f"063 {name}: {sol['hits']}/{sol['n']} accuracy {100*sol['accuracy']:.2f}% "
              f"Sol weighted F1 {100*sol['weighted_f1']:.3f}%")
    for name, result in report["comparisons"].items():
        print(name, "WF1 pp", round(100*result["delta_weighted_f1"]["estimate"], 3),
              "corrected", result["corrected"], "regressed", result["regressed"])
    return report


class Supplement(Experiment):
    """Reuse the stage lock/manifest and progress protocol without loading Qwen3."""

    def __init__(self, args):
        self.args, self.main = args, args.out / "main"
        self.corpus = Corpus(args.experiment)
        self.inputs = prepare(self.corpus, args.out)
        self.identity, _, self.plans, self.cache = self.inputs
        self.todo = missing(self.plans, self.cache)
        self.parent = dict(dynamic_test=FOUR, reader=self.identity, implementation=sha(Path(__file__)))

    def evaluate(self, dest):
        # A separate raw cache makes restarts cheap and protects the four-arm metadata.
        root = self.args.out / "nocards_reader"
        root.mkdir(exist_ok=True)
        reader = FrozenReader(self.args.url, self.corpus.labels, root, 8)
        infer(reader, self.identity, self.todo, self.cache, self.plans, dest)
        report = score(self.corpus, *self.inputs, dest)
        save(dest / "metrics.json", report)
        return dict(unique_supplement=len(self.todo), new=reader.n, cached=reader.hits,
                    sol_weighted_f1_pct={k: round(100*v["sol"]["weighted_f1"], 3)
                                         for k, v in report["conditions"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "nocards", "score-nocards"))
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:8063")
    p.add_argument("--sync", action="store_true")
    args = p.parse_args()
    pipe = Supplement(args)
    if args.action == "score-nocards":
        dest = pipe.main / STAGE
        marker = load(dest / "complete.json")
        if marker["parent"] != pipe.parent:
            raise ValueError("Wrong supplement parent")
        check_files(dest, marker["files"])
        if score(pipe.corpus, *pipe.inputs, dest) != load(dest / "metrics.json"):
            raise ValueError("Recomputed metrics differ")
        print("063 six-arm scores verified")
    elif args.action == "nocards":
        pipe.stage(STAGE, Supplement.evaluate)


if __name__ == "__main__":
    main()
