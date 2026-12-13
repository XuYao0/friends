"""061 inference only. Replay the same holdout against the original Astra teacher."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from time import monotonic

from ..emotion_memory.dataset import shift
from ..emotion_memory.evaluation import select, write_rows
from ..emotion_memory.reader import FrozenReader
from ..history28 import metrics
from ..history28.preflight import load, rows, save, sha
from ..history28.retrieval import Index, parse_query
from .frozen_emotion_data import _classification


ORIGINAL = ("Local", "A", "B", "C", "D", "Within")
SCORE = ("id", "pred", "probs", "receipt", "input_tokens", "thinking_tokens", "forced_close")


def digest(identity, row):
    return sha256(json.dumps([identity, row["id"], row["text"]]).encode()).hexdigest()


def check_files(data, experiment, result):
    inputs = experiment / "astra"
    source = load(inputs / "source.json")
    config = load(result / "config/source.json")
    pinned = load(data / "manifest.json")["output_sha256"]
    if source["test_sha256"] != pinned["test.jsonl"]:
        raise ValueError("061 Astra queries belong to a different split")
    for root, files in ((inputs, source["files"]), (result, source["original_061"]),
                        (data, {k: pinned[k] for k in ("test.jsonl", "scenes.jsonl", "labels.json")}),
                        (Path(__file__).resolve().parents[1], config["code"])):
        for filename, expected in files.items():
            if sha(root / filename) != expected:
                raise ValueError(f"Changed 061 input: {root/filename}")
    return config["reader"]


def search_args(record, teacher, mode):
    """A changed query has no measured Qwen3 query-token count."""
    if mode == "query":
        return dict(query=teacher, valid=True, input_tokens=None)
    if mode == "terms" and record["valid"]:
        # Do not fix the old invalid action, change names or add an extra search.
        query = {**record["query"], "keywords": teacher["keywords"]}
        if not query["keywords"] and not query["people"]:
            raise ValueError(f"Empty keyword-only action: {record['id']}")
        return dict(query=query, valid=True, input_tokens=None)
    return dict(query=record["query"], valid=record["valid"], input_tokens=record["query_tokens"])


def conditions(test, scenes, student, teacher, queries, original):
    ids = [r["id"] for r in test]
    if (list(queries) != ids or [r["id"] for r in original] != ids or
            not teacher.keys() <= student.keys()):
        raise ValueError("Unaligned scenes or test IDs")
    full = Index(scenes, student)
    astra = Index(scenes, {k: teacher.get(k, "SKIP") for k in student})
    matched = Index(scenes, {k: v if k in teacher else "SKIP" for k, v in student.items()})
    groups = {k: [] for k in ("AstraWriter", "Keywords", "AstraKeywords", "AstraQuery",
                              "AstraBoth", "MatchedD", "MatchedKeywords", "MatchedQuery")}
    for row, old in zip(test, original, strict=True):
        query = parse_query(json.dumps(queries[row["id"]]))
        if query["action"] != "search_memory":
            raise ValueError(f"Expected a blind search at {row['id']}")
        base, new, terms = (search_args(old, query, change) for change in ("old", "query", "terms"))
        replay = select(row, full, base)
        if any(old[k] != value for k, value in replay.items()):
            raise ValueError(f"Failed to reproduce original D: {row['id']}")
        groups["AstraWriter"].append(select(row, astra, base))
        groups["AstraQuery"].append(select(row, full, new))
        groups["Keywords"].append(select(row, full, terms))
        groups["AstraKeywords"].append(select(row, astra, terms))
        groups["AstraBoth"].append(select(row, astra, new))
        # No need to rescore a search if all its top three are in the shared catalog.
        for name, search, prior in (("MatchedD", base, replay),
                                    ("MatchedKeywords", terms, groups["Keywords"][-1]),
                                    ("MatchedQuery", new, groups["AstraQuery"][-1])):
            groups[name].append(prior if all(k in teacher for k in prior["retrieved"])
                                else select(row, matched, search))
    return groups


def retrieval(group, votes):
    result = dict(nonempty=sum(bool(r["retrieved"]) for r in group),
                  invalid=sum(not r["valid"] for r in group))
    for span in ("all", "same", "mixed", "cross"):
        part = [r for r in group if span == "all" or votes[r["id"]]["span"] == span]
        hits = [set(r["retrieved"]).intersection(votes[r["id"]]["sources"]) for r in part]
        result[span] = dict(n=len(part), hits=sum(bool(h) for h in hits),
                            cross_hits=sum(any(s[:6] != r["id"][:6] for s in h)
                                           for r, h in zip(part, hits, strict=True)))
    return result


def summarize(data, predictions, votes, report):
    labels = load(data / "labels.json")
    scores = {}
    for name, group in predictions.items():
        score = metrics.score(data, group)
        score["mean_reader_input_tokens"] = fmean(r["input_tokens"] for r in group)
        score["mean_thinking_tokens"] = fmean(r["thinking_tokens"] for r in group)
        scores[name] = score
        print(name, score["sol"], flush=True)
    pairs = [("Local", k) for k in predictions if k != "Local"]
    pairs += [("D", "Keywords"), ("D", "AstraQuery"), ("D", "AstraWriter"),
              ("Keywords", "AstraQuery"), ("AstraWriter", "AstraKeywords"),
              ("MatchedD", "MatchedKeywords"), ("MatchedKeywords", "AstraKeywords"),
              ("AstraKeywords", "AstraBoth"),
              ("D", "AstraBoth"), ("AstraQuery", "AstraBoth"), ("AstraWriter", "AstraBoth"),
              ("MatchedD", "AstraWriter"), ("MatchedD", "MatchedQuery"),
              ("MatchedQuery", "AstraBoth"), ("MatchedD", "AstraBoth")]
    paired = {f"{a}->{b}": metrics.compare(data, predictions[a], predictions[b]) for a,b in pairs}
    subsets = {}
    for key, moved in (("changed", True), ("unchanged", False), ("incomplete", None)):
        ids = {uid for uid, v in votes.items() if shift(v) == moved}
        subsets[key] = {name: _classification(
            [(votes[r["id"]]["history"]["sol"]["primary"], r["pred"]) for r in group if r["id"] in ids],
            labels) for name, group in predictions.items()}
    grids = dict(keywords=("MatchedD", "MatchedKeywords", "AstraWriter", "AstraKeywords"),
                 full_query=("MatchedD", "MatchedQuery", "AstraWriter", "AstraBoth"))
    return dict(conditions=scores, comparisons=paired, retrieval=report,
                by_vote_shift=subsets, by_sol_change=metrics.by_local_change(data, predictions),
                interaction_grid={k: list(v) for k,v in grids.items()},
                interaction={k: metrics.interaction(data, dict(zip(
                    "ABCD", (predictions[name] for name in arm_names), strict=True)))
                    for k, arm_names in grids.items()})


def reuse(previous, identity):
    cache = {}
    for records in previous.values():
        for row in records:
            key = digest(identity, row)
            answer = {k: row[k] for k in SCORE}
            if row["receipt"] != key or cache.setdefault(key, answer) != answer:
                raise ValueError(f"Conflicting original score for {row['id']}")
    return cache


def evaluate(reader, groups, previous, out, identity):
    if reader.identity != identity:
        raise ValueError("Different Qwen4 build, template settings, labels or tokens")
    cache = reuse(previous, identity)
    missing = {digest(identity, r) for group in groups.values() for r in group} - cache.keys()
    total = len(missing)
    start = monotonic()
    predictions = {name: previous[name] for name in ("Local", "D")}
    for name, group in groups.items():
        print(f"061 {name}: {sum(digest(identity,r) not in cache for r in group)} uncached inputs",
              flush=True)
        records = []
        for offset in range(0, len(group), 32):
            batch = group[offset:offset+32]
            needed = [r for r in batch if digest(identity, r) not in cache]
            if needed:
                answers = reader.batch([(r["id"], r["text"]) for r in needed])
                for r, score in zip(needed, answers, strict=True):
                    key = digest(identity, r)
                    if score["id"] != r["id"] or score["receipt"] != key:
                        raise ValueError("Reader returned a mismatched response")
                    cache[key] = score
                    missing.remove(key)
            records.extend({**r, **cache[digest(identity,r)]} for r in batch)
            if needed or len(records) == len(group):
                speed = reader.n / max(1e-6, monotonic()-start)
                print(f"061 {name} {len(records)}/{len(group)}, overall {total-len(missing)}/{total}, "
                      f"new {reader.n} at {speed:.3f} inputs/s", flush=True)
        write_rows(out / f"{name}.jsonl", records)
        predictions[name] = records
    return predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "plan", "run", "score"])
    p.add_argument("--experiment", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="Separate directory for the supplement")
    p.add_argument("--url", default="http://127.0.0.1:8061")
    args = p.parse_args()
    exp, out = args.experiment.resolve(), args.out.resolve()
    data = next(exp.parent.glob("058_Friends*/data"))
    base = exp / "server_result"
    inputs = exp / "astra"
    identity = check_files(data, exp, base)
    if args.action == "check":
        print("061 Astra data and frozen code checksums OK")
        return
    if out in (base, base / "main", base / "main/test", inputs):
        raise ValueError("Use an independent output directory")
    out.mkdir(exist_ok=True, parents=True)
    test, scenes = rows(data / "test.jsonl"), rows(data / "scenes.jsonl")
    previous = {k: rows(base / f"main/test/{k}.jsonl") for k in ORIGINAL}
    bank = {k: v["summary"] for k,v in load(base / "main/bank/memories.json").items()}
    groups = conditions(test, scenes, bank, load(inputs / "bank.json"),
                        load(inputs / "queries.json"), previous["D"])
    # No annotation or target labels are read until all retrieval decisions are final.
    vote_file = "Friends_history_051_057/test/votes.jsonl"
    meta = load(data / "manifest.json")
    if (sha(exp.parent / vote_file) != meta["source_sha256"][vote_file] or
            sha(data / "test_labels.jsonl") != meta["output_sha256"]["test_labels.jsonl"]):
        raise ValueError("Holdout labels changed")
    votes = {r["id"]: r for r in rows(exp.parent / vote_file)}
    seen = set(reuse(previous, identity))
    report = {}
    for name, group in {"D": previous["D"], **groups}.items():
        new = {digest(identity, r) for r in group} - seen
        seen.update(new)
        report[name] = dict(retrieval(group, votes), new_vs_earlier_groups=len(new))
        print(f"061 {name}: source {report[name]['all']['hits']}/{len(group)}, "
              f"{len(new)} additional Reader inputs", flush=True)
    source = dict(teacher=sha(inputs / "source.json"), script=sha(Path(__file__)), reader=identity)
    marker = out / "source.json"
    if marker.exists() and load(marker) != source:
        raise ValueError("Different supplement inputs or code. Choose a new output directory.")
    if args.action == "score":
        if load(marker) != source or load(out / "retrieval.json") != report:
            raise ValueError("Saved run differs from the retrieval replay")
        predictions = {k: previous[k] for k in ("Local", "D")}
        for name, group in groups.items():
            records = rows(out / f"{name}.jsonl")
            for r, saved in zip(group, records, strict=True):
                if any(saved[k] != value for k,value in r.items()):
                    raise ValueError(f"Changed {name} at {r['id']}")
            predictions[name] = records
        reuse(predictions, identity)
        if summarize(data, predictions, votes, report) != load(out / "metrics.json"):
            raise ValueError("Recalculated metrics differ")
        print("061 Astra verified")
        return
    save(marker, source)
    save(out / "retrieval.json", report)
    if args.action == "plan":
        return
    reader = FrozenReader(args.url, load(data / "labels.json"), out, 8)
    predictions = evaluate(reader, groups, previous, out, identity)
    save(out / "metrics.json", summarize(data, predictions, votes, report))
    print(f"061 Astra complete: {out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
