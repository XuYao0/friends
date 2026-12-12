"""Held-out only. Freeze Writer, queries, past-only evidence and codebooks before scoring."""
from __future__ import annotations

import json
from statistics import fmean

from ..evaluation.frozen_emotion import messages, ordered_labels
from ..history28 import metrics
from ..history28.preflight import load, rows, save, sha
from .dataset import reader_text, shift


def questions(pipe):
    meta = load(pipe.data / "manifest.json")
    if sha(pipe.data / "test.jsonl") != meta["output_sha256"]["test.jsonl"]:
        raise ValueError("Holdout differs from 058")
    test = rows(pipe.data / "test.jsonl")
    episodes = {r["episode"] for r in test}
    if (len(test) != 339 or len({r["id"] for r in test}) != 339 or len(episodes) != 45
            or episodes.intersection(r["episode"] for r in pipe.train)):
        raise ValueError("Invalid holdout episodes or IDs")
    return test


def select(row, index, search=None, *, within=False, fixed=None):
    if fixed is not None:
        hits = fixed
    elif search is not None and search["valid"]:
        hits = index.search(row, search["query"], same_episode=within)
    else:
        hits = []
    hits = sorted(hits, key=lambda h: h["order"])
    return dict(id=row["id"], text=reader_text(row, hits), retrieved=[h["id"] for h in hits],
                query=search["query"] if search else None, valid=search["valid"] if search else True,
                query_tokens=search["input_tokens"] if search else 0)


def main_conditions(pipe, test, export):
    # Both retrieval policies see exactly the same local input on either bank.
    out = pipe.main / "test"
    sft = pipe.generate("retriever", test, "retriever_sft", out / "cache/sft")
    rl = pipe.generate("retriever", test, "retriever_grpo", out / "cache/grpo")
    earlier, final = pipe.index("background"), pipe.index("bank")
    conditions = {"Local": [select(q, None) for q in test]}
    if pipe.args.pairing == "random":
        conditions["E"] = [select(q, final, rl[q["id"]]) for q in test]
        return conditions
    for name, index, searches in (("A", earlier, sft), ("B", earlier, rl), ("C", final, sft),
                                  ("D", final, rl), ("Within", final, rl)):
        if not export or name in ("A", "D"):
            conditions[name] = [select(q, index, searches[q["id"]], within=name == "Within")
                                for q in test]
    return conditions


def write_rows(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def blind_export(out, conditions, labels):
    # Do not send any requests. The join key and codebook stay off the message body.
    for name, group in conditions.items():
        records = []
        for row in group:
            book = ordered_labels(row["id"], labels)
            records.append(dict(id=row["id"], messages=messages(book, row["text"]), codebook=book))
        write_rows(out / "transfer" / (name + ".jsonl"), records)


def summarize(data, out, predictions):
    meta = load(data / "manifest.json")
    if sha(data / "test_labels.jsonl") != meta["output_sha256"]["test_labels.jsonl"]:
        raise ValueError("Holdout supervision differs from 058")
    key = "Friends_history_051_057/test/votes.jsonl"
    votes_file = data.parent.parent / key
    if sha(votes_file) != meta["source_sha256"][key]:
        raise ValueError("Holdout ballot file changed")
    votes = {v["id"]: v for v in rows(votes_file)}
    result = {}
    for name, group in predictions.items():
        report = metrics.score(data, group)
        report["mean_input_tokens"] = fmean(r["input_tokens"] + r["query_tokens"] for r in group)
        report["mean_thinking_tokens"] = fmean(r["thinking_tokens"] for r in group)
        report["nonempty"] = sum(bool(r["retrieved"]) for r in group)
        report["invalid_queries"] = sum(not r["valid"] for r in group)
        report["source_hits"] = sum(bool(set(r["retrieved"]) & set(votes[r["id"]]["sources"]))
                                    for r in group)
        result[name] = report
        print(name, report["sol"], flush=True)
    comparisons = [("Local", k) for k in predictions if k != "Local"]
    comparisons += [("A","B"), ("A","C"), ("A","D"), ("B","D"), ("C","D"), ("Within","D"), ("E","D")]
    comparisons = {f"{a}->{b}": metrics.compare(data, predictions[a], predictions[b])
                   for a,b in comparisons if a in predictions and b in predictions}
    # Report both the earlier Sol split and the same two-voter split used for pairing.
    groups = {}
    for key, moved in (("unchanged", False), ("changed", True), ("incomplete", None)):
        ids = {uid for uid,v in votes.items() if shift(v) == moved}
        if not ids:
            continue
        arms = {}
        local = {r["id"]: r["pred"] for r in predictions["Local"]}
        from ..evaluation.frozen_emotion_data import _classification
        for name, group in predictions.items():
            part = [r for r in group if r["id"] in ids]
            data_rows = [(votes[r["id"]]["history"]["sol"]["primary"], r["pred"], local[r["id"]])
                         for r in part]
            arms[name] = dict(_classification([(y,p) for y,p,_ in data_rows], load(data / "labels.json")),
                              corrected=sum(y == p and y != b for y,p,b in data_rows),
                              regressed=sum(y != p and y == b for y,p,b in data_rows))
        groups[key] = arms
    summary = dict(conditions=result, comparisons=comparisons, by_vote_shift=groups,
                   by_sol_change=metrics.by_local_change(data, predictions))
    if set("ABCD") <= set(predictions):
        summary["interaction"] = metrics.interaction(data, predictions)
    save(out / "metrics.json", summary)
    return {name: round(row["sol"]["weighted_f1"], 6) for name,row in result.items()}


def evaluate(pipe):
    test = questions(pipe)
    action = pipe.args.action
    out = pipe.branch / ("baselines" if action == "baselines" else "test")
    if action == "baselines":
        from .baselines import baseline_conditions
        conditions = baseline_conditions(pipe, test, out)
    else:
        conditions = main_conditions(pipe, test, action == "export")
    if action == "export" or (action == "eval" and pipe.args.pairing == "main"):
        blind_export(out, {k: conditions[k] for k in ("Local","A","D")}, pipe.labels)
        if action == "export":
            return dict(rows=3 * len(test), requests_sent=0)
    predictions = {}
    for name, group in conditions.items():
        records = []
        for start in range(0, len(group), 32):
            batch = group[start:start+32]
            answers = pipe.reader.batch([(r["id"], r["text"]) for r in batch])
            records.extend({**r, **s} for r,s in zip(batch, answers, strict=True))
            print(f"061 {name}: {len(records)}/{len(group)}", flush=True)
        write_rows(out / (name + ".jsonl"), records)
        predictions[name] = records
    if action == "eval" and pipe.args.pairing == "random":
        main = pipe.main / "test/D.jsonl"
        if main.exists():
            predictions["D"] = rows(main)
    return dict(weighted_f1=summarize(pipe.data, out, predictions))
