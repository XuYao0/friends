"""One frozen query and one scene retrieval per item, varying only prior-season cards."""
from __future__ import annotations

from statistics import fmean

from ..emotion_memory.evaluation import questions, write_rows
from ..history28 import metrics
from ..history28.preflight import load, rows, save, sha
from .reader import read, view

ARMS = ("NoCards", "WithCards")


def pairs(corpus, test, queries):
    if list(queries) != [q["id"] for q in test]:
        raise ValueError("Queries do not match the frozen question order")
    out = []
    for row in test:
        q = queries[row["id"]]
        if q["id"] != row["id"] or q["valid"] != (q["query"] is not None):
            raise ValueError("Malformed query record")
        scenes, cards = corpus.search.retrieve(row, q["query"])
        meta = dict(query=q["query"], valid=q["valid"], query_tokens=q["input_tokens"] + q["output_tokens"])
        out.append([dict(**view(row, scenes, visible), **meta) for visible in ([], cards)])
    return out


def infer(corpus, reader, test, queries, folder):
    # Save the blind decisions before the first Reader call. Reuse the exact same
    # answer when a person lacks a past card (FrozenReader deduplicates by ID and text).
    write_rows(folder / "queries.jsonl", queries.values())
    plan = pairs(corpus, test, queries)
    total = len(plan)
    covered = sum(bool(b["cards"]) for _, b in plan)
    print(f"063 paired evaluation: {total} questions, {covered} with cards, "
          f"{total + covered} unique Reader inputs", flush=True)
    for offset in range(0, total, 16):
        batch = plan[offset:offset + 16]
        read(reader, [v for pair in batch for v in pair])
        print(f"063 NoCards + WithCards: {offset+len(batch)}/{total} pairs", flush=True)
    for i, name in enumerate(ARMS):
        write_rows(folder / f"{name}.jsonl", (pair[i] for pair in plan))


def verify(corpus, test, folder):
    calls = rows(folder / "queries.jsonl")
    if len(calls) != len(test):
        raise ValueError("Incomplete queries")
    plan = pairs(corpus, test, {q["id"]: q for q in calls})
    arms = {name: rows(folder / f"{name}.jsonl") for name in ARMS}
    for expected, a, b in zip(plan, *arms.values(), strict=True):
        for v, p in zip(expected, (a, b), strict=True):
            if any(p[k] != val for k, val in v.items()):
                raise ValueError(f"Unpaired query, scene, card or prompt at {v['id']}")
        if not b["cards"] and a != b:
            raise ValueError(f"Identical inputs must share one prediction at {a['id']}")
        if b["cards"] and a["receipt"] == b["receipt"]:
            raise ValueError(f"Cards were not presented at {a['id']}")
    return arms


def score(corpus, folder):
    # Both complete predictions must pass blind verification before opening answers.
    arms = verify(corpus, questions(corpus), folder)
    data = corpus.data
    manifest = load(data / "manifest.json")
    key = "Friends_history_051_057/test/votes.jsonl"
    votes = data.parent.parent / key
    if (sha(data / "test_labels.jsonl") != manifest["output_sha256"]["test_labels.jsonl"]
            or sha(votes) != manifest["source_sha256"][key]):
        raise ValueError("Frozen 058 holdout supervision changed")
    sources = {r["id"]: set(r["sources"]) for r in rows(votes)}
    reports = {}
    for name, group in arms.items():
        report = metrics.score(data, group)
        report.update(mean_input_tokens=fmean(r["input_tokens"] + r["query_tokens"] for r in group),
                      mean_thinking_tokens=fmean(r["thinking_tokens"] for r in group),
                      forced_close=sum(r["forced_close"] for r in group))
        reports[name] = report
        print(name, report["sol"], flush=True)
    a, b = arms.values()
    paired = metrics.compare(data, a, b)
    cards = sum(bool(r["cards"]) for r in b)
    result = dict(conditions=reports, comparisons={"NoCards->WithCards": paired},
                  retrieval=dict(questions=len(b), valid=sum(r["valid"] for r in b),
                                 nonempty=sum(bool(r["retrieved"]) for r in b),
                                 source_hits=sum(bool(sources[r["id"]].intersection(r["retrieved"])) for r in b),
                                 questions_with_cards=cards, cards=sum(len(r["cards"]) for r in b),
                                 changed_predictions=sum(x["pred"] != y["pred"] for x, y in zip(a, b))))
    save(folder / "metrics.json", result)
    summary = dict(with_cards=cards, corrected=paired["corrected"], regressed=paired["regressed"],
                   delta_weighted_f1_pp=round(100 * paired["delta_weighted_f1"]["estimate"], 3),
                   delta_accuracy_pp=round(100 * paired["delta_accuracy"]["estimate"], 3))
    print("063 WithCards minus NoCards (Sol)", summary, flush=True)
    return summary
