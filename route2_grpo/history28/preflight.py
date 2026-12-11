"""Replay the input pipeline with a local tokenizer, without loading any votes or weights."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from . import writer
from .reader import Reader
from .retrieval import Index, blocks, cards_from_choices, fixed_query, future_groups


# The screenplay exporter imports Python 3.12 tooling. The model environment
# can check the frozen inventory independently on Python 3.10.
SPLITS = {"train": (1353, 181), "test": (339, 45)}


def read_rows(path, fields):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if any(row.keys() != fields for row in rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected fields or duplicate IDs in {path.name}")
    return rows


def lengths(values, cap, reserve=0):
    ordered = sorted(values)
    peak = ordered[-1] + reserve
    if peak > cap:
        raise ValueError(f"Need {peak} tokens including reserve, cap is {cap}")
    return {
        "count": len(ordered), "p50": ordered[ceil(len(ordered) * 0.50) - 1],
        "p95": ordered[ceil(len(ordered) * 0.95) - 1], "max": ordered[-1],
        "reserve": reserve, "max_with_reserve": peak, "cap": cap,
    }


def reader_stats(reader, rows, index, scenes):
    # Use the same retrieval and chat templates as training. Reserve generation
    # space separately so the preflight never calls the language model.
    traces = reader.traces(rows, index, "fixed", think=False)
    coverage = Counter(same_episode_only=0, mixed=0, cross_episode_only=0, empty=0)
    same_or_future = 0
    query_inputs, responses, query_sft, no_memory, fixed = [], [], [], [], []
    for row, trace in zip(rows, traces, strict=True):
        scene = scenes[row["order"]]
        if scene["id"] != row["id"].split("_U")[0] or row["episode"] != scene["episode"]:
            raise ValueError(f"Target and scene do not match: {row['id']}")
        same_or_future += sum(c["order"] >= row["order"] for c in trace.cards)
        same = sum(scenes[c["order"]]["episode"] == row["episode"] for c in trace.cards)
        if not trace.cards:
            coverage["empty"] += 1
        elif not same:
            coverage["cross_episode_only"] += 1
        elif same == len(trace.cards):
            coverage["same_episode_only"] += 1
        else:
            coverage["mixed"] += 1
        query_inputs.append(len(reader.query_prompt(row)))
        responses.append(len(reader.encode(trace.query or "SKIP") + [reader.eos]))
        query_sft.append(query_inputs[-1] + responses[-1])
        no_memory.append(len(reader.reasoning_prompt(row, [])))
        fixed.append(len(trace.reasoning.prompt))
    cap = reader.max_length
    reserve = reader.reason_tokens + len(reader.end)
    fitting = sum(n <= reader.query_tokens for n in responses)
    return {
        "targets": len(rows), "nonempty_fixed_queries": sum(bool(t.query) for t in traces),
        "fixed_top3": {
            "targets_with_hits": len(rows) - coverage["empty"],
            "cards_returned": sum(len(t.cards) for t in traces),
            "same_or_future_scene_hits": same_or_future, **coverage,
        },
        "tokens": {
            "query_prompt": lengths(query_inputs, cap, reader.query_tokens + 1),
            "fixed_query_with_eos": lengths(responses, reader.query_tokens),
            "fixed_queries_fitting_generation_budget": fitting,
            "fixed_query_budget_coverage": fitting / len(rows),
            "query_sft_sequence": lengths(query_sft, cap),
            "no_memory_prompt": lengths(no_memory, cap, reserve),
            "fixed_top3_prompt": lengths(fixed, cap, reserve),
        },
    }


def writer_stats(tok, scenes, train):
    writer._letters(tok, "cpu")
    prompt_lengths = []
    options = Counter()
    for scene in scenes:
        extracts = blocks(scene)
        script = "\n".join(scene["lines"])
        if not extracts or any(not text or len(text) > 420 or text not in script for text in extracts):
            raise ValueError(f"Invalid extract for {scene['id']}")
        prompt, choices = writer._encode(tok, scene)
        if choices != len(extracts) + 1:
            raise ValueError(f"Writer choices do not match extracts for {scene['id']}")
        prompt_lengths.append(len(prompt))
        options[len(extracts)] += 1

    episodes = {r["episode"] for r in train}
    sources = {s["id"]: s for s in scenes if s["episode"] in episodes}
    groups = future_groups(scenes, train, seed=42)
    targets = Counter()
    for sid, rows in groups.items():
        for row in rows:
            if sid not in sources or sources[sid]["order"] >= row["order"]:
                raise ValueError(f"Invalid writer training pair: {sid}, {row['id']}")
            targets[row["id"]] += 1
    return {
        "scenes": len(scenes), "extracts": sum(n * count for n, count in options.items()),
        "scenes_by_extract_count": dict(sorted(options.items())),
        "prompt_tokens": lengths(prompt_lengths, writer._MAX_TOKENS),
        "warmup_eligible_scenes": len(sources), "rl_eligible_scenes": len(groups),
        "distinct_future_train_targets": len(targets), "scene_target_pairs": sum(targets.values()),
    }


def shared_background(index, scenes, train, test):
    """The label split is episode-disjoint, but historical text can be shared."""
    episodes = {r["episode"] for r in test}
    observed = set()
    affected = count = 0
    for r in train:
        hits = [c for c in index.search(r, fixed_query(r)) if scenes[c["order"]]["episode"] in episodes]
        affected += bool(hits)
        count += len(hits)
        observed.update((c["order"], line) for c in hits for line in c["text"].splitlines())
    return {
        "train_targets_with_test_episode_history": affected,
        "test_episode_cards_with_repetitions": count,
        "test_targets_matching_a_returned_line_in_their_scene":
            sum((r["order"], r["target"]) in observed for r in test),
    }


def preflight(data: Path, tokenizer: Path) -> dict:
    scenes = read_rows(data / "scenes.jsonl", {"id", "episode", "order", "lines"})
    if len(scenes) != 3820 or any(s["order"] != i for i, s in enumerate(scenes)):
        raise ValueError("Expected the full ordered scene inventory")
    fields = {"id", "episode", "order", "target", "context"}
    splits = {s: read_rows(data / f"{s}.jsonl", fields) for s in SPLITS}
    episodes = {s: {r["episode"] for r in rows} for s, rows in splits.items()}
    if episodes["train"] & episodes["test"]:
        raise ValueError("Train and test episodes overlap")
    for s, expected in SPLITS.items():
        if (len(splits[s]), len(episodes[s])) != expected:
            raise ValueError(f"Incomplete {s} split")

    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    # Supply shape and device for Reader.__init__ only.
    stub = torch.nn.Linear(1, 1, device="cpu")
    stub.config = SimpleNamespace(hidden_size=1)
    reader = Reader(stub, tok, labels)
    index = Index(cards_from_choices(scenes))
    return {
        "tokenizer_size": len(tok), "reason_tokens": reader.reason_tokens,
        "query_tokens": reader.query_tokens, "writer": writer_stats(tok, scenes, splits["train"]),
        "fixed_query_shared_background": shared_background(index, scenes, splits["train"], splits["test"]),
        "splits": {s: reader_stats(reader, rows, index, scenes) for s, rows in splits.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = preflight(args.data, args.tokenizer)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
