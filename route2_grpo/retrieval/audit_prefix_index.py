"""Compare sparse Writer replay to exhaustive frozen and dynamic CPU retrieval."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import fields, replace
import json
from math import ceil
from pathlib import Path
import random
from statistics import fmean
import sys
from time import perf_counter

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from route2_grpo.data.blind_queries import REPLAY_1TO1, blind_input
from route2_grpo.protocol.episode_manifest import episode_group, load_composite_store, load_train_targets
from route2_grpo.retrieval.prefix_index import FrozenPrefixIndex, QuerySpec
from route2_grpo.training.export_dialog_scorer_data import DEFAULT_PROTOCOL_DIR, iter_jsonl


def load_queries(path, *, limit=None, seed=42):
    rows = list(iter_jsonl(path))
    if limit is not None:
        if limit < 1:
            raise ValueError("query limit must be positive")
        indices = sorted(random.Random(seed).sample(range(len(rows)), min(limit, len(rows))))
        rows = [rows[i] for i in indices]
    targets = None
    specs = []
    keys = {f.name for f in fields(QuerySpec)}
    for row in rows:
        q = {k: row[k] for k in keys if k in row}
        if "local_dialogue" not in q and row.get("round2_user_payload"):
            payload = json.loads(row["round2_user_payload"])
            q.update(local_dialogue=payload["local_dialogue"], target=payload["target"])
        if any(k not in q for k in ("local_dialogue", "target", "scene_pk", "target_order")):
            if targets is None:
                targets = {t.sample_id: t for t in load_train_targets()}
            target = targets[q["sample_id"]]
            if "local_dialogue" not in q:
                q.update(blind_input(target))
            q.update(scene_pk=target.scene_pk, target_order=target.target_order)
        q.setdefault("episode_group", episode_group(q["season"], q["episode"]))
        q.setdefault("baseline_tool_output", row.get("tool_output"))
        specs.append(QuerySpec(**q))
    return specs


def _scenes(index, n, seed):
    # Stratify by measured baseline exposure (top decile, other exposed, zero).
    max_order = max(q.target_order for q in index.queries)
    pool = [r for r in index.records.values() if not r.skipped and r.end_order < max_order]
    exposure = lambda r: len(index.scene_to_old_hit_queries.get(r.record_id, ()))
    positive = sorted((r for r in pool if exposure(r)), key=lambda r: (-exposure(r), r.record_id))
    cut = ceil(len(positive) / 10)
    buckets = [positive[:cut], positive[cut:], [r for r in pool if not exposure(r)]]
    rng = random.Random(seed)
    for bucket in buckets:
        rng.shuffle(bucket)
    if n > len(pool) or n < 1:
        raise ValueError(f"num_candidates must be in [1, {len(pool)}]")
    selected = []
    while len(selected) < n:
        for level, bucket in zip(("high", "medium", "zero"), buckets):
            if bucket and len(selected) < n:
                selected.append((level, bucket.pop()))
    return selected


def _perturb(record, kind, donor):
    if kind == "body":
        return replace(record, what_happened="The scene follows this exchange. " + record.what_happened)
    if kind == "keywords":
        return replace(record, keywords=list(dict.fromkeys([*donor.keywords[:3], *record.keywords[1:5]])))
    if kind == "people":
        return replace(record, present=donor.present, mentioned=donor.mentioned)
    if kind == "status":
        cycle = ["ongoing", "resolved", "secret", "unresolved"]
        return replace(record, status=cycle[(cycle.index(record.status) + 1) % len(cycle)])
    if kind == "skip":
        return replace(record, skipped=True)
    return replace(record, keywords=donor.keywords, present=donor.present, mentioned=donor.mentioned,
                   what_happened=donor.what_happened, emotion_relation=donor.emotion_relation)


def _signature(diff):
    return [(x.sample_id, x.new_input_sha256, x.change_kind) for x in diff.changed_items]


def _prf(common, approx, truth):
    union = approx + truth - common
    return dict(jaccard=common / union if union else 1., recall=common / truth if truth else 1.)


def _compare_pair(index, job):
    rid, variants = job
    pair = []
    for kind, candidate in variants:
        approx = index.query_counterfactual_diff(rid, candidate)
        exact = index.dynamic_full_scan_diff(rid, candidate)
        a = {x.sample_id for x in approx.changed_items}
        b = {x.sample_id for x in exact.changed_items}
        common = len(a & b)
        pair.append(dict(variant=kind, frozen=len(a), dynamic=len(b), common=common,
                         **_prf(common, len(a), len(b))))
    return pair


def _init_dynamic_worker(index):
    global _worker_index
    _worker_index = index


def _worker_pair(job):
    return _compare_pair(_worker_index, job)


def run_audit(queries, n=100, *, seed=42, dynamic_query_limit=None, workers=1):
    if not queries:
        raise ValueError("empty query bank")
    store = load_composite_store()
    start = perf_counter()
    index = FrozenPrefixIndex.build(store, queries)
    build_seconds = perf_counter() - start
    dynamic = index
    if dynamic_query_limit is not None and dynamic_query_limit < len(queries):
        if dynamic_query_limit < 1:
            raise ValueError("dynamic query limit must be positive")
        sample = sorted(random.Random(seed).sample(range(len(queries)), dynamic_query_limit))
        dynamic = FrozenPrefixIndex.build(store, [queries[i] for i in sample])
    scenes = _scenes(index, n, seed)
    donors = sorted((r for r in index.records.values() if not r.skipped),
                    key=lambda r: (-len(index.scene_to_old_hit_queries.get(r.record_id, ())), r.record_id))
    kinds = ("body", "keywords", "people", "status", "skip", "mixed")
    details, jobs, totals = [], [], Counter()
    for j, (stratum, record) in enumerate(scenes):
        rid = record.record_id
        donor = donors[j % len(donors)]
        if donor.record_id == rid:
            donor = donors[(j + 1) % len(donors)]
        kind = kinds[j % len(kinds)]
        candidate = _perturb(record, kind, donor)
        inc = index.query_counterfactual_diff(rid, candidate)
        ref = index.frozen_full_scan_diff(rid, candidate)
        if _signature(inc) != _signature(ref):
            raise AssertionError(f"frozen scan mismatch: scene={rid}, kind={kind}, "
                                 f"different entries={set(_signature(inc)) ^ set(_signature(ref))}")
        contrast = "mixed" if kind != "mixed" else "skip"
        jobs.append((rid, [(kind, candidate), (contrast, _perturb(record, contrast, donor))]))
        details.append(dict(scene_id=rid, exposure=stratum, variant=kind, elapsed_ms=inc.elapsed_ms,
                            checked=inc.upper_bound_checked, changed=len(inc.changed_items),
                            baseline_hits=len(index.scene_to_old_hit_queries.get(rid, ()))))
    # Measure sparse latencies before launching the (much slower) dynamic oracles.
    if workers == 1:
        pairs = [_compare_pair(dynamic, job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"),
                                 initializer=_init_dynamic_worker, initargs=(dynamic,)) as pool:
            pairs = list(pool.map(_worker_pair, jobs))
    for detail, pair in zip(details, pairs, strict=True):
        detail["pair"] = pair
        for variant in pair:
            totals.update(common=variant["common"], approx=variant["frozen"], truth=variant["dynamic"])
        # A unit difference in the exposure proxy is non-near-zero. A frozen
        # tie on a non-tied dynamic reference counts as a failed ordering.
        delta = pair[0]["dynamic"] - pair[1]["dynamic"]
        if delta:
            totals["rank_pairs"] += 1
            totals["concordant"] += delta * (pair[0]["frozen"] - pair[1]["frozen"]) > 0
    ms = sorted(d["elapsed_ms"] for d in details)
    rank = totals["concordant"] / totals["rank_pairs"] if totals["rank_pairs"] else None
    return dict(seed=seed, queries=len(queries), searched=sum(q.searched for q in queries),
                records=len(index.records), build_seconds=build_seconds,
                rendering="canonical scorer, no tokenizer", audit1=dict(
                    candidates=n, exact=n, missed=0, extra=0, p50_ms=ms[ceil(n*.50)-1],
                    p95_ms=ms[ceil(n*.95)-1], max_ms=ms[-1], mean_changed=fmean(d["changed"] for d in details),
                    mean_checked=fmean(d["checked"] for d in details)),
                audit2=dict(queries=len(dynamic.queries), variants=2*n,
                            **_prf(totals["common"], totals["approx"], totals["truth"]),
                            common=totals["common"], frozen=totals["approx"], dynamic=totals["truth"],
                            proxy="changed sample count", comparable_pairs=totals["rank_pairs"],
                            tied_reference_pairs=n-totals["rank_pairs"], concordant_pairs=totals["concordant"],
                            pair_agreement=rank, target=.8, target_met=None if rank is None else rank >= .8),
                scenes=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=DEFAULT_PROTOCOL_DIR / REPLAY_1TO1)
    parser.add_argument("--num-candidates", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1, help="Linux CPU workers for dynamic scans")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-limit", type=int, help="deterministic smoke-test sample for both audits")
    parser.add_argument("--dynamic-query-limit", type=int, help="sample only the expensive dynamic comparison")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    specs = load_queries(args.queries, limit=args.query_limit, seed=args.seed)
    report = run_audit(specs, args.num_candidates, seed=args.seed, dynamic_query_limit=args.dynamic_query_limit, workers=args.workers)
    report["query_file"] = str(args.queries.resolve())
    if args.out_json:
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "scenes"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
