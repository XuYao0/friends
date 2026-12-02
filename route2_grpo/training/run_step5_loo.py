"""Fold-isolated fast-memory occlusion, episode-balanced attribution and writer curricula."""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import gc
from itertools import combinations
import math
from pathlib import Path
import random
from statistics import fmean, pvariance
import sys
from typing import Any

FRIENDS = Path(__file__).resolve().parents[2]
if str(FRIENDS) not in sys.path:
    sys.path.insert(0, str(FRIENDS))

from memory_engine.prompts import EMOTIONS, format_retrieval_tool_output
from memory_engine.retriever import RetrievedFastRecord, RetrievalResult, _tokens, parse_search_query
from memory_engine.schema import FastMemoryRecord
from memory_engine.store import MemoryStore, _directory_lock
from route2_grpo.models.recognizer import load_composite_store_snapshot
from route2_grpo.protocol.episode_manifest import (
    digest, episode_group, file_hash, read_json, require, write_json,
)
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic

# _tokens stems words but retains function words. Filter in the same stem space.
_STOP = frozenset(_tokens(
    "a an the and or but as at by for from in into of on out to up with about after before "
    "over through than then that this these those who whom whose which what where when how "
    "i me my we us our you your he him his she her hers they them their it its "
    "am is are was were be been being do does did doing have has had having can could may "
    "might must shall should will would not no so too very also while there here s t re ve d ll"
))


def group_same_event_records(records: Sequence[FastMemoryRecord], *, max_episode_gap: int = 3,
                             min_jaccard: float = 0.25) -> list[list[str]]:
    """Connected components using only cast, episode coordinates and lexical content."""
    require(max_episode_gap >= 0 and 0 <= min_jaccard <= 1, "Invalid grouping thresholds")
    people = [{p.casefold() for p in r.present + r.mentioned} for r in records]
    keywords = [set(_tokens(" ".join(r.keywords))) - _STOP for r in records]
    content = [kw | (set(_tokens(r.what_happened)) - _STOP) for kw, r in zip(keywords, records)]
    component = list(range(len(records)))
    for i, j in combinations(range(len(records)), 2):
        a, b = records[i], records[j]
        shared = people[i] & people[j]
        if a.season != b.season or abs(a.episode - b.episode) > max_episode_gap or not shared:
            continue
        same_episode = a.episode == b.episode and (len(shared) >= 2 or keywords[i] & keywords[j])
        union = content[i] | content[j]
        if same_episode or (union and len(content[i] & content[j]) / len(union) >= min_jaccard):
            old, new = component[j], component[i]
            component = [new if c == old else c for c in component]
    groups = defaultdict(list)
    for c, record in zip(component, records):
        groups[c].append(record.record_id)
    return [group for group in groups.values() if len(group) >= 2]


def build_ablation_requests_for_row(row: Mapping[str, Any], store: MemoryStore) -> list[dict[str, Any]]:
    if not row.get("searched") or not row.get("recalled_fast_records"):
        return []
    # The public list properties deep-copy the entire store. Read the indexed snapshot in place.
    cards = [store._cards[key] for key in row["recalled_card_ids"]]
    hits = [RetrievedFastRecord(store._fast[h["record_id"]], h["slot_source"], h["score"],
                                h["matched_keywords"], h["matched_people"])
            for h in row["recalled_fast_records"]]
    require(len({h.record.record_id for h in hits}) == len(hits), "Duplicate recalled fast record")
    result = RetrievalResult(parse_search_query(row["query"]), cards, hits)

    def request(kind, removed, kept):
        output = format_retrieval_tool_output(RetrievalResult(result.query, cards, kept),
                                              current_season=row["season"], current_episode=row["episode"])
        return dict(kind=kind, ablated_record_ids=removed, tool_output=output)

    baseline = request("baseline", [], hits)
    if baseline["tool_output"] != row["tool_output"]:
        raise AssertionError(f"Baseline tool_output mismatch for {row['sample_id']}")
    requests = [baseline]
    for rid, kept in result.ablate_fast_records():
        requests.append(request("single_loo", [rid], kept))
    for group in group_same_event_records([h.record for h in hits]):
        requests.append(request("group_loo", group, [h for h in hits if h.record.record_id not in group]))
    return requests


def make_scorer_evaluator(ckpt_dir, model_name_or_path, *, expected_fold, expected_protocol_sha256,
                          max_seq_len=4608, batch_size=16, attn_implementation="sdpa"):
    """Return score_fn(inputs), a batch of blind dialogue/target/tool_output mappings in input order."""
    from route2_grpo.models import scorer
    require(batch_size > 0 and max_seq_len > 0, "Invalid inference limits")
    if not scorer.HAS_TORCH:
        raise RuntimeError("CUDA scoring requires PyTorch")
    import torch
    model, tokenizer, meta = scorer.load_lora_scorer(
        ckpt_dir, model_name_or_path, expected_fold=expected_fold,
        expected_protocol_sha256=expected_protocol_sha256, device="cuda", is_trainable=False,
        attn_implementation=attn_implementation, torch_dtype="bfloat16")
    require(meta["mode"] == "memory", "Step 5 requires a memory-trained scorer")

    def score_fn(inputs):
        rendered = [scorer.render_scorer_input(**x, view="with_memory", tokenizer=tokenizer,
                                               max_seq_len=max_seq_len) for x in inputs]
        order = sorted(range(len(rendered)), key=lambda i: rendered[i].token_len)
        outputs = [None] * len(order)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                tokens = tokenizer([rendered[i].text for i in indices], padding=True,
                                   add_special_tokens=False, return_tensors="pt")
                values = model(input_ids=tokens["input_ids"].to("cuda"),
                               attention_mask=tokens["attention_mask"].to("cuda"))["log_probs"].float().tolist()
                for i, vector in zip(indices, values, strict=True):
                    outputs[i] = dict(log_probs=vector, input_sha256=rendered[i].input_sha256)
        return outputs

    return score_fn


def _score_batch(rows, fold, store, vault, score_fn):
    views = [build_ablation_requests_for_row(row, store) for row in rows]
    inputs = []
    for row, requests in zip(rows, views):
        if requests:
            dialogue = [{k: turn[k] for k in ("speaker", "text")} for turn in row["local_dialogue"]]
            target = {k: row["target"][k] for k in ("speaker", "text")}
            inputs.extend(dict(local_dialogue=dialogue, target=target, tool_output=v["tool_output"])
                          for v in requests)
    predictions = list(score_fn(inputs)) if inputs else []
    require(len(predictions) == len(inputs), "Missing or extra scorer predictions")
    for p in predictions:
        require(len(p["log_probs"]) == len(EMOTIONS) and all(map(math.isfinite, p["log_probs"]))
                and p["input_sha256"], "Invalid scorer result")

    predictions = iter(predictions)
    output = []
    for row, requests in zip(rows, views):
        sid = row["sample_id"]
        item = dict(sample_id=sid, fold=fold, episode_group=row["episode_group"],
                    baseline=None, single_loo=[], group_loo=[])
        for field in ("protocol_sha256", "cohort_sha256"):
            if field in row:
                item[field] = row[field]
        if requests:
            gold = vault.get_gold(sid, exclude_fold=(fold + 1) % 3)
            idx = EMOTIONS.index(gold)
            item["gold_emotion"] = gold
            for view in requests:
                p = next(predictions)
                scored = dict(input_sha256=p["input_sha256"], gold_log_prob=p["log_probs"][idx])
                if view["kind"] == "baseline":
                    item["baseline"] = scored
                    continue
                u = item["baseline"]["gold_log_prob"] - scored["gold_log_prob"]
                ids = view["ablated_record_ids"]
                if view["kind"] == "single_loo":
                    item["single_loo"].append(dict(**scored, record_id=ids[0], u_is=u))
                else:
                    item["group_loo"].append(dict(**scored, record_ids=ids, u_ig=u, u_per_source=u/len(ids)))
            shares = {rid: g["u_per_source"] for g in item["group_loo"] for rid in g["record_ids"]}
            for hit in item["single_loo"]:
                hit["u_is_grp"] = shares.get(hit["record_id"], 0.0)
        output.append(item)
    return output


def run_fold_loo(rows, fold, store, vault, evaluator, out_dir, *, batch_size=64, signature, limit=None):
    """Score only preselected held-out rows. A signature identifies inputs, checkpoint and settings."""
    require(type(fold) is int and fold in range(3) and batch_size > 0, "Invalid fold or batch size")
    require(limit is None or limit >= 0, "Invalid limit")
    require(isinstance(signature, str) and signature not in ("", ".", "..") and Path(signature).name == signature,
            "Invalid batch signature")
    rows = list(rows)
    if any(type(r["fold"]) is not int or r["fold"] != fold for r in rows):
        raise AssertionError(f"Rows from outside held-out fold {fold}")
    require(len({r["sample_id"] for r in rows}) == len(rows), "Duplicate sample_id in fold")
    rows = rows[:limit]
    directory = Path(out_dir)
    shards = directory / ".batches" / f"fold{fold}" / signature
    shards.mkdir(parents=True, exist_ok=True)
    completed = []
    with _directory_lock(shards, exclusive=True):
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            path = shards / f"{start:05d}.jsonl"
            if path.exists():
                records = list(iter_jsonl(path))
            else:
                records = _score_batch(batch, fold, store, vault, evaluator)
                for r in records:
                    r["signature"] = signature
                write_jsonl_atomic(path, records)
            require([(r["sample_id"], r["fold"], r["episode_group"]) for r in records] ==
                    [(r["sample_id"], fold, r["episode_group"]) for r in batch], f"Batch identity mismatch: {path}")
            require(all(r["signature"] == signature for r in records), f"Batch signature mismatch: {path}")
            completed.extend(records)
        with _directory_lock(directory, exclusive=True):
            write_jsonl_atomic(directory / f"step5_loo_fold{fold}.jsonl", completed)
    return completed


def _signal_summary(values):
    ordered = sorted(values)
    n = len(ordered)

    def percentile(q):
        pos = q * (n - 1)
        lo = math.floor(pos)
        return ordered[lo] + (pos - lo) * (ordered[math.ceil(pos)] - ordered[lo])

    var = pvariance(values) if n else None
    std = math.sqrt(var) if n else None
    frac01 = sum(abs(x) >= .01 for x in values) / n if n else None
    frac05 = sum(abs(x) >= .05 for x in values) / n if n else None
    signal = bool(n and (std >= .02 or frac05 >= .05))
    return dict(count=n, mean=fmean(values) if n else None, std=std, variance=var,
                **({"loo_variance": var} if n else {}),
                frac_abs_ge_0_01=frac01, frac_abs_ge_0_05=frac05,
                **{f"p{q:02d}": percentile(q/100) if n else None for q in (1, 5, 10, 90, 95, 99)},
                has_meaningful_signal=signal, loo_near_zero=(not signal) if n else None,
                significant_headroom=None)  # The independent 32-scene experiment supplies this flag.


def _source_stats(episodes, k):
    """Mean fields weight episodes equally. Sums count each query-source exposure once."""
    ep_means = []
    positive = negative = neutral = non_neutral = 0.0
    count = 0
    for exposures in episodes.values():
        signed, single, combined, group = [], [], [], []
        for u, share, is_neutral in exposures:
            count += 1
            signed.append(u)
            single.append(abs(u))
            group.append(abs(share))
            combined.append(max(abs(u), abs(share)))
            positive += max(0, u)
            negative += min(0, u)
            if is_neutral:
                neutral += u
            else:
                non_neutral += u
        ep_means.append(tuple(map(fmean, (signed, single, combined, group))))
    support = len(ep_means)
    signed, single, combined, group = map(fmean, zip(*ep_means)) if support else (0., 0., 0., 0.)
    shrink = support / (support + k) if support else 0.
    return dict(exposure_count=count, episode_support=support, mean_signed_u=signed, mean_abs_u=single,
                positive_u_sum=positive, negative_u_sum=negative, neutral_u_sum=neutral,
                non_neutral_u_sum=non_neutral, group_prorated_abs_u=group, single_only_score=shrink*single,
                score=shrink*combined)


def aggregate_loo_and_build_curriculum(loo_rows: Sequence[Mapping[str, Any]], *, manifest: Mapping[str, Any],
                                       seed: int = 42, exposed_ratio: float = 0.80, shrinkage_k: float = 2.0,
                                       queue_size: int = 2048) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (summary including by_source, queues of record IDs sampled with replacement)."""
    require(0 <= exposed_ratio <= 1 and queue_size >= 0 and math.isfinite(shrinkage_k) and shrinkage_k >= 0,
            "Invalid curriculum parameters")
    allowed = sorted(set(manifest["writer_train_ids"]))
    require(allowed and len(allowed) == len(manifest["writer_train_ids"]), "Invalid writer whitelist")
    sources = manifest.get("writer_sources", {})
    if "writer_sources" in manifest:
        require(all(sources[r]["split"] == "train" and sources[r]["skipped"] is False for r in allowed),
                "Writer whitelist conflicts with split/SKIP metadata")

    observations = defaultdict(lambda: defaultdict(list))
    values = []
    for row in loo_rows:
        shares = {}
        single_ids = {x["record_id"] for x in row["single_loo"]}
        require(len(single_ids) == len(row["single_loo"]), "Duplicate single LOO")
        for g in row["group_loo"]:
            ids = g["record_ids"]
            require(len(ids) >= 2 and len(ids) == len(set(ids)) and single_ids.issuperset(ids)
                    and shares.keys().isdisjoint(ids) and math.isfinite(g["u_ig"]), "Invalid event group")
            shares.update(dict.fromkeys(ids, g["u_ig"] / len(ids)))
        for hit in row["single_loo"]:
            rid, u = hit["record_id"], hit["u_is"]
            require(math.isfinite(u) and row["gold_emotion"] in EMOTIONS, "Invalid exposure")
            observations[rid][row["episode_group"]].append((u, shares.get(rid, 0.), row["gold_emotion"] == "neutral"))
            values.append(u)

    eligible = set(allowed)
    by_source = {rid: dict(record_id=rid, writer_eligible=rid in eligible, **sources.get(rid, {}),
                           **_source_stats(observations[rid], shrinkage_k))
                 for rid in sorted(eligible | observations.keys())}
    exposed = [r for r in allowed if by_source[r]["exposure_count"]]
    minimum = min(by_source[r]["exposure_count"] for r in allowed)
    blind = [r for r in allowed if by_source[r]["exposure_count"] == minimum]
    n_exposed = math.floor(exposed_ratio * queue_size + .5) if exposed else 0
    n_explore = queue_size - n_exposed

    def draw(pool, weights, n, rng):
        return rng.choices(pool, weights=weights if any(weights) else None, k=n) if n else []

    def mixed(field):
        # Paired random stream: the A11 comparison changes only the leverage weights.
        rng = random.Random(seed)
        queue = draw(exposed, [by_source[r][field] for r in exposed], n_exposed, rng)
        queue += rng.choices(blind, k=n_explore)
        rng.shuffle(queue)
        return queue

    queues = dict(curriculum_80_20=mixed("score"), curriculum_single_loo_80_20=mixed("single_only_score"),
                  curriculum_freq_only=draw(allowed, [by_source[r]["exposure_count"] for r in allowed],
                                            queue_size, random.Random(seed)),
                  curriculum_uniform=random.Random(seed).choices(allowed, k=queue_size))
    summary = dict(**_signal_summary(values), by_source=by_source, sample_count=len(loo_rows),
                   writer_train_count=len(allowed), exposed_train_count=len(exposed), shrinkage_k=shrinkage_k,
                   seed=seed, exposed_ratio=exposed_ratio, queue_size=queue_size, exploit_draws=n_exposed,
                   exploration_draws=n_explore, exploration_pool_size=len(blind), exploration_exposure_count=minimum)
    return summary, queues


def _merge(directory, manifest, *, seed, queue_size, limit):
    rows = []
    fold_map = manifest["fold_of_sample"]
    cohorts = set()
    with _directory_lock(directory, exclusive=True):
        for fold in range(3):
            part = list(iter_jsonl(directory / f"step5_loo_fold{fold}.jsonl"))
            ids = {r["sample_id"] for r in part}
            population = sum(f == fold for f in fold_map.values())
            expected = population if limit is None else min(limit, population)
            require(len(ids) == len(part) == expected, f"Incomplete or duplicate Step 5 fold {fold}")
            for r in part:
                sid = r["sample_id"]
                require(r["fold"] == fold_map.get(sid) == fold, f"Cross-fold or non-train sample: {sid}")
                require(r["protocol_sha256"] == manifest["protocol_sha256"], "Fold output protocol mismatch")
                cohorts.add(r["cohort_sha256"])
            rows.extend(part)
        require(len(cohorts) <= 1, "Fold outputs use different inputs or scorer settings")
        summary, queues = aggregate_loo_and_build_curriculum(rows, manifest=manifest, seed=seed, queue_size=queue_size)
        attribution = summary.pop("by_source")
        summary.update(protocol_sha256=manifest["protocol_sha256"], cohort_sha256=next(iter(cohorts), None),
                       limit_per_fold=limit)
        write_jsonl_atomic(directory / "step5_loo_attribution.jsonl", attribution.values())
        write_json(directory / "step5_curriculum_80_20.json", queues)
        write_json(directory / "step5_loo_summary.json", summary)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mem-data", type=Path, default=Path("train_all_mem_from_sft_9638.jsonl"))
    p.add_argument("--memory-snapshot", type=Path, default=Path("composite_memory_016_023.json"))
    p.add_argument("--vault", type=Path, default=Path("train_gold_vault.json"))
    p.add_argument("--protocol-manifest", type=Path, default=Path("protocol_manifest.json"))
    p.add_argument("--scorer-dir", type=Path)
    p.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--fold", choices=("0", "1", "2", "all"), default="all")
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=4608)
    p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument("--limit", type=int, help="Maximum query rows per fold (also checked during merge)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--queue-size", type=int, default=2048)
    args = p.parse_args(argv)
    require(args.limit is None or args.limit >= 0, "Negative limit")
    manifest = read_json(args.protocol_manifest)
    protocol = manifest["protocol_sha256"]
    require(digest({k: v for k, v in manifest.items() if k != "protocol_sha256"}) == protocol,
            "Protocol checksum mismatch")
    if not args.merge_only:
        from functools import lru_cache
        from route2_grpo.training.train_scorer import StandaloneGoldVault
        require(args.scorer_dir is not None, "--scorer-dir is required for scoring")
        require(file_hash(args.vault) == manifest["train_gold_vault_sha256"], "Training vault checksum mismatch")
        vault = StandaloneGoldVault.load(args.vault)
        store = load_composite_store_snapshot(args.memory_snapshot)
        cohort = digest(dict(mem_data=file_hash(args.mem_data), snapshot=file_hash(args.memory_snapshot),
                             protocol=protocol, model=args.model_name_or_path, batch_size=args.batch_size,
                             max_len=args.max_seq_len, attention=args.attn_implementation,
                             implementation=file_hash(Path(__file__))))
        by_fold = defaultdict(list)
        seen = set()
        for row in iter_jsonl(args.mem_data):
            sid, fold = row["sample_id"], row["fold"]
            require(sid not in seen and type(fold) is int and manifest["fold_of_sample"].get(sid) == fold
                    and vault.fold_of(sid) == fold, f"Duplicate, non-train or wrong-fold row: {sid}")
            require(row["protocol_sha256"] == protocol
                    and row["episode_group"] == episode_group(row["season"], row["episode"])
                    and manifest["fold_of_episode"][row["episode_group"]] == fold, f"Protocol mismatch: {sid}")
            seen.add(sid)
            row["cohort_sha256"] = cohort
            by_fold[fold].append(row)
        if args.limit is None:
            require(seen == manifest["fold_of_sample"].keys(), "Incomplete train memory dataset")
        for fold in range(3) if args.fold == "all" else [int(args.fold)]:
            checkpoint = args.scorer_dir / f"checkpoint_fold{fold}"
            files = [checkpoint / "classifier_head.pt",
                     *(path for path in sorted((checkpoint / "lora_adapter").rglob("*")) if path.is_file())]
            signature = digest([cohort, fold, args.limit, [file_hash(path) for path in files]])

            # A resumed fold whose shards are complete needs no GPU allocation.
            @lru_cache(maxsize=1)
            def backend():
                return make_scorer_evaluator(checkpoint, args.model_name_or_path, expected_fold=fold,
                                             expected_protocol_sha256=protocol, max_seq_len=args.max_seq_len,
                                             batch_size=args.batch_size, attn_implementation=args.attn_implementation)
            try:
                run_fold_loo(by_fold[fold], fold, store, vault, lambda inputs: backend()(inputs), args.out_dir,
                             signature=signature, limit=args.limit)
            finally:
                backend.cache_clear()
                gc.collect()
                try:
                    import torch
                except ImportError:
                    torch = None
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    if args.merge_only or args.fold == "all":
        _merge(args.out_dir, manifest, seed=args.seed, queue_size=args.queue_size, limit=args.limit)


if __name__ == "__main__":
    main()
