"""Build frozen Fold 1 remaining pool (2,159 rows) and dynamic Stage-2 stratified chunks."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from route2_grpo.qwen3.data import EMOTIONS, fingerprint, read_rows, write_rows
from route2_grpo.qwen3_2507.common import load, save
from route2_grpo.qwen3_2507.prepare_data import EXPERIMENT, check, distribution, episodes, half_test, ids

STAGE2_TOTAL = 2048
STAGE2_CHUNKS = 4
STAGE2_CHUNK_SIZE = STAGE2_TOTAL // STAGE2_CHUNKS  # 512 (32 steps x 16 prompts)

# Target quotas for 2,048 Stage-2 prompts (near-natural majority + protected minority):
# Major classes (neutral/joy/surprise/anger) are 100% unseen from Fold 1 remaining;
# sadness/disgust/fear take ALL unseen Fold 1 remaining first, then top up to target
# using at most 1x reuse of Stage-1 mixed (1..7/8 correct) prompts.
STAGE2_TARGETS = dict(
    disgust=64,   # 28 unseen + up to 36 Stage-1 mixed (3.1%)
    fear=64,      # 23 unseen + up to 41 Stage-1 mixed (3.1%)
    sadness=160,  # 141 unseen + up to 19 Stage-1 mixed (7.8%)
    anger=248,    # 248 unseen of 251 (12.1%)
    surprise=248, # 248 unseen of 251 (12.1%)
    joy=344,      # 344 unseen of 366 (16.8%)
    # neutral fills the exact remainder to 2,048 (~920 unseen of 1,099, ~44.9%)
)


def _rank_key(salt: str, sample_id: str) -> bytes:
    return hashlib.sha256(f"{salt}|{sample_id}".encode()).digest()


def _take_memory_balanced(pool: list[dict], quota: int, salt: str, target_mem: float | None = None) -> list[dict]:
    ranked = sorted(pool, key=lambda r: _rank_key(salt, r["sample_id"]))
    if quota >= len(ranked):
        return ranked
    mem = [r for r in ranked if r["has_memory"]]
    bare = [r for r in ranked if not r["has_memory"]]
    frac = (len(mem) / len(ranked)) if target_mem is None else target_mem
    n_mem = max(quota - len(bare), min(len(mem), round(frac * quota)))
    return mem[:n_mem] + bare[: quota - n_mem]


def prepare_fold1_remaining(experiments_root: Path, out_dir: Path | None = None) -> dict:
    """Export the exact 2,159 Fold 1 rows unused by Stage-1 grpo_1024.jsonl."""
    exp_dir = experiments_root / EXPERIMENT
    data_dir = exp_dir / "data"
    out_dir = out_dir or (exp_dir / "data_continue")
    orig_manifest = load(data_dir / "manifest.json")

    (source,) = experiments_root.glob("027_*")
    teachers = source / "sft_recognizer_9638.jsonl"
    evidence = source / "train_all_mem_from_027_astra_9638.jsonl"
    (protocol,) = experiments_root.glob("024_*/protocol_manifest.json")
    (archive,) = experiments_root.glob("034_*/qwen3_half_test.pyz")
    folds = load(protocol)

    # Verify upstream sources match 050 frozen manifest
    for p in (teachers, evidence, protocol, archive):
        check(fingerprint(p) == orig_manifest["sources"][p.name], f"Source digest mismatch: {p.name}")

    grpo_1024 = read_rows(data_dir / "grpo_1024.jsonl")
    check(fingerprint(data_dir / "grpo_1024.jsonl") == orig_manifest["sha256"]["grpo_1024.jsonl"], "grpo_1024 sha")
    used_ids = ids(grpo_1024)
    check(len(used_ids) == 1024, "Expected 1024 unique Stage-1 GRPO IDs")

    other_ids = set()
    for name in ("sft_direct.jsonl", "sft_reasoning.jsonl", "selector_974.jsonl"):
        other_ids |= ids(read_rows(data_dir / name))
    half_rows = half_test(archive)
    other_ids |= ids(half_rows)

    teacher = {r["sample_id"]: r for r in read_rows(teachers)}
    remaining = []
    fold1_total = 0
    for raw in read_rows(evidence):
        if raw["fold"] != 1:
            continue
        fold1_total += 1
        sid = raw["sample_id"]
        if sid in used_ids:
            continue
        t = teacher[sid]
        group = raw["episode_group"]
        check(group in orig_manifest["episodes"]["fold1_grpo"], f"Unexpected Fold 1 episode: {group}")
        check(raw["fold"] == folds["fold_of_episode"][group] == folds["fold_of_sample"][sid] == 1, sid)
        check(sid not in other_ids, f"Leakage detected for {sid}")
        mem = bool(raw["recalled_fast_records"] or raw["recalled_card_ids"])
        row = {k: raw[k] for k in ("sample_id", "fold", "episode_group", "gold_emotion", "local_dialogue", "target")}
        remaining.append(
            dict(
                row,
                has_memory=mem,
                memory=raw["tool_output"] if mem else None,
                sample_copy_index=0,
                **{k: t[k] for k in ("final_reason", "blind_emotion", "cot_source")},
            )
        )

    remaining.sort(key=lambda r: r["sample_id"])
    check(fold1_total == 3183 and len(remaining) == 2159, f"Expected 2159 remaining Fold 1 rows, got {len(remaining)}")
    check(ids(remaining).isdisjoint(used_ids), "Overlap with grpo_1024")
    check(ids(remaining).isdisjoint(other_ids), "Overlap with SFT/selector/half-test")
    check(episodes(remaining) <= set(orig_manifest["episodes"]["fold1_grpo"]), "Episode outside Fold 1")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "fold1_remaining_2159.jsonl"
    write_rows(out_file, remaining)
    manifest = dict(
        seed=42,
        parent_manifest_sha256=fingerprint(data_dir / "manifest.json"),
        grpo_1024_sha256=orig_manifest["sha256"]["grpo_1024.jsonl"],
        fold1_total=fold1_total,
        remaining_count=len(remaining),
        episodes=sorted(episodes(remaining)),
        distribution=distribution(remaining),
        sha256={out_file.name: fingerprint(out_file)},
    )
    save(out_dir / "continue_manifest.json", manifest)
    return manifest


def load_stage1_mixed_stats(rollouts_dir: Path) -> dict[str, dict]:
    """Read Stage-1 rollout step files and return per-sample win counts."""
    files = sorted(rollouts_dir.glob("step-*.jsonl"))
    check(len(files) > 0, f"No Stage-1 rollout files found in {rollouts_dir}")
    stats: dict[str, dict] = {}
    for fp in files:
        for group in read_rows(fp):
            sid = group["sample_id"]
            attempts = group["attempts"]
            k = len(attempts)
            wins = sum(1 for a in attempts if float(a.get("reward", 0.0)) > 0.0)
            stats[sid] = dict(wins=wins, k=k, is_mixed=(0 < wins < k))
    return stats


def build_stage2_chunks(
    data_dir: Path,
    continue_data_dir: Path,
    stage1_rollouts_dir: Path,
    out_dir: Path,
    num_chunks: int = STAGE2_CHUNKS,
    chunk_size: int = STAGE2_CHUNK_SIZE,
) -> dict:
    """Build 2,048 Stage-2 prompts (unseen Fold 1 majority + Stage-1 mixed minority) split into 4 stratified chunks."""
    total_target = num_chunks * chunk_size
    check(total_target == STAGE2_TOTAL, f"Expected total_target={STAGE2_TOTAL}, got {total_target}")

    cont_manifest = load(continue_data_dir / "continue_manifest.json")
    rem_path = continue_data_dir / "fold1_remaining_2159.jsonl"
    check(fingerprint(rem_path) == cont_manifest["sha256"][rem_path.name], "Corrupted fold1_remaining_2159.jsonl")
    orig_manifest = load(data_dir / "manifest.json")
    s1_path = data_dir / "grpo_1024.jsonl"
    check(fingerprint(s1_path) == orig_manifest["sha256"][s1_path.name], "Corrupted grpo_1024.jsonl")

    remaining = read_rows(rem_path)
    stage1_rows = read_rows(s1_path)
    rollout_stats = load_stage1_mixed_stats(stage1_rollouts_dir)

    by_class_selected: dict[str, list[dict]] = {}
    source_breakdown: dict[str, dict[str, int]] = {}

    # 1. Minority classes (unseen first, then highest-entropy Stage-1 mixed up to target, max 1x reuse)
    for emo in ("disgust", "fear", "sadness"):
        target = STAGE2_TARGETS[emo]
        unseen = sorted(
            [dict(r, stage2_source="fold1_unseen", stage1_wins=None) for r in remaining if r["gold_emotion"] == emo],
            key=lambda r: _rank_key("050-cont-unseen", r["sample_id"]),
        )
        need_mixed = max(0, target - len(unseen))
        mixed_pool = []
        for r in stage1_rows:
            if r["gold_emotion"] != emo:
                continue
            st = rollout_stats.get(r["sample_id"])
            if st and st["is_mixed"]:
                mixed_pool.append(dict(r, stage2_source="stage1_mixed", stage1_wins=st["wins"]))
        # Prioritize highest-information mixed items (closest to 4/8 wins, blind_correct first, deterministic tie-break)
        mixed_pool.sort(
            key=lambda r: (
                abs(r["stage1_wins"] - 4),
                0 if r.get("blind_emotion") == emo else 1,
                _rank_key("050-cont-mixed", r["sample_id"]),
            )
        )
        picked_mixed = mixed_pool[:need_mixed]
        chosen = unseen[:target] + picked_mixed
        by_class_selected[emo] = chosen
        source_breakdown[emo] = dict(
            target=target,
            selected=len(chosen),
            unseen=min(len(unseen), target),
            stage1_mixed_available=len(mixed_pool),
            stage1_mixed_used=len(picked_mixed),
        )

    # 2. Mid-frequency classes (100% unseen)
    for emo in ("anger", "surprise", "joy"):
        target = STAGE2_TARGETS[emo]
        unseen = [dict(r, stage2_source="fold1_unseen", stage1_wins=None) for r in remaining if r["gold_emotion"] == emo]
        chosen = _take_memory_balanced(unseen, target, f"050-cont-{emo}")
        by_class_selected[emo] = chosen
        source_breakdown[emo] = dict(
            target=target, selected=len(chosen), unseen=len(chosen), stage1_mixed_available=0, stage1_mixed_used=0
        )

    # 3. Neutral fills exact remainder to 2,048 (100% unseen, ~45% near-natural prior)
    used_so_far = sum(len(v) for v in by_class_selected.values())
    neutral_target = total_target - used_so_far
    neutral_pool = [
        dict(r, stage2_source="fold1_unseen", stage1_wins=None) for r in remaining if r["gold_emotion"] == "neutral"
    ]
    check(neutral_target <= len(neutral_pool), f"Need {neutral_target} neutral, only {len(neutral_pool)} available")
    neutral_chosen = _take_memory_balanced(neutral_pool, neutral_target, "050-cont-neutral")
    by_class_selected["neutral"] = neutral_chosen
    source_breakdown["neutral"] = dict(
        target=neutral_target,
        selected=len(neutral_chosen),
        unseen=len(neutral_chosen),
        stage1_mixed_available=0,
        stage1_mixed_used=0,
    )

    # Sanity checks: exact total, zero duplicate IDs across entire Stage-2 pool
    all_selected = [r for emo in EMOTIONS for r in by_class_selected[emo]]
    check(len(all_selected) == total_target, f"Total selected {len(all_selected)} != {total_target}")
    check(len({r["sample_id"] for r in all_selected}) == total_target, "Duplicate sample_id inside Stage-2 pool")

    # 4. Stratified round-robin split into 4 equal chunks (512 prompts each),
    # guaranteeing identical class & unseen/mixed & memory balance in every 32-step chunk!
    chunks: list[list[dict]] = [[] for _ in range(num_chunks)]
    cursor = 0
    for emo in EMOTIONS:
        # Sort within class so unseen/mixed and has_memory interleave evenly across chunks
        items = sorted(
            by_class_selected[emo],
            key=lambda r: (
                0 if r["stage2_source"] == "fold1_unseen" else 1,
                0 if r["has_memory"] else 1,
                _rank_key("050-cont-chunk", r["sample_id"]),
            ),
        )
        for item in items:
            chunks[cursor % num_chunks].append(item)
            cursor += 1

    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_meta = {}
    for idx, items in enumerate(chunks, start=1):
        check(len(items) == chunk_size, f"Chunk {idx} size {len(items)} != {chunk_size}")
        # Deterministic shuffle inside each chunk so prompts aren't grouped by class
        items = sorted(items, key=lambda r: _rank_key(f"050-cont-order-c{idx}", r["sample_id"]))
        path = chunks_dir / f"chunk_{idx}.jsonl"
        write_rows(path, items)
        chunk_meta[f"chunk_{idx}"] = dict(
            file=str(path.relative_to(out_dir)),
            n=len(items),
            with_memory=sum(r["has_memory"] for r in items),
            unseen=sum(r["stage2_source"] == "fold1_unseen" for r in items),
            stage1_mixed=sum(r["stage2_source"] == "stage1_mixed" for r in items),
            by_label=dict(Counter(r["gold_emotion"] for r in items)),
            sha256=fingerprint(path),
        )

    manifest = dict(
        seed=42,
        total=total_target,
        num_chunks=num_chunks,
        chunk_size=chunk_size,
        fold1_remaining_sha256=cont_manifest["sha256"][rem_path.name],
        stage1_rollout_files=len(list(stage1_rollouts_dir.glob("step-*.jsonl"))),
        source_breakdown=source_breakdown,
        overall_distribution=distribution(all_selected),
        chunks=chunk_meta,
    )
    save(out_dir / "stage2_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiments", type=Path, default=Path.cwd() / "experiment")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = prepare_fold1_remaining(a.experiments, a.out)
    print(json.dumps(result["sha256"], indent=2))
