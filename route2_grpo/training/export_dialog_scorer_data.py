"""CPU-only exporter for the self-contained 3-fold dialog-only scorer dataset.

Reads:
- Anonymized SQLite DB (ANON_DB_PATH) via memory_engine.db.get_local_context(..., mode="meld_dialog", window=12)
- Frozen protocol manifest (024_route2_协议与数据构造_016_023_v2/protocol_manifest.json)
- Physically isolated training gold vault (024_route2_协议与数据构造_016_023_v2/train_gold_vault.json)
- Exp014 long-history flags (014_MELD_long_history)

Writes into --out-dir:
- train_all_dialog_9638.jsonl (self-contained single-file JSONL ready to upload to GPU host)
- train_all_dialog_9638_summary.json (checksum, fold counts, emotion/slice counts, length stats)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
import json
from math import ceil
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from typing import Any

# Support direct execution (`python friends/route2_grpo/training/export_dialog_scorer_data.py`)
_FRIENDS_ROOT = Path(__file__).resolve().parents[2]
if str(_FRIENDS_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRIENDS_ROOT))

from memory_engine.db import ContextMode, MeldTarget, get_local_context, load_exp014_flags
from memory_engine.prompts import EMOTIONS
from memory_engine.store import _atomic_write, _directory_lock
from route2_grpo.models.scorer import SCORER_TEMPLATE_VERSION, render_scorer_input
from route2_grpo.protocol.episode_manifest import (
    ANON_DB_PATH,
    EXP014_DIR,
    ROOT,
    GoldLabelVault,
    digest,
    episode_group,
    file_hash,
    load_train_targets,
    read_json,
    require,
)

DEFAULT_PROTOCOL_DIR = ROOT / "024_route2_协议与数据构造_016_023_v2"
DEFAULT_MANIFEST_PATH = DEFAULT_PROTOCOL_DIR / "protocol_manifest.json"
DEFAULT_VAULT_PATH = DEFAULT_PROTOCOL_DIR / "train_gold_vault.json"

_CONTROL_LINE_BREAKS = ("\x85", "\u2028", "\u2029")


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Iterate JSONL strictly line-by-line (newline='\\n'); never uses str.splitlines()."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8", newline="\n") as stream:
        for line_no, raw_line in enumerate(stream, start=1):
            if raw_line.endswith("\n"):
                line = raw_line[:-1]
            else:
                line = raw_line
            if not line.strip():
                raise ValueError(f"Empty or blank JSONL line at {file_path}:{line_no}")
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {file_path}:{line_no}")
            yield obj


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Atomically write JSONL rows separated strictly by '\\n'."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=out_path.parent, delete=False
    )
    tmp_path = Path(tmp.name)
    count = 0
    try:
        with tmp:
            for row in rows:
                encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
                if "\n" in encoded or "\r" in encoded:
                    raise ValueError("Serialized JSON line unexpectedly contains CR/LF")
                tmp.write(encoded + "\n")
                count += 1
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return count


def _quantile_stats(values: Sequence[int]) -> dict[str, int | float | None]:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return {"count": 0, "min": None, "avg": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "count": n,
        "min": ordered[0],
        "avg": round(sum(ordered) / n, 3),
        "p50": ordered[ceil(n * 50 / 100) - 1],
        "p95": ordered[ceil(n * 95 / 100) - 1],
        "p99": ordered[ceil(n * 99 / 100) - 1],
        "max": ordered[-1],
    }


def _verify_protocol_and_vault(
    manifest_path: Path,
    vault_path: Path,
) -> tuple[dict[str, Any], GoldLabelVault, str, str]:
    manifest = read_json(manifest_path)
    manifest_copy = dict(manifest)
    protocol_sha256 = manifest_copy.pop("protocol_sha256", None)
    require(
        isinstance(protocol_sha256, str) and digest(manifest_copy) == protocol_sha256,
        f"Protocol manifest checksum verification failed: {manifest_path}",
    )
    vault_sha256 = file_hash(vault_path)
    require(
        manifest.get("train_gold_vault_sha256") == vault_sha256,
        f"Vault SHA-256 mismatch against manifest: {vault_path}",
    )
    vault = GoldLabelVault.load(vault_path)
    return manifest, vault, protocol_sha256, vault_sha256


def _count_control_line_breaks(row: dict[str, Any]) -> dict[str, int]:
    texts = [row["target"]["speaker"], row["target"]["text"]]
    for turn in row["local_dialogue"]:
        texts.append(turn["speaker"])
        texts.append(turn["text"])
    joined = "".join(texts)
    return {repr(ch): joined.count(ch) for ch in _CONTROL_LINE_BREAKS if ch in joined}


def export_dialog_scorer_dataset(
    *,
    out_dir: str | Path,
    db_path: str | Path = ANON_DB_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    vault_path: str | Path = DEFAULT_VAULT_PATH,
    exp014_dir: str | Path = EXP014_DIR,
    context_mode: ContextMode = "meld_dialog",
    window: int = 12,
    targets: Sequence[MeldTarget] | None = None,
) -> dict[str, Any]:
    """Export self-contained dialog-only scorer JSONL and metadata summary."""
    out_root = Path(out_dir)
    manifest_p = Path(manifest_path)
    vault_p = Path(vault_path)
    db_p = Path(db_path)

    if out_root.resolve().is_relative_to(manifest_p.parent.resolve()):
        raise ValueError("out_dir must not be inside the read-only frozen protocol directory")

    manifest, vault, protocol_sha256, vault_sha256 = _verify_protocol_and_vault(manifest_p, vault_p)
    exp014_flags = load_exp014_flags(exp014_dir)

    is_full_population = targets is None
    selected_targets = list(load_train_targets(with_gold=False) if targets is None else targets)
    require(len(selected_targets) > 0, "No targets to export")

    fold_of_sample = manifest["fold_of_sample"]
    fold_of_episode = manifest["fold_of_episode"]

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    fold_counts: Counter[int] = Counter()
    fold_episode_groups: dict[int, set[str]] = defaultdict(set)
    emotion_counts: Counter[str] = Counter()
    exp014_counts: Counter[bool] = Counter()
    turn_lengths: list[int] = []
    rendered_char_lengths: list[int] = []
    control_char_rows = 0
    control_char_totals: Counter[str] = Counter()

    for target in selected_targets:
        sid = target.sample_id
        require(sid not in seen_ids, f"Duplicate target sample_id: {sid}")
        seen_ids.add(sid)
        require(sid in fold_of_sample, f"sample_id missing from frozen manifest: {sid}")

        fold = fold_of_sample[sid]
        require(type(fold) is int and fold in (0, 1, 2), f"Invalid fold {fold!r} for {sid}")
        ep_key = f"S{target.season:02d}E{target.episode:02d}"
        require(
            fold_of_episode.get(ep_key) == fold,
            f"Episode fold mismatch for {sid} ({ep_key}): manifest={fold_of_episode.get(ep_key)} vs {fold}",
        )
        ep_grp = episode_group(target.season, target.episode)

        # Fetch gold strictly from the isolated GoldLabelVault and double-check fold gating.
        gold_emotion = vault.get_gold(sid, exclude_fold=(fold + 1) % 3)
        require(gold_emotion in EMOTIONS, f"Unknown gold_emotion {gold_emotion!r} for {sid}")

        require(sid in exp014_flags, f"Missing exp014 decision for {sid}")
        needs_long_history = exp014_flags[sid]["needs_long_history"]
        require(type(needs_long_history) is bool, f"Invalid exp014 flag for {sid}")

        context = get_local_context(db_p, target, mode=context_mode, window=window)
        local_dialogue = [{"speaker": u.speaker, "text": u.text} for u in context]
        target_payload = target.actor_input()

        row = {
            "sample_id": sid,
            "fold": fold,
            "season": target.season,
            "episode": target.episode,
            "episode_group": ep_grp,
            "local_dialogue": local_dialogue,
            "target": target_payload,
            "gold_emotion": gold_emotion,
            "exp014_needs_long_history": needs_long_history,
            "protocol_sha256": protocol_sha256,
        }
        rows.append(row)

        fold_counts[fold] += 1
        fold_episode_groups[fold].add(ep_grp)
        emotion_counts[gold_emotion] += 1
        exp014_counts[needs_long_history] += 1
        turn_lengths.append(len(local_dialogue))

        rendered = render_scorer_input(local_dialogue, target_payload, view="dialog_only")
        rendered_char_lengths.append(len(rendered.text))

        ctrl = _count_control_line_breaks(row)
        if ctrl:
            control_char_rows += 1
            control_char_totals.update(ctrl)

    all_episode_groups = {r["episode_group"] for r in rows}
    if is_full_population:
        expected_total = len(fold_of_sample)
        require(len(rows) == expected_total == 9638, f"Expected 9638 rows, got {len(rows)}")
        require(len(all_episode_groups) == 129, f"Expected 129 episode_groups, got {len(all_episode_groups)}")
        for entry in manifest["fold_summary"]:
            f_idx = entry["fold"]
            require(
                fold_counts[f_idx] == entry["samples"],
                f"Fold {f_idx} sample count mismatch: {fold_counts[f_idx]} vs {entry['samples']}",
            )
            require(
                len(fold_episode_groups[f_idx]) == entry["episodes"],
                f"Fold {f_idx} episode_group count mismatch: "
                f"{len(fold_episode_groups[f_idx])} vs {entry['episodes']}",
            )

    stem = f"train_all_dialog_{len(rows)}"
    data_path = out_root / f"{stem}.jsonl"
    summary_path = out_root / f"{stem}_summary.json"

    out_root.mkdir(parents=True, exist_ok=True)
    with _directory_lock(out_root, exclusive=True):
        written = write_jsonl_atomic(data_path, rows)
        require(written == len(rows), f"Written line count mismatch: {written} vs {len(rows)}")

        # Round-trip audit using line-by-line reader (verifies \x85 / Unicode line-break immunity).
        reloaded_count = sum(1 for _ in iter_jsonl(data_path))
        require(
            reloaded_count == len(rows),
            f"JSONL round-trip line count mismatch: {reloaded_count} vs {len(rows)}",
        )

        dataset_sha256 = file_hash(data_path)
        summary: dict[str, Any] = {
            "dataset_file": data_path.name,
            "dataset_sha256": dataset_sha256,
            "total_samples": len(rows),
            "num_episode_groups": len(all_episode_groups),
            "protocol_sha256": protocol_sha256,
            "train_gold_vault_sha256": vault_sha256,
            "template_version": SCORER_TEMPLATE_VERSION,
            "context_mode": context_mode,
            "window": window,
            "emotions_order": list(EMOTIONS),
            "fold_counts": {str(f): fold_counts[f] for f in (0, 1, 2)},
            "fold_episode_group_counts": {str(f): len(fold_episode_groups[f]) for f in (0, 1, 2)},
            "emotion_counts": {e: emotion_counts[e] for e in EMOTIONS},
            "exp014_counts": {
                "positive": exp014_counts[True],
                "negative": exp014_counts[False],
            },
            "local_dialogue_turns_stats": _quantile_stats(turn_lengths),
            "rendered_char_len_stats": _quantile_stats(rendered_char_lengths),
            "control_line_break_audit": {
                "rows_with_control_breaks": control_char_rows,
                "char_counts": dict(control_char_totals),
                "round_trip_verified_lines": reloaded_count,
            },
        }
        _atomic_write(summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for exported JSONL")
    parser.add_argument("--db-path", type=Path, default=ANON_DB_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--vault-path", type=Path, default=DEFAULT_VAULT_PATH)
    parser.add_argument("--exp014-dir", type=Path, default=EXP014_DIR)
    parser.add_argument(
        "--context-mode",
        choices=("meld_dialog", "same_scene", "script_window"),
        default="meld_dialog",
    )
    parser.add_argument("--window", type=int, default=12)
    args = parser.parse_args(argv)
    summary = export_dialog_scorer_dataset(
        out_dir=args.out_dir,
        db_path=args.db_path,
        manifest_path=args.manifest_path,
        vault_path=args.vault_path,
        exp014_dir=args.exp014_dir,
        context_mode=args.context_mode,
        window=args.window,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
