"""Build the full 9,638-sample Route 2 recognizer SFT dataset by expanding frozen 024.

Reuses the 2,876 frozen samples in experiment/024_route2_协议与数据构造_016_023_v2/ verbatim,
runs blind Step 1a + causal 016/023 replay + Step 1b (Pass A / B / C) strictly on the
remaining 6,762 missing train_all samples (all exp014-), merges in canonical 9,638 order,
and validates every sample through convert_024_row_to_recognizer_messages() and
build_sft_token_labels().
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any

FRIENDS = Path(__file__).resolve().parents[2]
if str(FRIENDS) not in sys.path:
    sys.path.insert(0, str(FRIENDS))

from memory_engine.db import load_exp014_flags
from memory_engine.prompts import EMOTIONS
from memory_engine.store import _atomic_write, _directory_lock
from route2_grpo.data import blind_queries, codex_clean, round2_cot
from route2_grpo.data.sft_output import encode, publish
from route2_grpo.models import recognizer as rec
from route2_grpo.protocol.episode_manifest import (
    EXP014_DIR,
    EXP018_TRAIN_PREDS,
    ROOT,
    GoldLabelVault,
    audit_exp018_queries,
    digest,
    episode_group,
    file_hash,
    jsonl_rows,
    load_composite_store,
    load_train_targets,
    read_json,
    require,
    train_ids,
    write_json,
)
from route2_grpo.training.train_recognizer_sft import audit_mask

EXP024_DIR = ROOT / "024_route2_协议与数据构造_016_023_v2"
EXP025_DIALOG = ROOT / "025_route2_无记忆分类头_3fold_dialog/train_all_dialog_9638.jsonl"
DEFAULT_OUT_DIR = ROOT / "027_route2_全量识别器SFT数据_9638"

DECISIONS_MISSING = "blind_queries_6762.jsonl"
REPLAY_MISSING = "missing_replayed_6762.jsonl"
REPLAY_MISSING_SUMMARY = "replay_6762_summary.json"
REPLAY_ALL = "train_all_replayed_9638.jsonl"
REPLAY_ALL_SUMMARY = "replay_9638_summary.json"
STEP1A_MODE = "production_missing_6762"

FROZEN_024_SHA256 = {
    "protocol_manifest.json": "9310cd3c89ef73bb14e563534a9ad7576a937180984d91219a45b127155711da",
    "train_gold_vault.json": "5151eb65b47ca6990863623725f99cd2fc0431b874724eeb10fae20d08f6ead7",
    "sft_recognizer_2876.jsonl": "e8f4fdc47f6eb0a166e063fd72b9c80193d4284484c65d60c92803642d8954ff",
    "train_1to1_replayed_2876.jsonl": "5bf88b299a76df4f7e0c05ad845fa4650a573206c64ddbf81d7b9fbd06f58ef6",
}
FROZEN_025_DIALOG_SHA256 = "d7536e9ec806e8a7dcf1d20a6a4a9641b3f1ed4b00a6d7cd8d134e038297d388"
EXPECTED_SFT_KEYS = (
    "sample_id",
    "fold",
    "season",
    "episode",
    "searched",
    "query_source",
    "cot_source",
    "gold_emotion",
    "blind_emotion",
    "blind_correct",
    "search_reason",
    "final_reason",
    "est_total_chars",
    "messages",
)
_RATE_LIMIT_RE = re.compile(r"(?:429|too many requests|rate[_\s-]*limit|overloaded)", re.I)
_BLIND_FORBIDDEN_RE = re.compile(r"(?i)gold_emotion|target_emotion|<think>|[\u4e00-\u9fff]")
_NO_MEMORY_FORBIDDEN_RE = re.compile(r"tool_output|014|S\d{2}E\d{2}")


class CharQwenTokenizer:
    """Character-level Qwen chat template mock matching test_recognizer_sft.QwenMock."""

    def apply_chat_template(self, messages, *, tools=None, tokenize=False, add_generation_prompt=False):
        require(not tokenize, "CharQwenTokenizer expects tokenize=False")
        turns = []
        for msg in messages:
            role, content = msg["role"], msg["content"]
            if role == "system" and tools:
                content += "\n<tools>" + json.dumps(tools) + "</tools>\n<tool_call>example</tool_call>"
            if role == "tool":
                role, content = "user", "<tool_response>\n" + content + "\n</tool_response>"
            if msg.get("tool_calls"):
                call = msg["tool_calls"][0]["function"]
                content += "\n<tool_call>\n" + json.dumps(call) + "\n</tool_call>"
            turns.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            turns.append("<|im_start|>assistant\n")
        return "".join(turns)

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def verify_024_inputs(exp024_dir: Path = EXP024_DIR, exp025_dialog: Path | None = EXP025_DIALOG) -> dict[str, Any]:
    """Strictly verify all frozen 024 (and 025 order) inputs without modifying them."""
    exp024_dir = Path(exp024_dir)
    for name, expected in FROZEN_024_SHA256.items():
        path = exp024_dir / name
        require(path.is_file(), f"Missing frozen 024 file: {path}")
        actual = file_hash(path)
        require(actual == expected, f"Frozen 024 SHA-256 mismatch for {name}: {actual} != {expected}")
    manifest = read_json(exp024_dir / "protocol_manifest.json")
    protocol_sha = manifest.pop("protocol_sha256")
    require(protocol_sha == digest(manifest), "024 protocol_manifest checksum mismatch")
    manifest["protocol_sha256"] = protocol_sha
    require(
        manifest["train_gold_vault_sha256"] == FROZEN_024_SHA256["train_gold_vault.json"],
        "024 manifest vault SHA-256 mismatch",
    )
    require(
        all(file_hash(Path(p)) == expected for p, expected in manifest["input_sha256"].items()),
        "Frozen protocol inputs changed",
    )
    if exp025_dialog is not None and Path(exp025_dialog).is_file():
        actual_025 = file_hash(Path(exp025_dialog))
        require(actual_025 == FROZEN_025_DIALOG_SHA256, f"Frozen 025 SHA-256 mismatch: {actual_025}")
    return manifest


def ensure_frozen_protocol_copies(out_dir: Path, exp024_dir: Path = EXP024_DIR) -> None:
    """Copy frozen protocol_manifest.json and train_gold_vault.json atomically into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("protocol_manifest.json", "train_gold_vault.json"):
        src = Path(exp024_dir) / name
        dst = out_dir / name
        expected = FROZEN_024_SHA256[name]
        if dst.is_file():
            require(file_hash(dst) == expected, f"Existing {dst} differs from frozen 024 {name}")
        else:
            _atomic_write(dst, src.read_text(encoding="utf-8"))
            require(file_hash(dst) == expected, f"Copied {dst} checksum mismatch")


def make_resilient_codex_runner(
    *,
    stage_label: str,
    launch_interval_s: float = 10.0,
    rate_limit_cooldown_s: float = 60.0,
    error_cooldown_s: float = 30.0,
    log_every: int = 10,
    base_runner=codex_clean.run_clean_codex,
):
    """Wrap codex_clean.run_clean_codex with configurable launch pacing, 429 cooldown, and progress logs."""
    lock = threading.Lock()
    stats = {"calls": 0, "ok": 0, "err": 0, "rate_limits": 0, "started": time.monotonic()}

    def runner(system_prompt: str, user_prompt: str, **kwargs):
        call_kwargs = dict(kwargs)
        call_kwargs.setdefault("min_launch_interval_s", launch_interval_s)
        response = base_runner(system_prompt, user_prompt, **call_kwargs)
        err_blob = "\n".join(
            [
                str(response.get("stderr") or ""),
                *(str(e) for e in (response.get("event_errors") or ())),
            ]
        )
        hit_429 = bool(_RATE_LIMIT_RE.search(err_blob))
        failed = bool(response.get("timed_out")) or response.get("returncode") != 0
        if hit_429:
            codex_clean._note_rate_limit_cooldown(rate_limit_cooldown_s)
        elif failed:
            codex_clean._note_rate_limit_cooldown(error_cooldown_s)
        with lock:
            stats["calls"] += 1
            if failed:
                stats["err"] += 1
            else:
                stats["ok"] += 1
            if hit_429:
                stats["rate_limits"] += 1
            count = stats["calls"]
            should_log = hit_429 or failed or count == 1 or (log_every > 0 and count % log_every == 0)
            if should_log:
                elapsed = time.monotonic() - stats["started"]
                _log(
                    f"[{stage_label}] calls={count} ok={stats['ok']} err={stats['err']} "
                    f"rl429={stats['rate_limits']} last_lat={response.get('latency_s')}s "
                    f"rc={response.get('returncode')} timed_out={response.get('timed_out')} "
                    f"elapsed={elapsed:.0f}s"
                )
        return response

    return runner


def load_missing_targets(exp014_dir: Path = EXP014_DIR, exp018_path: Path = EXP018_TRAIN_PREDS):
    """Load the exact 6,762 missing train_all targets (all exp014-, blind without gold)."""
    ids = train_ids()
    audit = audit_exp018_queries(exp018_path, ids)
    missing_ids = set(audit["missing_ids"])
    require(len(missing_ids) == 6762, f"Expected 6,762 missing IDs, got {len(missing_ids)}")
    flags = load_exp014_flags(exp014_dir)
    require(
        all(not flags[sid]["needs_long_history"] for sid in missing_ids),
        "Unexpected exp014+ sample in missing_ids",
    )
    all_targets = load_train_targets(with_gold=False)
    missing_targets = [t for t in all_targets if t.sample_id in missing_ids]
    require(len(missing_targets) == 6762, "Missing target alignment count mismatch")
    return all_targets, missing_targets, missing_ids, audit


def select_packed_prefix(targets, batch_size: int, limit: int | None):
    if limit is None:
        return list(targets)
    require(limit > 0, "limit must be positive")
    packed = [t for group in blind_queries.pack_zero_same_episode_batches(targets, batch_size) for t in group]
    return packed[:limit]


def replay_targets_subset(targets, folds, decisions, store, out_path: Path, summary_path: Path, *,
                          protocol_sha256: str, subset_label: str) -> dict[str, Any]:
    """Causally replay a subset of Step 1a decisions on the frozen 016+023 composite store."""
    counts: Counter[str] = Counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_path.parent, delete=False) as stream:
        tmp_path = Path(stream.name)
    try:
        with tmp_path.open("w", encoding="utf-8") as stream:
            for t in targets:
                sid = t.sample_id
                row = blind_queries.replay_one(t, folds[sid], "step1a_v2", decisions[sid], store)
                stream.write(encode(row) + "\n")
                counts["step1a_v2"] += 1
                counts["searched" if row["searched"] else "direct"] += 1
                counts["fast_hits_checked"] += len(row["recalled_fast_records"])
                counts["card_hits_checked"] += len(row["recalled_card_ids"])
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    summary = dict(
        subset=subset_label,
        total=len(targets),
        **counts,
        retrieval=blind_queries.RETRIEVAL,
        protocol_sha256=protocol_sha256,
        replay_sha256=file_hash(out_path),
    )
    write_json(summary_path, summary)
    return summary


def merge_replays_9638(out_dir: Path, manifest: dict[str, Any], all_targets,
                       exp024_dir: Path = EXP024_DIR) -> dict[str, Any]:
    """Merge frozen 024 2,876 replay with 027 6,762 replay in canonical 9,638 order."""
    path_024 = Path(exp024_dir) / "train_1to1_replayed_2876.jsonl"
    path_6762 = Path(out_dir) / REPLAY_MISSING
    require(file_hash(path_024) == FROZEN_024_SHA256["train_1to1_replayed_2876.jsonl"], "024 replay hash mismatch")
    by_id: dict[str, dict[str, Any]] = {}
    for row in jsonl_rows(path_024):
        sid = row["sample_id"]
        require(sid not in by_id, f"Duplicate 024 replay ID: {sid}")
        by_id[sid] = row
    require(len(by_id) == 2876, "Unexpected 024 replay count")
    added = 0
    for row in jsonl_rows(path_6762):
        sid = row["sample_id"]
        require(sid not in by_id, f"Overlapping or duplicate 6762 replay ID: {sid}")
        by_id[sid] = row
        added += 1
    require(added == 6762 and len(by_id) == 9638, f"Incomplete replay merge: {len(by_id)}")

    out_path = Path(out_dir) / REPLAY_ALL
    counts: Counter[str] = Counter()
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_dir, delete=False) as stream:
        tmp_path = Path(stream.name)
    try:
        with tmp_path.open("w", encoding="utf-8") as stream:
            for t in all_targets:
                row = by_id[t.sample_id]
                require(row["fold"] == manifest["fold_of_sample"][t.sample_id], f"Fold mismatch: {t.sample_id}")
                stream.write(encode(row) + "\n")
                counts[row["query_source"]] += 1
                counts["searched" if row["searched"] else "direct"] += 1
                counts["fast_hits_checked"] += len(row["recalled_fast_records"])
                counts["card_hits_checked"] += len(row["recalled_card_ids"])
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    summary = dict(
        subset="train_all",
        total=9638,
        **counts,
        reused_024_replay_sha256=FROZEN_024_SHA256["train_1to1_replayed_2876.jsonl"],
        missing_6762_replay_sha256=file_hash(path_6762),
        retrieval=blind_queries.RETRIEVAL,
        protocol_sha256=manifest["protocol_sha256"],
        replay_sha256=file_hash(out_path),
    )
    write_json(Path(out_dir) / REPLAY_ALL_SUMMARY, summary)
    return summary


def audit_raw_codex_logs(raw_dir: Path, targets_by_id: dict[str, Any], *,
                         step1a_log_path: Path | None = None,
                         check_step1b: bool = True) -> dict[str, Any]:
    """Audit raw Codex call logs for zero gold leakage in blind stages and zero same-episode batching."""
    raw_dir = Path(raw_dir)
    report: dict[str, Any] = {}
    stages: list[tuple[str, Path, bool, bool]] = []
    if step1a_log_path is not None and Path(step1a_log_path).is_file():
        stages.append(("step1a", Path(step1a_log_path), True, True))
    if check_step1b:
        for stage, is_blind, no_mem in (
            ("pass_a", True, True),
            ("pass_b", True, False),
            ("pass_c", False, False),
        ):
            p = raw_dir / f"raw_codex_calls_step1b_{stage}.jsonl"
            if p.is_file():
                stages.append((stage, p, is_blind, no_mem))

    for name, path, is_blind, no_mem in stages:
        total_calls = accepted_calls = failed_calls = 0
        for call in jsonl_rows(path):
            total_calls += 1
            if call.get("accepted"):
                accepted_calls += 1
            else:
                failed_calls += 1
            # Zero same-episode batching check
            sids = call["sample_ids"]
            groups = [episode_group(targets_by_id[s].season, targets_by_id[s].episode) for s in sids]
            require(len(groups) == len(set(groups)), f"{name} same-episode batch detected: {sids}")
            prompt_blob = str(call.get("system_prompt", "")) + "\n" + str(call.get("user_prompt", ""))
            if is_blind:
                require(not _BLIND_FORBIDDEN_RE.search(prompt_blob), f"Blind leak in {name} batch {call.get('batch_id')}")
                for item in json.loads(call["user_prompt"]):
                    expected_keys = {"sample_id", "local_dialogue", "target"}
                    if name == "pass_b" and "tool_output" in item:
                        expected_keys.add("tool_output")
                    require(set(item) == expected_keys, f"Unexpected blind item keys in {name}: {set(item)}")
            if no_mem:
                require(not _NO_MEMORY_FORBIDDEN_RE.search(prompt_blob), f"Memory/episode leak in {name}")
        report[name] = dict(total_calls=total_calls, accepted_calls=accepted_calls, failed_calls=failed_calls)
    return report


def validate_sft_rows_strict(
    rows: list[dict[str, Any]],
    *,
    manifest: dict[str, Any],
    vault: GoldLabelVault,
    replay_by_id: dict[str, dict[str, Any]] | None = None,
    tokenizer=None,
    max_seq_len: int = 32768,
    strict_reason_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Validate every SFT row through recognizer conversion, token labeling, mask audit, and causal checks."""
    tok = tokenizer if tokenizer is not None else CharQwenTokenizer()
    seen: set[str] = set()
    max_tokens = 0
    max_supervised = 0
    strict_r1_ok = 0
    strict_r2_ok = 0
    searched_count = 0
    causal_fast_checked = 0
    causal_cards_checked = 0

    for row in rows:
        sid = row["sample_id"]
        require(sid not in seen, f"Duplicate SFT sample_id: {sid}")
        seen.add(sid)
        require(tuple(row.keys()) == EXPECTED_SFT_KEYS, f"Unexpected keys for {sid}: {list(row.keys())}")
        require(row["fold"] == manifest["fold_of_sample"][sid], f"Fold mismatch: {sid}")
        gold = vault.get_gold(sid)
        require(row["gold_emotion"] == gold and gold in EMOTIONS, f"Gold mismatch: {sid}")
        require(row["blind_emotion"] in EMOTIONS, f"Invalid blind_emotion: {sid}")
        require(row["blind_correct"] is (row["blind_emotion"] == gold), f"blind_correct mismatch: {sid}")
        require(row["cot_source"] == ("blind_correct" if row["blind_correct"] else "star"), f"cot_source mismatch: {sid}")
        if strict_reason_ids is None or sid in strict_reason_ids:
            if row["searched"]:
                round2_cot.validate_reason(row["search_reason"])
            else:
                require(row["search_reason"] is None, f"Unexpected search_reason for direct sample: {sid}")
            round2_cot.validate_reason(row["final_reason"])
        final_json = json.loads(row["messages"][-1]["content"])
        require(list(final_json.keys()) == ["reason", "emotion"], f"Final JSON key order invalid: {sid}")
        require(final_json["emotion"] == gold and final_json["reason"] == row["final_reason"], f"Final msg mismatch: {sid}")

        if replay_by_id is not None:
            rep = replay_by_id[sid]
            require(rep["searched"] is row["searched"], f"Replay searched mismatch: {sid}")
            if rep["searched"]:
                for h in rep["recalled_fast_records"]:
                    require(h["end_order"] < rep["target_order"] and h["end_scene_pk"] != rep["scene_pk"],
                            f"Noncausal fast hit in replay: {sid}")
                    causal_fast_checked += 1
                causal_cards_checked += len(rep["recalled_card_ids"])

        messages = rec.convert_024_row_to_recognizer_messages(row)
        item = rec.build_sft_token_labels(
            tok,
            messages,
            tools=rec.QWEN_SEARCH_MEMORY_TOOLS,
            max_seq_len=max_seq_len,
            strict_no_truncation=True,
        )
        audit_mask(tok, item, messages)
        max_tokens = max(max_tokens, item["total_tokens"])
        max_supervised = max(max_supervised, item["supervised_tokens"])

        if row["searched"]:
            searched_count += 1
            call_obj = messages[2]["tool_calls"][0]["function"]
            r1_text = messages[2]["content"] + "\n<tool_call>\n" + json.dumps(call_obj) + "\n</tool_call>"
            p1 = rec.parse_round1_output(r1_text)
            require(p1["strict_format_ok"] and p1["action"] == "search_memory", f"R1 strict format failed: {sid}")
            strict_r1_ok += 1
        p2 = rec.parse_round2_output(messages[-1]["content"])
        require(p2["strict_format_ok"] and p2["emotion"] == gold, f"R2 strict format failed: {sid}")
        strict_r2_ok += 1

    return dict(
        rows_validated=len(rows),
        searched_rows=searched_count,
        direct_rows=len(rows) - searched_count,
        strict_r1_ok=strict_r1_ok,
        strict_r2_ok=strict_r2_ok,
        strict_format_rate=1.0 if rows else None,
        max_tokens_checked=max_tokens,
        max_supervised_tokens_checked=max_supervised,
        tokenizer_class=type(tok).__name__,
        causal_fast_checked=causal_fast_checked,
        causal_cards_checked=causal_cards_checked,
    )


def _count_jsonl_ids(path: Path) -> int:
    if not path.is_file():
        return 0
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = row.get("sample_id")
            if isinstance(sid, str):
                seen.add(sid)
    return len(seen)


def run_with_auto_resume(
    stage_name: str,
    fn,
    progress_fn,
    *,
    max_zero_progress_retries: int = 5,
    base_backoff_s: float = 60.0,
):
    """Run a checkpointed stage with outer resume retries across transient Codex API outages."""
    zero_progress_streak = 0
    attempt = 0
    while True:
        attempt += 1
        before = progress_fn()
        _log(f"Starting stage={stage_name} attempt={attempt} checkpoint_done={before}")
        try:
            result = fn()
            after = progress_fn()
            _log(f"Completed stage={stage_name} attempt={attempt} checkpoint_done={after}")
            return result
        except RuntimeError as exc:
            after = progress_fn()
            gained = after - before
            if gained > 0:
                zero_progress_streak = 0
            else:
                zero_progress_streak += 1
            _log(
                f"Stage={stage_name} interrupted (attempt={attempt}, gained={gained}, "
                f"done={after}, zero_streak={zero_progress_streak}/{max_zero_progress_retries}): {exc}"
            )
            if zero_progress_streak >= max_zero_progress_retries:
                raise
            sleep_s = min(300.0, base_backoff_s * zero_progress_streak)
            _log(f"Sleeping {sleep_s:.0f}s before auto-resuming stage={stage_name}...")
            time.sleep(sleep_s)


def run_step1a_missing(
    out_dir: Path,
    *,
    limit: int | None = None,
    batch_size: int = 10,
    workers: int = 6,
    launch_interval_s: float = 10.0,
    model: str = "gpt-6.2-astra",
    reasoning_effort: str = "medium",
    timeout_s: int = 300,
    exp024_dir: Path = EXP024_DIR,
    runner=None,
) -> dict[str, Any]:
    """Run blind Step 1a on the 6,762 missing samples (or a packed prefix when limit is set)."""
    out_dir = Path(out_dir)
    manifest = verify_024_inputs(exp024_dir)
    ensure_frozen_protocol_copies(out_dir, exp024_dir)
    all_targets, missing_targets, missing_ids, _ = load_missing_targets()
    selected = select_packed_prefix(missing_targets, batch_size, limit)
    active_runner = runner or make_resilient_codex_runner(
        stage_label="step1a", launch_interval_s=launch_interval_s,
    )
    with _directory_lock(out_dir, exclusive=True):
        decisions = blind_queries.run_decisions(
            selected,
            out_dir,
            allowed_ids=missing_ids,
            protocol_sha256=manifest["protocol_sha256"],
            batch_size=batch_size,
            workers=workers,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout_s=timeout_s,
            filename=DECISIONS_MISSING,
            mode=STEP1A_MODE,
            runner=active_runner,
        )
        result: dict[str, Any] = dict(
            stage="step1a",
            selected=len(decisions),
            pending_total=len(missing_ids),
            searched=sum(1 for d in decisions.values() if d["action"] == "search_memory"),
            direct=sum(1 for d in decisions.values() if d["action"] == "direct"),
        )
        if limit is None and set(decisions) == missing_ids:
            store = load_composite_store()
            rep_6762 = replay_targets_subset(
                missing_targets,
                manifest["fold_of_sample"],
                decisions,
                store,
                out_dir / REPLAY_MISSING,
                out_dir / REPLAY_MISSING_SUMMARY,
                protocol_sha256=manifest["protocol_sha256"],
                subset_label="train_missing_6762",
            )
            rep_9638 = merge_replays_9638(out_dir, manifest, all_targets, exp024_dir=exp024_dir)
            result["replay_6762"] = rep_6762
            result["replay_9638"] = rep_9638
        return result


def run_smoke_30(
    out_dir: Path,
    *,
    smoke_n: int = 30,
    step1a_batch_size: int = 10,
    pass_a_batch_size: int = 10,
    pass_b_batch_size: int = 6,
    pass_c_batch_size: int = 6,
    workers: int = 6,
    launch_interval_s: float = 10.0,
    model: str = "gpt-6.2-astra",
    reasoning_effort: str = "medium",
    timeout_s: int = 300,
    exp024_dir: Path = EXP024_DIR,
    step1a_runner=None,
    step1b_runner=None,
) -> dict[str, Any]:
    """Run an end-to-end smoke test on smoke_n missing samples (reusing their Step 1a checkpoints)."""
    out_dir = Path(out_dir)
    manifest = verify_024_inputs(exp024_dir)
    ensure_frozen_protocol_copies(out_dir, exp024_dir)
    all_targets, missing_targets, missing_ids, _ = load_missing_targets()
    targets_by_id = {t.sample_id: t for t in all_targets}
    selected = select_packed_prefix(missing_targets, step1a_batch_size, smoke_n)
    selected_ids = [t.sample_id for t in selected]

    # Step 1a writes into main out_dir checkpoints so those 30 calls are reused by full production!
    s1a_runner = step1a_runner or make_resilient_codex_runner(
        stage_label="smoke_step1a", launch_interval_s=launch_interval_s, log_every=1,
    )
    with _directory_lock(out_dir, exclusive=True):
        decisions = blind_queries.run_decisions(
            selected,
            out_dir,
            allowed_ids=missing_ids,
            protocol_sha256=manifest["protocol_sha256"],
            batch_size=step1a_batch_size,
            workers=workers,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout_s=timeout_s,
            filename=DECISIONS_MISSING,
            mode=STEP1A_MODE,
            runner=s1a_runner,
        )

    smoke_dir = out_dir / f"smoke_{smoke_n}"
    ensure_frozen_protocol_copies(smoke_dir, exp024_dir)
    store = load_composite_store()
    smoke_replay_path = smoke_dir / f"smoke_replayed_{smoke_n}.jsonl"
    smoke_replay_summary = replay_targets_subset(
        selected,
        manifest["fold_of_sample"],
        decisions,
        store,
        smoke_replay_path,
        smoke_dir / f"smoke_replay_{smoke_n}_summary.json",
        protocol_sha256=manifest["protocol_sha256"],
        subset_label=f"smoke_{smoke_n}",
    )

    s1b_runner = step1b_runner or make_resilient_codex_runner(
        stage_label="smoke_step1b", launch_interval_s=launch_interval_s, log_every=2,
    )
    sft_summary = round2_cot.run_pipeline(
        smoke_dir,
        smoke_replay_path,
        stage="all",
        workers=workers,
        launch_interval_s=launch_interval_s,
        pass_a_batch_size=pass_a_batch_size,
        pass_b_batch_size=pass_b_batch_size,
        pass_c_batch_size=pass_c_batch_size,
        model=model,
        reasoning_effort=reasoning_effort,
        timeout_s=timeout_s,
        runner=s1b_runner,
    )

    vault = GoldLabelVault.load(smoke_dir / "train_gold_vault.json")
    smoke_rows = list(jsonl_rows(smoke_dir / f"sft_recognizer_{smoke_n}.jsonl"))
    replay_by_id = {r["sample_id"]: r for r in jsonl_rows(smoke_replay_path)}
    validation = validate_sft_rows_strict(
        smoke_rows,
        manifest=manifest,
        vault=vault,
        replay_by_id=replay_by_id,
    )
    raw_audit = audit_raw_codex_logs(
        smoke_dir,
        targets_by_id,
        step1a_log_path=out_dir / blind_queries.RAW_LOG,
        check_step1b=True,
    )
    audit_report = dict(
        smoke_n=smoke_n,
        sample_ids=selected_ids,
        replay_summary=smoke_replay_summary,
        sft_summary=sft_summary,
        validation=validation,
        raw_log_audit=raw_audit,
        search_rate=smoke_replay_summary["searched"] / smoke_n,
        blind_accuracy=sft_summary["blind_accuracy"],
        zero_gold_leakage_verified=True,
        zero_same_episode_batching_verified=True,
    )
    write_json(smoke_dir / f"smoke_{smoke_n}_audit.json", audit_report)
    return audit_report


def merge_and_validate_9638(
    out_dir: Path,
    *,
    exp024_dir: Path = EXP024_DIR,
    exp025_dialog: Path | None = EXP025_DIALOG,
    exp014_dir: Path = EXP014_DIR,
    model: str = "gpt-6.2-astra",
    reasoning_effort: str = "medium",
    tokenizer=None,
    max_seq_len: int = 32768,
) -> dict[str, Any]:
    """Merge frozen 024 (2,876) and new 027 (6,762) SFT rows in canonical 9,638 order and strictly verify."""
    out_dir = Path(out_dir)
    exp024_dir = Path(exp024_dir)
    manifest = verify_024_inputs(exp024_dir, exp025_dialog)
    ensure_frozen_protocol_copies(out_dir, exp024_dir)
    all_targets, _, missing_ids, _ = load_missing_targets(exp014_dir=exp014_dir)
    targets_by_id = {t.sample_id: t for t in all_targets}
    canonical_ids = [t.sample_id for t in all_targets]
    if exp025_dialog is not None and Path(exp025_dialog).is_file():
        ids_025 = [r["sample_id"] for r in jsonl_rows(exp025_dialog)]
        require(ids_025 == canonical_ids, "025 train_all_dialog_9638 order differs from load_train_targets()")

    path_024 = exp024_dir / "sft_recognizer_2876.jsonl"
    path_6762 = out_dir / "sft_recognizer_6762.jsonl"
    require(path_6762.is_file(), f"Missing 6762 SFT file: {path_6762}")
    sha_024 = file_hash(path_024)
    require(sha_024 == FROZEN_024_SHA256["sft_recognizer_2876.jsonl"], "024 SFT checksum mismatch")
    sha_6762 = file_hash(path_6762)

    rows_024 = {r["sample_id"]: r for r in jsonl_rows(path_024)}
    rows_6762 = {r["sample_id"]: r for r in jsonl_rows(path_6762)}
    require(len(rows_024) == 2876, f"Expected 2876 rows in 024, got {len(rows_024)}")
    require(set(rows_6762) == missing_ids and len(rows_6762) == 6762, "6762 SFT population mismatch")
    require(set(rows_024).isdisjoint(rows_6762), "Overlap between 024 and 027 rows")
    require(set(rows_024) | set(rows_6762) == set(canonical_ids), "Merged IDs differ from canonical 9638")

    merged = [rows_024[sid] if sid in rows_024 else rows_6762[sid] for sid in canonical_ids]
    vault = GoldLabelVault.load(out_dir / "train_gold_vault.json")
    replay_path = out_dir / REPLAY_ALL
    replay_by_id = {r["sample_id"]: r for r in jsonl_rows(replay_path)} if replay_path.is_file() else None
    validation = validate_sft_rows_strict(
        merged,
        manifest=manifest,
        vault=vault,
        replay_by_id=replay_by_id,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        strict_reason_ids=missing_ids,
    )
    raw_audit = audit_raw_codex_logs(
        out_dir,
        targets_by_id,
        step1a_log_path=out_dir / blind_queries.RAW_LOG,
        check_step1b=True,
    )

    flags = load_exp014_flags(exp014_dir)
    base_summary = round2_cot.summarize(merged)
    by_source = {
        "024_reused": {
            **round2_cot.accuracy([r for r in merged if r["sample_id"] in rows_024]),
            "searched": sum(1 for r in merged if r["sample_id"] in rows_024 and r["searched"]),
            "direct": sum(1 for r in merged if r["sample_id"] in rows_024 and not r["searched"]),
        },
        "027_new": {
            **round2_cot.accuracy([r for r in merged if r["sample_id"] in rows_6762]),
            "searched": sum(1 for r in merged if r["sample_id"] in rows_6762 and r["searched"]),
            "direct": sum(1 for r in merged if r["sample_id"] in rows_6762 and not r["searched"]),
        },
    }
    by_exp014 = {
        label: {
            **round2_cot.accuracy([r for r in merged if flags[r["sample_id"]]["needs_long_history"] == flag]),
            "searched": sum(1 for r in merged if flags[r["sample_id"]]["needs_long_history"] == flag and r["searched"]),
            "direct": sum(1 for r in merged if flags[r["sample_id"]]["needs_long_history"] == flag and not r["searched"]),
        }
        for label, flag in (("014_positive", True), ("014_negative", False))
    }
    by_query_source = dict(Counter(r["query_source"] for r in merged))
    summary = {
        **base_summary,
        "by_source": by_source,
        "by_exp014": by_exp014,
        "by_query_source": by_query_source,
        "protocol_sha256": manifest["protocol_sha256"],
        "vault_sha256": FROZEN_024_SHA256["train_gold_vault.json"],
        "source_024_sha256": sha_024,
        "new_6762_sha256": sha_6762,
        "replay_9638_sha256": file_hash(replay_path) if replay_path.is_file() else None,
        "request_model": model,
        "reasoning_effort": reasoning_effort,
        "validation": validation,
        "raw_log_audit": raw_audit,
    }
    with _directory_lock(out_dir, exclusive=True):
        return publish(out_dir, "sft_recognizer_9638", merged, "sft_recognizer_9638_summary.json", summary)


def run_full_pipeline(
    out_dir: Path,
    *,
    stage: str = "all",
    smoke_n: int = 30,
    step1a_batch_size: int = 10,
    pass_a_batch_size: int = 12,
    pass_b_batch_size: int = 6,
    pass_c_batch_size: int = 6,
    workers: int = 6,
    launch_interval_s: float = 10.0,
    model: str = "gpt-6.2-astra",
    reasoning_effort: str = "medium",
    timeout_s: int = 300,
    max_zero_progress_retries: int = 5,
    base_backoff_s: float = 60.0,
    exp024_dir: Path = EXP024_DIR,
) -> dict[str, Any]:
    """Orchestrate smoke, Step 1a, Step 1b (Pass A/B/C), and final 9,638 merge/validation."""
    out_dir = Path(out_dir)
    if stage == "smoke":
        return run_smoke_30(
            out_dir,
            smoke_n=smoke_n,
            step1a_batch_size=step1a_batch_size,
            pass_a_batch_size=min(pass_a_batch_size, 10),
            pass_b_batch_size=pass_b_batch_size,
            pass_c_batch_size=pass_c_batch_size,
            workers=workers,
            launch_interval_s=launch_interval_s,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout_s=timeout_s,
            exp024_dir=exp024_dir,
        )

    if stage in ("step1a", "all"):
        res_1a = run_with_auto_resume(
            "step1a_6762",
            lambda: run_step1a_missing(
                out_dir,
                batch_size=step1a_batch_size,
                workers=workers,
                launch_interval_s=launch_interval_s,
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_s=timeout_s,
                exp024_dir=exp024_dir,
            ),
            lambda: _count_jsonl_ids(out_dir / DECISIONS_MISSING),
            max_zero_progress_retries=max_zero_progress_retries,
            base_backoff_s=base_backoff_s,
        )
        if stage == "step1a":
            return res_1a

    replay_6762 = out_dir / REPLAY_MISSING
    if stage in ("pass_a", "pass_b", "pass_c", "merge_6762", "all"):
        require(replay_6762.is_file(), f"Missing Step 1a replay: {replay_6762}")
        step1b_stages = ("pass_a", "pass_b", "pass_c", "merge") if stage == "all" else (
            ("merge",) if stage == "merge_6762" else (stage,)
        )
        last_res: dict[str, Any] = {}
        for sub in step1b_stages:
            if sub == "merge":
                last_res = round2_cot.run_pipeline(
                    out_dir,
                    replay_6762,
                    stage="merge",
                    workers=workers,
                    launch_interval_s=launch_interval_s,
                    pass_a_batch_size=pass_a_batch_size,
                    pass_b_batch_size=pass_b_batch_size,
                    pass_c_batch_size=pass_c_batch_size,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    timeout_s=timeout_s,
                )
            else:
                ckpt = out_dir / round2_cot.CHECKPOINTS[sub]
                sub_runner = make_resilient_codex_runner(
                    stage_label=f"step1b_{sub}", launch_interval_s=launch_interval_s,
                )
                last_res = run_with_auto_resume(
                    f"step1b_{sub}",
                    lambda s=sub, r=sub_runner: round2_cot.run_pipeline(
                        out_dir,
                        replay_6762,
                        stage=s,
                        workers=workers,
                        launch_interval_s=launch_interval_s,
                        pass_a_batch_size=pass_a_batch_size,
                        pass_b_batch_size=pass_b_batch_size,
                        pass_c_batch_size=pass_c_batch_size,
                        model=model,
                        reasoning_effort=reasoning_effort,
                        timeout_s=timeout_s,
                        runner=r,
                    ),
                    lambda p=ckpt: _count_jsonl_ids(p),
                    max_zero_progress_retries=max_zero_progress_retries,
                    base_backoff_s=base_backoff_s,
                )
        if stage != "all":
            return last_res

    return merge_and_validate_9638(
        out_dir,
        exp024_dir=exp024_dir,
        model=model,
        reasoning_effort=reasoning_effort,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--stage",
        choices=("smoke", "step1a", "pass_a", "pass_b", "pass_c", "merge_6762", "merge_9638", "all"),
        default="all",
    )
    parser.add_argument("--smoke-n", type=int, default=30)
    parser.add_argument("--step1a-batch-size", type=int, default=10)
    parser.add_argument("--pass-a-batch-size", type=int, default=12)
    parser.add_argument("--pass-b-batch-size", type=int, default=6)
    parser.add_argument("--pass-c-batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--launch-interval-s", type=float, default=10.0)
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--max-zero-progress-retries", type=int, default=5)
    parser.add_argument("--base-backoff-s", type=float, default=60.0)
    args = parser.parse_args(argv)
    report = run_full_pipeline(**vars(args))
    print(json.dumps({k: v for k, v in report.items() if k != "sample_ids"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
