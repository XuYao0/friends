"""General 3-fold / full-data trainer, OOF predictor, and evaluator for Route 2 7B Scorer.

Supports:
- `--mode dialog_only`: independent 3-fold dialog-only baseline scorer (S^{-f}_dialog).
- `--mode memory`: memory-augmented 3-fold scorer (S^{-f}) with configurable view mixing
  (default 60% full / 15% no_fast / 15% dialog_only / 10% drop_one_fast).
- `--fold 0|1|2|all|full`: run a single fold (for 3-GPU parallel execution), all 3 folds
  sequentially with automatic OOF merge, or full-data audit scorer (S^*).
- `--merge-oof`: merge separately produced `oof_preds_fold{0,1,2}.jsonl` files and compute
  full metrics, per-fold & slice metrics, confusion matrix, and 10,000-iteration
  129-episode-group cluster bootstrap 95% CIs (pure Python, works on CPU-only hosts).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gc
import json
import logging
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Literal

# Support direct script execution (`python friends/route2_grpo/training/train_scorer.py`)
_FRIENDS_ROOT = Path(__file__).resolve().parents[2]
if str(_FRIENDS_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRIENDS_ROOT))

from memory_engine.prompts import EMOTIONS
from memory_engine.store import _atomic_write, _directory_lock
from route2_grpo.models.scorer import (
    DEFAULT_LORA_TARGET_MODULES,
    DEFAULT_MAX_SEQ_LEN,
    EMOTION_TO_ID,
    HAS_TORCH,
    NUM_CLASSES,
    SCORER_TEMPLATE_VERSION,
    SCORER_TEMPLATE_VERSIONS,
    LinearHeadScorer,
    MemoryViewKind,
    ScorerLoRAConfig,
    ScorerPromptLayout,
    build_lora_scorer,
    disable_backbone_training_hooks,
    load_lora_scorer,
    render_scorer_input,
    transform_memory_view,
)
from route2_grpo.protocol.episode_manifest import (
    SCHEME_A_PATH,
    GoldLabelVault,
    episode_group,
    file_hash,
    read_json,
    require,
)
from route2_grpo.training.export_dialog_scorer_data import (
    _quantile_stats,
    iter_jsonl,
    write_jsonl_atomic,
)

if HAS_TORCH:
    import torch
else:  # pragma: no cover - CPU-only hosts without torch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

type ScorerMode = Literal["dialog_only", "memory"]

REQUIRED_OOF_FIELDS: frozenset[str] = frozenset(
    {
        "sample_id",
        "fold",
        "season",
        "episode",
        "episode_group",
        "gold_emotion",
        "pred_emotion",
        "logits",
        "log_probs",
        "gold_log_prob",
        "input_sha256",
        "token_len",
    }
)


@dataclass(frozen=True)
class MemoryViewMixConfig:
    prob_full: float = 0.60
    prob_no_fast: float = 0.15
    prob_dialog_only: float = 0.15
    prob_drop_one_fast: float = 0.10

    def __post_init__(self) -> None:
        probs = (self.prob_full, self.prob_no_fast, self.prob_dialog_only, self.prob_drop_one_fast)
        if any(not math.isfinite(p) or p < 0.0 for p in probs):
            raise ValueError(f"View mixing probabilities must be finite and nonnegative: {probs}")
        if abs(sum(probs) - 1.0) > 1e-6:
            raise ValueError(f"View mixing probabilities must sum to 1.0, got {sum(probs):.8f}")

    def sample_view(self, rng: random.Random) -> MemoryViewKind:
        u = rng.random()
        c1 = self.prob_full
        c2 = c1 + self.prob_no_fast
        c3 = c2 + self.prob_dialog_only
        if u < c1:
            return "full"
        if u < c2:
            return "no_fast"
        if u < c3:
            return "dialog_only"
        return "drop_one_fast"


class StandaloneGoldVault:
    """Fold-gated label vault matching GoldLabelVault.get_gold(..., exclude_fold=f).

    Used on standalone cloud GPU hosts where Scheme A metadata files outside the
    uploaded self-contained JSONL/vault may not be present.
    """

    def __init__(self, rows: Mapping[str, Mapping[str, Any]]) -> None:
        require(len(rows) > 0, "Gold label vault cannot be empty")
        cleaned: dict[str, dict[str, Any]] = {}
        for sid, entry in rows.items():
            require(isinstance(sid, str) and sid.strip(), f"Invalid sample_id in vault: {sid!r}")
            require(
                isinstance(entry, Mapping)
                and set(entry) == {"gold_emotion", "fold"}
                and entry["gold_emotion"] in EMOTIONS
                and type(entry["fold"]) is int
                and entry["fold"] in (0, 1, 2),
                f"Invalid vault row for {sid}: {entry!r}",
            )
            cleaned[sid] = {"gold_emotion": entry["gold_emotion"], "fold": entry["fold"]}
        self._rows = cleaned

    def get_gold(self, sample_id: str, *, exclude_fold: int | None = None) -> str:
        row = self._rows.get(sample_id)
        if row is None or row["fold"] == exclude_fold:
            raise PermissionError(f"label unavailable: {sample_id}")
        return row["gold_emotion"]

    def fold_of(self, sample_id: str) -> int:
        row = self._rows.get(sample_id)
        if row is None:
            raise KeyError(f"sample_id not in vault: {sample_id}")
        return row["fold"]

    @classmethod
    def load(cls, path: str | Path) -> StandaloneGoldVault:
        return cls(read_json(path))

    @classmethod
    def from_dataset_rows(cls, rows: Sequence[Mapping[str, Any]]) -> StandaloneGoldVault:
        mapping: dict[str, dict[str, Any]] = {}
        for row in rows:
            sid = row["sample_id"]
            require(sid not in mapping, f"Duplicate sample_id in dataset: {sid}")
            require("gold_emotion" in row and "fold" in row, f"Row missing gold_emotion/fold: {sid}")
            mapping[sid] = {"gold_emotion": row["gold_emotion"], "fold": row["fold"]}
        return cls(mapping)


def load_label_vault(
    rows: Sequence[Mapping[str, Any]],
    *,
    vault_path: str | Path | None = None,
    exclude_fold: int | None = None,
) -> GoldLabelVault | StandaloneGoldVault:
    """Load the fold-isolated label vault, preferring GoldLabelVault when Scheme A is available.

    When `exclude_fold` is set, held-out fold gold labels are NEVER accessed during validation;
    only physical denial (`PermissionError`) is verified for that fold.
    """
    vault: GoldLabelVault | StandaloneGoldVault
    if vault_path is not None:
        vp = Path(vault_path)
        if not vp.is_file():
            raise FileNotFoundError(vp)
        if SCHEME_A_PATH.is_file():
            vault = GoldLabelVault.load(vp)
        else:
            logger.info("SCHEME_A_PATH unavailable on this host; loading StandaloneGoldVault from %s", vp)
            vault = StandaloneGoldVault.load(vp)
    else:
        vault = StandaloneGoldVault.from_dataset_rows(rows)

    # Cross-check dataset fold alignment against the vault without peeking at exclude_fold labels.
    for row in rows:
        sid = row["sample_id"]
        fold = row["fold"]
        require(type(fold) is int and fold in (0, 1, 2), f"Invalid fold {fold!r} for {sid}")
        try:
            vault.get_gold(sid, exclude_fold=fold)
        except PermissionError:
            pass
        else:
            raise ValueError(f"Vault fold mismatch for {sid}: dataset fold={fold}")
        if exclude_fold is not None and fold == exclude_fold:
            continue
        expected_gold = vault.get_gold(sid, exclude_fold=exclude_fold)
        if "gold_emotion" in row and row["gold_emotion"] is not None:
            require(
                row["gold_emotion"] == expected_gold,
                f"Dataset gold_emotion mismatch against vault for {sid}",
            )
    return vault


def normalize_dataset_row(raw: Mapping[str, Any], *, mode: ScorerMode) -> dict[str, Any]:
    """Normalize either exported dialog-only rows or Step 1a replayed memory rows."""
    sid = raw.get("sample_id")
    require(isinstance(sid, str) and sid.strip(), f"Invalid sample_id: {sid!r}")
    fold = raw.get("fold")
    require(type(fold) is int and fold in (0, 1, 2), f"Invalid fold for {sid}: {fold!r}")
    season = raw.get("season")
    episode = raw.get("episode")
    require(
        type(season) is int and type(episode) is int and season >= 1 and episode >= 1,
        f"Invalid season/episode for {sid}: ({season!r}, {episode!r})",
    )
    ep_grp = raw.get("episode_group") or episode_group(season, episode)
    require(isinstance(ep_grp, str) and ep_grp.strip(), f"Invalid episode_group for {sid}")

    local_dialogue = raw.get("local_dialogue")
    target = raw.get("target")
    tool_output = raw.get("tool_output")
    if (local_dialogue is None or target is None) and isinstance(raw.get("round2_user_payload"), str):
        parsed_payload = json.loads(raw["round2_user_payload"])
        local_dialogue = parsed_payload.get("local_dialogue")
        target = parsed_payload.get("target")
        if tool_output is None:
            tool_output = parsed_payload.get("tool_output")

    require(isinstance(local_dialogue, list), f"Missing local_dialogue list for {sid}")
    require(isinstance(target, Mapping), f"Missing target dict for {sid}")
    if mode == "dialog_only":
        tool_output = None
    elif tool_output is not None:
        require(isinstance(tool_output, str), f"tool_output must be str or None for {sid}")

    normalized: dict[str, Any] = {
        "sample_id": sid,
        "fold": fold,
        "season": season,
        "episode": episode,
        "episode_group": ep_grp,
        "local_dialogue": [
            {"speaker": str(turn["speaker"]), "text": str(turn["text"])} for turn in local_dialogue
        ],
        "target": {"speaker": str(target["speaker"]), "text": str(target["text"])},
        "tool_output": tool_output,
    }
    if "gold_emotion" in raw and raw["gold_emotion"] is not None:
        require(raw["gold_emotion"] in EMOTIONS, f"Unknown gold_emotion for {sid}")
        normalized["gold_emotion"] = raw["gold_emotion"]
    if "exp014_needs_long_history" in raw and raw["exp014_needs_long_history"] is not None:
        require(
            type(raw["exp014_needs_long_history"]) is bool,
            f"exp014_needs_long_history must be bool for {sid}",
        )
        normalized["exp014_needs_long_history"] = raw["exp014_needs_long_history"]
    if isinstance(raw.get("protocol_sha256"), str) and raw["protocol_sha256"].strip():
        normalized["protocol_sha256"] = raw["protocol_sha256"]
    return normalized


def load_scorer_dataset(data_path: str | Path, *, mode: ScorerMode) -> list[dict[str, Any]]:
    """Read and validate JSONL scorer dataset line-by-line (safe against \\x85)."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in iter_jsonl(data_path):
        row = normalize_dataset_row(raw, mode=mode)
        sid = row["sample_id"]
        require(sid not in seen, f"Duplicate sample_id in dataset: {sid}")
        seen.add(sid)
        rows.append(row)
    require(len(rows) > 0, f"Dataset is empty: {data_path}")
    return rows


def resolve_protocol_sha256(
    rows: Sequence[Mapping[str, Any]],
    *,
    data_path: str | Path | None = None,
    explicit_protocol_sha256: str | None = None,
) -> str:
    """Resolve and verify a consistent protocol_sha256 from CLI, rows, or sibling summary JSON."""
    row_hashes = {
        r["protocol_sha256"]
        for r in rows
        if isinstance(r.get("protocol_sha256"), str) and r["protocol_sha256"].strip()
    }
    require(len(row_hashes) <= 1, f"Conflicting protocol_sha256 values inside dataset: {row_hashes}")
    inferred = next(iter(row_hashes)) if row_hashes else None

    if inferred is None and data_path is not None:
        dp = Path(data_path)
        summary_candidate = dp.with_name(f"{dp.stem}_summary.json")
        if summary_candidate.is_file():
            summary_obj = read_json(summary_candidate)
            if isinstance(summary_obj.get("protocol_sha256"), str):
                inferred = summary_obj["protocol_sha256"]

    if explicit_protocol_sha256 is not None:
        if inferred is not None and inferred != explicit_protocol_sha256:
            raise ValueError(
                f"Explicit --protocol-sha256 ({explicit_protocol_sha256}) disagrees with dataset ({inferred})"
            )
        return explicit_protocol_sha256
    if inferred is None:
        raise ValueError(
            "Unable to determine protocol_sha256 from dataset or sibling summary; pass --protocol-sha256"
        )
    return inferred


def prepare_fold_split(
    rows: Sequence[Mapping[str, Any]],
    vault: GoldLabelVault | StandaloneGoldVault,
    *,
    fold: int | Literal["full"],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into training and held-out sets while enforcing exclude_fold=f label isolation.

    Held-out fold gold labels are NEVER read here; they are only fetched after model
    inference finishes when writing `oof_preds_fold{f}.jsonl`.

    Returns:
        train_items: rows with gold_emotion stripped and integer `label_id` fetched ONLY
            via `vault.get_gold(sid, exclude_fold=fold)`.
        eval_items: held-out rows with gold_emotion completely stripped (empty for fold='full').
    """
    require(fold in (0, 1, 2, "full"), f"Unsupported fold: {fold!r}")
    train_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    exclude_fold: int | None = None if fold == "full" else int(fold)

    for row in rows:
        sid = row["sample_id"]
        sanitized = {k: v for k, v in row.items() if k != "gold_emotion"}
        if exclude_fold is not None and row["fold"] == exclude_fold:
            # Assert physical label isolation for every held-out sample without reading its label.
            try:
                vault.get_gold(sid, exclude_fold=exclude_fold)
            except PermissionError:
                pass
            else:  # pragma: no cover - defensive assertion
                raise AssertionError(
                    f"Fold isolation breach: {sid} accessible with exclude_fold={exclude_fold}"
                )
            eval_items.append(sanitized)
        else:
            gold_emotion = vault.get_gold(sid, exclude_fold=exclude_fold)
            sanitized["label_id"] = EMOTION_TO_ID[gold_emotion]
            train_items.append(sanitized)

    require(len(train_items) > 0, f"Empty training split for fold={fold}")
    if exclude_fold is not None:
        require(len(eval_items) > 0, f"Empty held-out split for fold={fold}")
        require(
            all(item["fold"] != exclude_fold for item in train_items),
            f"Held-out fold {exclude_fold} leaked into train_items",
        )
        require(
            all(item["fold"] == exclude_fold for item in eval_items),
            f"Non-held-out fold leaked into eval_items",
        )
    return train_items, eval_items


def build_length_bucket_batches(
    lengths: Sequence[int],
    batch_size: int,
    *,
    bucket_size_mult: int = 32,
    seed: int = 42,
    epoch: int = 0,
    shuffle: bool = True,
) -> list[list[int]]:
    """Deterministic length-bucketed batch indices covering 0..len(lengths)-1 exactly once."""
    require(batch_size >= 1, "batch_size must be >= 1")
    require(bucket_size_mult >= 1, "bucket_size_mult must be >= 1")
    n = len(lengths)
    if n == 0:
        return []

    if not shuffle:
        ordered = sorted(range(n), key=lambda i: (-lengths[i], i))
        return [ordered[i : i + batch_size] for i in range(0, n, batch_size)]

    rng = random.Random(seed + epoch * 100003)
    indices = list(range(n))
    rng.shuffle(indices)

    mega_size = batch_size * bucket_size_mult
    batches: list[list[int]] = []
    for start in range(0, n, mega_size):
        mega = indices[start : start + mega_size]
        mega.sort(key=lambda i: (-lengths[i], i))
        for b_start in range(0, len(mega), batch_size):
            batches.append(mega[b_start : b_start + batch_size])
    rng.shuffle(batches)
    return batches


def validate_oof_row(row: Mapping[str, Any]) -> None:
    """Strict structural and numerical validation for an OOF prediction row."""
    missing = REQUIRED_OOF_FIELDS - set(row.keys())
    require(not missing, f"OOF row missing required fields: {sorted(missing)}")
    sid = row["sample_id"]
    require(isinstance(sid, str) and sid.strip(), f"Invalid OOF sample_id: {sid!r}")
    require(type(row["fold"]) is int and row["fold"] in (0, 1, 2), f"Invalid OOF fold for {sid}")
    require(type(row["season"]) is int and type(row["episode"]) is int, f"Invalid season/episode for {sid}")
    require(isinstance(row["episode_group"], str) and row["episode_group"].strip(), f"Invalid episode_group for {sid}")
    require(row["gold_emotion"] in EMOTIONS, f"Invalid gold_emotion for {sid}: {row['gold_emotion']!r}")
    require(row["pred_emotion"] in EMOTIONS, f"Invalid pred_emotion for {sid}: {row['pred_emotion']!r}")

    logits = row["logits"]
    log_probs = row["log_probs"]
    require(
        isinstance(logits, list)
        and len(logits) == NUM_CLASSES
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in logits),
        f"Invalid logits vector for {sid}",
    )
    require(
        isinstance(log_probs, list)
        and len(log_probs) == NUM_CLASSES
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in log_probs),
        f"Invalid log_probs vector for {sid}",
    )
    prob_sum = sum(math.exp(float(lp)) for lp in log_probs)
    require(abs(prob_sum - 1.0) <= 1e-3, f"log_probs do not normalize to 1.0 for {sid} (sum={prob_sum})")

    max_logit = max(logits)
    pred_id = EMOTION_TO_ID[row["pred_emotion"]]
    require(
        abs(logits[pred_id] - max_logit) <= 1e-6,
        f"pred_emotion={row['pred_emotion']} does not match argmax(logits) for {sid}",
    )

    gold_id = EMOTION_TO_ID[row["gold_emotion"]]
    gold_lp = row["gold_log_prob"]
    require(
        isinstance(gold_lp, (int, float))
        and not isinstance(gold_lp, bool)
        and math.isfinite(gold_lp)
        and abs(float(gold_lp) - float(log_probs[gold_id])) <= 1e-4,
        f"gold_log_prob mismatch for {sid}",
    )

    sha = row["input_sha256"]
    require(isinstance(sha, str) and len(sha) == 64, f"Invalid input_sha256 for {sid}")
    token_len = row["token_len"]
    require(type(token_len) is int and token_len > 0, f"Invalid token_len for {sid}: {token_len!r}")
    if "exp014_needs_long_history" in row and row["exp014_needs_long_history"] is not None:
        require(
            type(row["exp014_needs_long_history"]) is bool,
            f"Invalid exp014_needs_long_history for {sid}",
        )


def compute_classification_and_nll_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute W-F1, M-F1, Acc, mean NLL, 7-class P/R/F1, and 7x7 confusion matrix."""
    n = len(rows)
    matrix = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    support = [0] * NUM_CLASSES
    predicted = [0] * NUM_CLASSES
    tp = [0] * NUM_CLASSES
    class_nll_sum = [0.0] * NUM_CLASSES
    total_nll = 0.0
    correct = 0

    for row in rows:
        g = EMOTION_TO_ID[row["gold_emotion"]]
        p = EMOTION_TO_ID[row["pred_emotion"]]
        nll = -float(row["gold_log_prob"])
        matrix[g][p] += 1
        support[g] += 1
        predicted[p] += 1
        class_nll_sum[g] += nll
        total_nll += nll
        if g == p:
            tp[g] += 1
            correct += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    weighted_f1_num = 0.0
    for idx, emotion in enumerate(EMOTIONS):
        prec = tp[idx] / predicted[idx] if predicted[idx] > 0 else 0.0
        rec = tp[idx] / support[idx] if support[idx] > 0 else 0.0
        denom = support[idx] + predicted[idx]
        f1 = (2.0 * tp[idx] / denom) if denom > 0 else 0.0
        f1_values.append(f1)
        weighted_f1_num += f1 * support[idx]
        per_class[emotion] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support[idx],
            "predicted": predicted[idx],
            "tp": tp[idx],
            "mean_nll": (class_nll_sum[idx] / support[idx]) if support[idx] > 0 else None,
        }

    return {
        "count": n,
        "accuracy": (correct / n) if n > 0 else 0.0,
        "weighted_f1": (weighted_f1_num / n) if n > 0 else 0.0,
        "macro_f1": sum(f1_values) / NUM_CLASSES,
        "mean_nll": (total_nll / n) if n > 0 else None,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(EMOTIONS),
            "matrix": matrix,
        },
    }


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _summarize_bootstrap_samples(point: float, samples: Sequence[float]) -> dict[str, float]:
    ordered = sorted(samples)
    n = len(ordered)
    mean = sum(ordered) / n
    var = sum((x - mean) ** 2 for x in ordered) / max(1, n - 1)
    return {
        "point_estimate": float(point),
        "bootstrap_mean": float(mean),
        "bootstrap_std": float(math.sqrt(var)),
        "ci_95_low": _linear_quantile(ordered, 0.025),
        "ci_95_high": _linear_quantile(ordered, 0.975),
    }


def _episode_group_stats(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[
    list[str],
    list[int],
    list[int],
    list[float],
    list[tuple[int, ...]],
    list[tuple[int, ...]],
    list[tuple[int, ...]],
    dict[str, tuple[list[int], list[int], list[float]]],
]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["episode_group"]].append(row)
    keys = sorted(grouped.keys())
    has_014 = all("exp014_needs_long_history" in r and r["exp014_needs_long_history"] is not None for r in rows)

    n_g: list[int] = []
    corr_g: list[int] = []
    nll_g: list[float] = []
    tp_g: list[tuple[int, ...]] = []
    sup_g: list[tuple[int, ...]] = []
    prd_g: list[tuple[int, ...]] = []

    slice_names = ["gold_neutral", "gold_non_neutral"]
    if has_014:
        slice_names.extend(["exp014_positive", "exp014_negative"])
    slice_stats: dict[str, tuple[list[int], list[int], list[float]]] = {
        name: ([], [], []) for name in slice_names
    }

    for key in keys:
        g_rows = grouped[key]
        tp = [0] * NUM_CLASSES
        sup = [0] * NUM_CLASSES
        prd = [0] * NUM_CLASSES
        corr = 0
        nll_sum = 0.0
        s_n = {name: 0 for name in slice_names}
        s_c = {name: 0 for name in slice_names}
        s_l = {name: 0.0 for name in slice_names}

        for r in g_rows:
            g = EMOTION_TO_ID[r["gold_emotion"]]
            p = EMOTION_TO_ID[r["pred_emotion"]]
            nll = -float(r["gold_log_prob"])
            sup[g] += 1
            prd[p] += 1
            nll_sum += nll
            is_ok = int(g == p)
            if is_ok:
                tp[g] += 1
                corr += 1

            neu_key = "gold_neutral" if g == 0 else "gold_non_neutral"
            s_n[neu_key] += 1
            s_c[neu_key] += is_ok
            s_l[neu_key] += nll
            if has_014:
                f_key = "exp014_positive" if r["exp014_needs_long_history"] else "exp014_negative"
                s_n[f_key] += 1
                s_c[f_key] += is_ok
                s_l[f_key] += nll

        n_g.append(len(g_rows))
        corr_g.append(corr)
        nll_g.append(nll_sum)
        tp_g.append(tuple(tp))
        sup_g.append(tuple(sup))
        prd_g.append(tuple(prd))
        for name in slice_names:
            slice_stats[name][0].append(s_n[name])
            slice_stats[name][1].append(s_c[name])
            slice_stats[name][2].append(s_l[name])

    return keys, n_g, corr_g, nll_g, tp_g, sup_g, prd_g, slice_stats


def _metrics_from_group_picks(
    picks: Sequence[int],
    n_g: Sequence[int],
    corr_g: Sequence[int],
    nll_g: Sequence[float],
    tp_g: Sequence[tuple[int, ...]],
    sup_g: Sequence[tuple[int, ...]],
    prd_g: Sequence[tuple[int, ...]],
) -> tuple[float, float, float, float]:
    tn = 0
    tc = 0
    tnll = 0.0
    tp0 = tp1 = tp2 = tp3 = tp4 = tp5 = tp6 = 0
    s0 = s1 = s2 = s3 = s4 = s5 = s6 = 0
    p0 = p1 = p2 = p3 = p4 = p5 = p6 = 0
    for idx in picks:
        tn += n_g[idx]
        tc += corr_g[idx]
        tnll += nll_g[idx]
        t = tp_g[idx]
        s = sup_g[idx]
        p = prd_g[idx]
        tp0 += t[0]
        tp1 += t[1]
        tp2 += t[2]
        tp3 += t[3]
        tp4 += t[4]
        tp5 += t[5]
        tp6 += t[6]
        s0 += s[0]
        s1 += s[1]
        s2 += s[2]
        s3 += s[3]
        s4 += s[4]
        s5 += s[5]
        s6 += s[6]
        p0 += p[0]
        p1 += p[1]
        p2 += p[2]
        p3 += p[3]
        p4 += p[4]
        p5 += p[5]
        p6 += p[6]

    d0 = s0 + p0
    f0 = (2.0 * tp0 / d0) if d0 else 0.0
    d1 = s1 + p1
    f1 = (2.0 * tp1 / d1) if d1 else 0.0
    d2 = s2 + p2
    f2 = (2.0 * tp2 / d2) if d2 else 0.0
    d3 = s3 + p3
    f3 = (2.0 * tp3 / d3) if d3 else 0.0
    d4 = s4 + p4
    f4 = (2.0 * tp4 / d4) if d4 else 0.0
    d5 = s5 + p5
    f5 = (2.0 * tp5 / d5) if d5 else 0.0
    d6 = s6 + p6
    f6 = (2.0 * tp6 / d6) if d6 else 0.0

    wf1 = (f0 * s0 + f1 * s1 + f2 * s2 + f3 * s3 + f4 * s4 + f5 * s5 + f6 * s6) / tn
    mf1 = (f0 + f1 + f2 + f3 + f4 + f5 + f6) / 7.0
    acc = tc / tn
    mean_nll = tnll / tn
    return wf1, mf1, acc, mean_nll


def episode_cluster_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    num_iters: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster bootstrap over sorted episode_groups (129 groups on train_all)."""
    require(len(rows) > 0, "Cannot bootstrap empty rows")
    require(num_iters >= 1, "num_iters must be positive")
    keys, n_g, corr_g, nll_g, tp_g, sup_g, prd_g, slice_stats = _episode_group_stats(rows)
    num_groups = len(keys)
    all_idx = list(range(num_groups))
    point_wf1, point_mf1, point_acc, point_nll = _metrics_from_group_picks(
        all_idx, n_g, corr_g, nll_g, tp_g, sup_g, prd_g
    )

    rng = random.Random(seed)
    wf1_s: list[float] = []
    mf1_s: list[float] = []
    acc_s: list[float] = []
    nll_s: list[float] = []
    slice_acc_s: dict[str, list[float]] = {name: [] for name in slice_stats}
    slice_nll_s: dict[str, list[float]] = {name: [] for name in slice_stats}

    group_range = range(num_groups)
    for _ in range(num_iters):
        picks = rng.choices(group_range, k=num_groups)
        wf1, mf1, acc, mean_nll = _metrics_from_group_picks(
            picks, n_g, corr_g, nll_g, tp_g, sup_g, prd_g
        )
        wf1_s.append(wf1)
        mf1_s.append(mf1)
        acc_s.append(acc)
        nll_s.append(mean_nll)
        for name, (sn_arr, sc_arr, sl_arr) in slice_stats.items():
            sn = 0
            sc = 0
            sl = 0.0
            for idx in picks:
                sn += sn_arr[idx]
                sc += sc_arr[idx]
                sl += sl_arr[idx]
            if sn > 0:
                slice_acc_s[name].append(sc / sn)
                slice_nll_s[name].append(sl / sn)

    slice_summary: dict[str, dict[str, Any]] = {}
    for name, (sn_arr, sc_arr, sl_arr) in slice_stats.items():
        tot_n = sum(sn_arr)
        if tot_n > 0 and slice_acc_s[name]:
            slice_summary[name] = {
                "count": tot_n,
                "accuracy": _summarize_bootstrap_samples(sum(sc_arr) / tot_n, slice_acc_s[name]),
                "mean_nll": _summarize_bootstrap_samples(sum(sl_arr) / tot_n, slice_nll_s[name]),
            }

    return {
        "num_episode_groups": num_groups,
        "num_iters": num_iters,
        "seed": seed,
        "ci_level": 0.95,
        "metrics": {
            "weighted_f1": _summarize_bootstrap_samples(point_wf1, wf1_s),
            "macro_f1": _summarize_bootstrap_samples(point_mf1, mf1_s),
            "accuracy": _summarize_bootstrap_samples(point_acc, acc_s),
            "mean_nll": _summarize_bootstrap_samples(point_nll, nll_s),
        },
        "slice_metrics": slice_summary,
    }


def paired_episode_bootstrap(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    num_iters: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired episode-group cluster bootstrap for delta = metric(A) - metric(B).

    Directly supports Step 4.4 fair gate D_fair = mean(log p_A - log p_B)
    (= -(NLL_A - NLL_B)) across the same 129 episode_groups.
    """
    require(len(rows_a) > 0 and len(rows_a) == len(rows_b), "Paired inputs must be non-empty and equal length")
    require(num_iters >= 1, "num_iters must be positive")
    map_a = {r["sample_id"]: r for r in rows_a}
    map_b = {r["sample_id"]: r for r in rows_b}
    require(len(map_a) == len(rows_a) and set(map_a) == set(map_b), "Paired sample_id sets must match")

    ordered_ids = sorted(map_a.keys())
    aligned_a: list[Mapping[str, Any]] = []
    aligned_b: list[Mapping[str, Any]] = []
    for sid in ordered_ids:
        ra, rb = map_a[sid], map_b[sid]
        require(
            ra["episode_group"] == rb["episode_group"] and ra["gold_emotion"] == rb["gold_emotion"],
            f"Paired metadata mismatch for {sid}",
        )
        aligned_a.append(ra)
        aligned_b.append(rb)

    keys_a, na, ca, la, tpa, supa, prda, _ = _episode_group_stats(aligned_a)
    keys_b, nb, cb, lb, tpb, supb, prdb, _ = _episode_group_stats(aligned_b)
    require(keys_a == keys_b, "Episode group alignment mismatch")

    num_groups = len(keys_a)
    all_idx = list(range(num_groups))
    pa = _metrics_from_group_picks(all_idx, na, ca, la, tpa, supa, prda)
    pb = _metrics_from_group_picks(all_idx, nb, cb, lb, tpb, supb, prdb)

    rng = random.Random(seed)
    diffs: dict[str, list[float]] = {
        "weighted_f1": [],
        "macro_f1": [],
        "accuracy": [],
        "mean_nll": [],
        "mean_gold_log_prob": [],
    }
    group_range = range(num_groups)
    for _ in range(num_iters):
        picks = rng.choices(group_range, k=num_groups)
        ma = _metrics_from_group_picks(picks, na, ca, la, tpa, supa, prda)
        mb = _metrics_from_group_picks(picks, nb, cb, lb, tpb, supb, prdb)
        diffs["weighted_f1"].append(ma[0] - mb[0])
        diffs["macro_f1"].append(ma[1] - mb[1])
        diffs["accuracy"].append(ma[2] - mb[2])
        diffs["mean_nll"].append(ma[3] - mb[3])
        diffs["mean_gold_log_prob"].append((-ma[3]) - (-mb[3]))

    points = {
        "weighted_f1": pa[0] - pb[0],
        "macro_f1": pa[1] - pb[1],
        "accuracy": pa[2] - pb[2],
        "mean_nll": pa[3] - pb[3],
        "mean_gold_log_prob": (-pa[3]) - (-pb[3]),
    }

    report: dict[str, dict[str, float]] = {}
    for metric_name, vals in diffs.items():
        base = _summarize_bootstrap_samples(points[metric_name], vals)
        p_le_0 = sum(1 for v in vals if v <= 0.0) / num_iters
        p_ge_0 = sum(1 for v in vals if v >= 0.0) / num_iters
        base["prob_gt_zero"] = sum(1 for v in vals if v > 0.0) / num_iters
        base["two_sided_p_value"] = min(1.0, 2.0 * min(p_le_0, p_ge_0))
        report[metric_name] = base

    return {
        "num_samples": len(ordered_ids),
        "num_episode_groups": num_groups,
        "num_iters": num_iters,
        "seed": seed,
        "ci_level": 0.95,
        "deltas_a_minus_b": report,
    }


def build_oof_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: ScorerMode,
    merged_file: str,
    merged_sha256: str,
    protocol_sha256: str | None = None,
    bootstrap_iters: int = 10000,
    bootstrap_seed: int = 42,
    prompt_layout: ScorerPromptLayout = "legacy",
) -> dict[str, Any]:
    """Build complete OOF evaluation report (overall, per-fold, slices, confusion matrix, bootstrap)."""
    overall = compute_classification_and_nll_metrics(rows)
    by_fold: dict[str, Any] = {}
    for f in (0, 1, 2):
        fold_rows = [r for r in rows if r["fold"] == f]
        if fold_rows:
            by_fold[str(f)] = compute_classification_and_nll_metrics(fold_rows)

    slices: dict[str, Any] = {
        "gold_neutral": compute_classification_and_nll_metrics(
            [r for r in rows if r["gold_emotion"] == "neutral"]
        ),
        "gold_non_neutral": compute_classification_and_nll_metrics(
            [r for r in rows if r["gold_emotion"] != "neutral"]
        ),
    }
    has_014 = all("exp014_needs_long_history" in r and r["exp014_needs_long_history"] is not None for r in rows)
    if has_014:
        slices["exp014_positive"] = compute_classification_and_nll_metrics(
            [r for r in rows if r["exp014_needs_long_history"] is True]
        )
        slices["exp014_negative"] = compute_classification_and_nll_metrics(
            [r for r in rows if r["exp014_needs_long_history"] is False]
        )
        slices["exp014_positive_neutral"] = compute_classification_and_nll_metrics(
            [r for r in rows if r["exp014_needs_long_history"] is True and r["gold_emotion"] == "neutral"]
        )
        slices["exp014_positive_non_neutral"] = compute_classification_and_nll_metrics(
            [r for r in rows if r["exp014_needs_long_history"] is True and r["gold_emotion"] != "neutral"]
        )

    bootstrap = episode_cluster_bootstrap(
        rows, num_iters=bootstrap_iters, seed=bootstrap_seed
    )
    token_lens = [int(r["token_len"]) for r in rows]

    return {
        "mode": mode,
        "template_version": SCORER_TEMPLATE_VERSIONS[prompt_layout],
        "prompt_layout": prompt_layout,
        "protocol_sha256": protocol_sha256,
        "merged_oof_file": merged_file,
        "merged_oof_sha256": merged_sha256,
        "total_samples": len(rows),
        "num_episode_groups": bootstrap["num_episode_groups"],
        "emotions_order": list(EMOTIONS),
        "overall": overall,
        "by_fold": by_fold,
        "slices": slices,
        "episode_bootstrap": bootstrap,
        "token_len_stats": _quantile_stats(token_lens),
    }


def merge_oof_predictions(
    oof_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    mode: ScorerMode = "dialog_only",
    data_path: str | Path | None = None,
    expected_total: int | None = 9638,
    bootstrap_iters: int = 10000,
    bootstrap_seed: int = 42,
    protocol_sha256: str | None = None,
    prompt_layout: ScorerPromptLayout = "legacy",
) -> dict[str, Any]:
    """Merge per-fold OOF JSONL files, assert full zero-duplicate coverage, and write summary."""
    require(len(oof_paths) == 3, f"Expected 3 fold OOF files, got {len(oof_paths)}")
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    dataset_order: dict[str, int] = {}
    dataset_folds: dict[str, int] = {}
    dataset_014: dict[str, bool] = {}
    resolved_protocol = protocol_sha256
    if data_path is not None:
        dataset_rows = load_scorer_dataset(data_path, mode=mode)
        for idx, r in enumerate(dataset_rows):
            sid = r["sample_id"]
            dataset_order[sid] = idx
            dataset_folds[sid] = r["fold"]
            if "exp014_needs_long_history" in r:
                dataset_014[sid] = r["exp014_needs_long_history"]
        if resolved_protocol is None:
            try:
                resolved_protocol = resolve_protocol_sha256(dataset_rows, data_path=data_path)
            except ValueError:
                resolved_protocol = None

    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_folds: set[int] = set()

    for path in oof_paths:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing fold OOF file: {p}")
        file_folds: set[int] = set()
        for row in iter_jsonl(p):
            validate_oof_row(row)
            sid = row["sample_id"]
            require(sid not in seen_ids, f"Duplicate sample_id across OOF files: {sid}")
            seen_ids.add(sid)
            file_folds.add(row["fold"])
            if dataset_folds:
                require(sid in dataset_folds, f"Unexpected sample_id not in dataset: {sid}")
                require(
                    dataset_folds[sid] == row["fold"],
                    f"Fold mismatch for {sid}: OOF={row['fold']} vs dataset={dataset_folds[sid]}",
                )
            if "exp014_needs_long_history" not in row and sid in dataset_014:
                row = {**row, "exp014_needs_long_history": dataset_014[sid]}
            merged.append(row)
        require(len(file_folds) == 1, f"Expected exactly 1 fold in {p}, found {sorted(file_folds)}")
        seen_folds.update(file_folds)

    require(seen_folds == {0, 1, 2}, f"Merged OOF must cover folds {{0, 1, 2}}, got {sorted(seen_folds)}")
    if dataset_folds:
        missing_ids = set(dataset_folds) - seen_ids
        require(not missing_ids, f"Missing {len(missing_ids)} samples from merged OOF")
    if expected_total is not None and expected_total > 0:
        require(
            len(merged) == expected_total,
            f"Expected {expected_total} total OOF rows, got {len(merged)}",
        )

    if dataset_order:
        merged.sort(key=lambda r: dataset_order[r["sample_id"]])
    else:
        merged.sort(key=lambda r: (r["fold"], r["season"], r["episode"], r["sample_id"]))

    mode_tag = "dialog" if mode == "dialog_only" else "memory"
    stem = f"oof_{mode_tag}_{len(merged)}"
    merged_path = out_root / f"{stem}.jsonl"
    summary_path = out_root / f"{stem}_summary.json"

    with _directory_lock(out_root, exclusive=True):
        written = write_jsonl_atomic(merged_path, merged)
        require(written == len(merged), f"Merged OOF write mismatch: {written} vs {len(merged)}")
        merged_sha = file_hash(merged_path)
        summary = build_oof_summary(
            merged,
            mode=mode,
            merged_file=merged_path.name,
            merged_sha256=merged_sha,
            protocol_sha256=resolved_protocol,
            bootstrap_iters=bootstrap_iters,
            bootstrap_seed=bootstrap_seed,
            prompt_layout=prompt_layout,
        )
        _atomic_write(summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# GPU Training & Inference Helpers (require torch / transformers / peft)
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np  # type: ignore[import-not-found]

        np.random.seed(seed)
    except ImportError:
        pass
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # Keep IEEE FP32 precision in the 7-class linear head (backbone is BF16).
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False


def build_optimizer_param_groups(
    model: LinearHeadScorer,
    *,
    lora_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with separate LoRA and linear-head learning rates."""
    lora_decay: list[Any] = []
    lora_no_decay: list[Any] = []
    head_decay: list[Any] = []
    head_no_decay: list[Any] = []

    head_param_ids = {id(p) for p in model.classifier.parameters()}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower()
        if id(param) in head_param_ids:
            (head_no_decay if is_no_decay else head_decay).append(param)
        else:
            (lora_no_decay if is_no_decay else lora_decay).append(param)

    groups: list[dict[str, Any]] = []
    if lora_decay:
        groups.append({"params": lora_decay, "lr": lora_lr, "weight_decay": weight_decay, "group_name": "lora_decay"})
    if lora_no_decay:
        groups.append({"params": lora_no_decay, "lr": lora_lr, "weight_decay": 0.0, "group_name": "lora_no_decay"})
    if head_decay:
        groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "head_decay"})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0, "group_name": "head_no_decay"})

    require(len(groups) > 0, "No trainable parameters found in scorer model")
    return groups


def build_lr_scheduler(
    optimizer: Any,
    *,
    total_steps: int,
    warmup_ratio: float,
    scheduler_type: Literal["cosine", "linear", "constant"] = "cosine",
) -> Any:
    require(HAS_TORCH, "PyTorch is required for build_lr_scheduler")
    require(total_steps >= 1, "total_steps must be >= 1")
    require(0.0 <= warmup_ratio < 1.0, "warmup_ratio must be in [0, 1)")
    warmup_steps = int(round(total_steps * warmup_ratio))
    warmup_steps = min(warmup_steps, max(0, total_steps - 1))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        if scheduler_type == "constant":
            return 1.0
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(denom)))
        if scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _collate_right_padded(
    items: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
    include_labels: bool,
) -> dict[str, Any]:
    max_len = max(len(item["input_ids"]) for item in items)
    batch_size = len(items)
    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for row_idx, item in enumerate(items):
        ids = item["input_ids"]
        seq_len = len(ids)
        input_ids[row_idx, :seq_len] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_idx, :seq_len] = 1
    batch: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
    if include_labels:
        batch["labels"] = torch.tensor([int(item["label_id"]) for item in items], dtype=torch.long)
    return batch


def _tokenize_items(
    items: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    mode: ScorerMode,
    max_seq_len: int,
    view_mix: MemoryViewMixConfig | None = None,
    rng: random.Random | None = None,
    prompt_layout: ScorerPromptLayout = "legacy",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tokenized: list[dict[str, Any]] = []
    truncated_count = 0
    view_counts: Counter[str] = Counter()

    for item in items:
        if mode == "dialog_only":
            tool_out = None
            view: Literal["dialog_only", "with_memory"] = "dialog_only"
            view_counts["dialog_only"] += 1
        else:
            raw_tool = item.get("tool_output")
            if view_mix is not None and rng is not None:
                sampled_kind = view_mix.sample_view(rng)
                tool_out = transform_memory_view(raw_tool, sampled_kind, rng=rng)
                view_counts[sampled_kind] += 1
            else:
                tool_out = raw_tool
                view_counts["full" if raw_tool else "dialog_only"] += 1
            view = "with_memory" if tool_out else "dialog_only"

        rendered = render_scorer_input(
            item["local_dialogue"],
            item["target"],
            tool_output=tool_out,
            view=view,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            prompt_layout=prompt_layout,
        )
        input_ids = tokenizer.encode(rendered.text, add_special_tokens=False)
        require(0 < len(input_ids) <= max_seq_len, f"Tokenized length out of bounds: {len(input_ids)}")
        if rendered.truncated:
            truncated_count += 1

        entry = {
            **item,
            "input_ids": input_ids,
            "token_len": len(input_ids),
            "input_sha256": rendered.input_sha256,
            "truncated": rendered.truncated,
        }
        tokenized.append(entry)

    stats = {
        "count": len(tokenized),
        "truncated_count": truncated_count,
        "view_counts": dict(view_counts),
        "token_len_stats": _quantile_stats([x["token_len"] for x in tokenized]),
    }
    return tokenized, stats


def _cleanup_gpu() -> None:
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_and_eval_fold(
    rows: Sequence[Mapping[str, Any]],
    vault: GoldLabelVault | StandaloneGoldVault,
    *,
    fold: int | Literal["full"],
    out_dir: Path,
    mode: ScorerMode,
    protocol_sha256: str,
    model_name_or_path: str,
    lora_config: ScorerLoRAConfig,
    lora_lr: float = 5e-5,
    head_lr: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.05,
    lr_scheduler_type: Literal["cosine", "linear", "constant"] = "cosine",
    epochs: int = 1,
    micro_batch_size: int = 1,
    eval_batch_size: int = 8,
    effective_batch_size: int = 16,
    max_grad_norm: float = 1.0,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    bucket_size_mult: int = 32,
    attn_implementation: str = "auto",
    torch_dtype: str = "bfloat16",
    gradient_checkpointing: bool = True,
    verify_reload: bool = True,
    seed: int = 42,
    log_steps: int = 20,
    view_mix: MemoryViewMixConfig = MemoryViewMixConfig(),
    prompt_layout: ScorerPromptLayout = "legacy",
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Train one fold (or full dataset), save checkpoint, and run deterministic OOF inference."""
    require(HAS_TORCH, "PyTorch is required to run GPU training")
    require(effective_batch_size >= micro_batch_size, "effective_batch_size must be >= micro_batch_size")
    require(
        effective_batch_size % micro_batch_size == 0,
        f"effective_batch_size ({effective_batch_size}) must be divisible by micro_batch_size ({micro_batch_size})",
    )
    require(epochs >= 1 and micro_batch_size >= 1 and eval_batch_size >= 1, "Invalid batch/epoch settings")

    grad_accum_steps = effective_batch_size // micro_batch_size
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    train_items, eval_items = prepare_fold_split(rows, vault, fold=fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Fold %s [%s]: train=%d, eval=%d, device=%s, micro_bs=%d, eff_bs=%d (accum=%d)",
        fold,
        mode,
        len(train_items),
        len(eval_items),
        device,
        micro_batch_size,
        effective_batch_size,
        grad_accum_steps,
    )

    t_start = time.monotonic()
    scorer, tokenizer, resolved_attn = build_lora_scorer(
        model_name_or_path,
        lora_config=lora_config,
        gradient_checkpointing=gradient_checkpointing,
        attn_implementation=attn_implementation,
        torch_dtype=torch_dtype,
        device=device,
        trust_remote_code=trust_remote_code,
    )
    pad_token_id = int(tokenizer.pad_token_id)

    trainable_params = [p for p in scorer.parameters() if p.requires_grad]
    total_param_count = sum(p.numel() for p in scorer.parameters())
    trainable_param_count = sum(p.numel() for p in trainable_params)
    logger.info(
        "Loaded %s (attn=%s): trainable=%d / %d (%.3f%%)",
        model_name_or_path,
        resolved_attn,
        trainable_param_count,
        total_param_count,
        100.0 * trainable_param_count / max(1, total_param_count),
    )

    # Pre-tokenize eval set once (canonical view, zero random view dropping).
    eval_tokenized: list[dict[str, Any]] = []
    eval_token_stats: dict[str, Any] = {}
    if eval_items:
        eval_tokenized, eval_token_stats = _tokenize_items(
            eval_items,
            tokenizer=tokenizer,
            mode=mode,
            max_seq_len=max_seq_len,
            view_mix=None,
            rng=None,
            prompt_layout=prompt_layout,
        )

    # Pre-tokenize epoch 0 (reused across epochs in dialog_only; resampled per epoch in memory mode).
    cached_dialog_train: tuple[list[dict[str, Any]], dict[str, Any]] | None = None
    if mode == "dialog_only":
        cached_dialog_train = _tokenize_items(
            train_items, tokenizer=tokenizer, mode=mode, max_seq_len=max_seq_len, prompt_layout=prompt_layout
        )
        require(
            cached_dialog_train[1]["truncated_count"] == 0,
            "dialog_only training inputs must never be truncated",
        )

    est_micro_batches = math.ceil(len(train_items) / micro_batch_size)
    total_update_steps = epochs * math.ceil(est_micro_batches / grad_accum_steps)

    param_groups = build_optimizer_param_groups(
        scorer, lora_lr=lora_lr, head_lr=head_lr, weight_decay=weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    scheduler = build_lr_scheduler(
        optimizer,
        total_steps=total_update_steps,
        warmup_ratio=warmup_ratio,
        scheduler_type=lr_scheduler_type,
    )

    scorer.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    total_loss_sum = 0.0
    total_seen_samples = 0
    train_token_stats_by_epoch: list[dict[str, Any]] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        if cached_dialog_train is not None:
            epoch_train, epoch_stats = cached_dialog_train
        else:
            view_rng = random.Random(seed + epoch * 7919 + 17)
            epoch_train, epoch_stats = _tokenize_items(
                train_items,
                tokenizer=tokenizer,
                mode=mode,
                max_seq_len=max_seq_len,
                view_mix=view_mix,
                rng=view_rng,
                prompt_layout=prompt_layout,
            )
        train_token_stats_by_epoch.append(epoch_stats)

        batches = build_length_bucket_batches(
            [x["token_len"] for x in epoch_train],
            micro_batch_size,
            bucket_size_mult=bucket_size_mult,
            seed=seed,
            epoch=epoch,
            shuffle=True,
        )

        # Group micro-batches into exact accumulation windows so sample-weighted loss is exact
        # even on a partial remainder window at the end of an epoch.
        for win_start in range(0, len(batches), grad_accum_steps):
            window = batches[win_start : win_start + grad_accum_steps]
            window_samples = sum(len(b) for b in window)
            window_loss_sum = 0.0

            for batch_indices in window:
                batch_items = [epoch_train[idx] for idx in batch_indices]
                collated = _collate_right_padded(
                    batch_items, pad_token_id=pad_token_id, include_labels=True
                )
                input_ids = collated["input_ids"].to(device, non_blocking=True)
                attention_mask = collated["attention_mask"].to(device, non_blocking=True)
                labels = collated["labels"].to(device, non_blocking=True)

                outputs = scorer(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    loss_reduction="sum",
                )
                loss_sum = outputs["loss"]
                (loss_sum / float(window_samples)).backward()
                window_loss_sum += float(loss_sum.detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            total_loss_sum += window_loss_sum
            total_seen_samples += window_samples

            if global_step == 1 or global_step % log_steps == 0 or global_step == total_update_steps:
                lrs = {g["group_name"]: g["lr"] for g in optimizer.param_groups}
                peak_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if torch.cuda.is_available()
                    else 0.0
                )
                logger.info(
                    "fold=%s step=%d/%d window_nll=%.4f running_nll=%.4f grad_norm=%.3f "
                    "lora_lr=%.2e head_lr=%.2e peak_vram=%.2fGB",
                    fold,
                    global_step,
                    total_update_steps,
                    window_loss_sum / window_samples,
                    total_loss_sum / total_seen_samples,
                    grad_norm,
                    lrs.get("lora_decay", lrs.get("lora_no_decay", 0.0)),
                    lrs.get("head_decay", lrs.get("head_no_decay", 0.0)),
                    peak_gb,
                )

    train_elapsed_s = time.monotonic() - t_start
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0.0
    )

    scorer.eval()
    disable_backbone_training_hooks(scorer)

    ckpt_name = "checkpoint_full" if fold == "full" else f"checkpoint_fold{fold}"
    ckpt_dir = out_dir / ckpt_name
    scorer.save_checkpoint(
        ckpt_dir,
        fold=fold,
        protocol_sha256=protocol_sha256,
        mode=mode,
        base_model_name_or_path=model_name_or_path,
        prompt_layout=prompt_layout,
        extra_metadata={
            "lora_r": lora_config.r,
            "lora_alpha": lora_config.alpha,
            "lora_dropout": lora_config.dropout,
            "lora_target_modules": list(lora_config.target_modules),
            "lora_lr": lora_lr,
            "head_lr": head_lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "lr_scheduler": lr_scheduler_type,
            "epochs": epochs,
            "micro_batch_size": micro_batch_size,
            "effective_batch_size": effective_batch_size,
            "max_grad_norm": max_grad_norm,
            "max_seq_len": max_seq_len,
            "prompt_layout": prompt_layout,
            "seed": seed,
            "resolved_attn_implementation": resolved_attn,
        },
    )

    # Free optimizer and scheduler before OOF inference to keep VRAM low on A100-40GB.
    del optimizer, scheduler, param_groups, trainable_params
    _cleanup_gpu()

    fold_report: dict[str, Any] = {
        "fold": fold,
        "mode": mode,
        "checkpoint_dir": str(ckpt_dir),
        "protocol_sha256": protocol_sha256,
        "template_version": SCORER_TEMPLATE_VERSIONS[prompt_layout],
        "prompt_layout": prompt_layout,
        "resolved_attn_implementation": resolved_attn,
        "train_samples": len(train_items),
        "eval_samples": len(eval_items),
        "total_update_steps": global_step,
        "train_mean_nll": total_loss_sum / max(1, total_seen_samples),
        "train_elapsed_s": round(train_elapsed_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "train_token_stats_by_epoch": train_token_stats_by_epoch,
        "eval_token_stats": eval_token_stats,
    }

    probe_inputs: dict[str, Any] | None = None
    probe_outputs: dict[str, Any] | None = None

    if fold != "full":
        scorer.eval()
        eval_batches = build_length_bucket_batches(
            [x["token_len"] for x in eval_tokenized],
            eval_batch_size,
            shuffle=False,
        )
        raw_preds_by_id: dict[str, dict[str, Any]] = {}
        t_eval = time.monotonic()

        with torch.no_grad():
            for batch_indices in eval_batches:
                batch_items = [eval_tokenized[i] for i in batch_indices]
                collated = _collate_right_padded(
                    batch_items, pad_token_id=pad_token_id, include_labels=False
                )
                input_ids = collated["input_ids"].to(device, non_blocking=True)
                attention_mask = collated["attention_mask"].to(device, non_blocking=True)
                outputs = scorer(input_ids=input_ids, attention_mask=attention_mask)
                logits_cpu = outputs["logits"].detach().cpu().to(dtype=torch.float32)
                log_probs_cpu = outputs["log_probs"].detach().cpu().to(dtype=torch.float32)

                for row_pos, item in enumerate(batch_items):
                    sid = item["sample_id"]
                    logits_list = [float(v) for v in logits_cpu[row_pos].tolist()]
                    log_probs_list = [float(v) for v in log_probs_cpu[row_pos].tolist()]
                    pred_idx = max(range(NUM_CLASSES), key=lambda k: logits_list[k])
                    raw_preds_by_id[sid] = {
                        "item": item,
                        "logits": logits_list,
                        "log_probs": log_probs_list,
                        "pred_emotion": EMOTIONS[pred_idx],
                    }

            # Run probe batch with exact shape [probe_k, L] so BF16 GEMM tiling matches reload 1:1.
            if verify_reload and eval_tokenized:
                probe_items = eval_tokenized[: min(2, len(eval_tokenized))]
                probe_collated = _collate_right_padded(
                    probe_items, pad_token_id=pad_token_id, include_labels=False
                )
                probe_out = scorer(
                    input_ids=probe_collated["input_ids"].to(device),
                    attention_mask=probe_collated["attention_mask"].to(device),
                )
                probe_inputs = {
                    "input_ids": probe_collated["input_ids"].clone(),
                    "attention_mask": probe_collated["attention_mask"].clone(),
                }
                probe_outputs = {
                    "logits": probe_out["logits"].detach().cpu().to(dtype=torch.float32),
                    "log_probs": probe_out["log_probs"].detach().cpu().to(dtype=torch.float32),
                }

        # Held-out fold gold labels are accessed ONLY AFTER inference completes.
        ordered_oof: list[dict[str, Any]] = []
        for item in eval_items:
            sid = item["sample_id"]
            pred_bundle = raw_preds_by_id[sid]
            gold_emotion = vault.get_gold(sid)
            gold_idx = EMOTION_TO_ID[gold_emotion]
            oof_row: dict[str, Any] = {
                "sample_id": sid,
                "fold": int(fold),
                "season": int(item["season"]),
                "episode": int(item["episode"]),
                "episode_group": str(item["episode_group"]),
                "gold_emotion": gold_emotion,
                "pred_emotion": pred_bundle["pred_emotion"],
                "logits": pred_bundle["logits"],
                "log_probs": pred_bundle["log_probs"],
                "gold_log_prob": float(pred_bundle["log_probs"][gold_idx]),
                "input_sha256": str(pred_bundle["item"]["input_sha256"]),
                "token_len": int(pred_bundle["item"]["token_len"]),
            }
            if "exp014_needs_long_history" in item:
                oof_row["exp014_needs_long_history"] = bool(item["exp014_needs_long_history"])
            validate_oof_row(oof_row)
            ordered_oof.append(oof_row)

        oof_path = out_dir / f"oof_preds_fold{fold}.jsonl"
        write_jsonl_atomic(oof_path, ordered_oof)

        fold_metrics = compute_classification_and_nll_metrics(ordered_oof)
        fold_report["oof_file"] = oof_path.name
        fold_report["oof_sha256"] = file_hash(oof_path)
        fold_report["eval_elapsed_s"] = round(time.monotonic() - t_eval, 2)
        fold_report["oof_metrics"] = fold_metrics
    elif verify_reload:
        # Take a tiny probe batch from training items to check full checkpoint reload consistency.
        probe_items = (cached_dialog_train[0] if cached_dialog_train else epoch_train)[:2]
        collated = _collate_right_padded(
            probe_items, pad_token_id=pad_token_id, include_labels=False
        )
        scorer.eval()
        with torch.no_grad():
            outputs = scorer(
                input_ids=collated["input_ids"].to(device),
                attention_mask=collated["attention_mask"].to(device),
            )
            probe_inputs = {
                "input_ids": collated["input_ids"].clone(),
                "attention_mask": collated["attention_mask"].clone(),
            }
            probe_outputs = {
                "logits": outputs["logits"].detach().cpu().to(dtype=torch.float32),
                "log_probs": outputs["log_probs"].detach().cpu().to(dtype=torch.float32),
            }

    # Release the trained model BEFORE reloading so two 7B backbones never coexist in 40GB VRAM.
    del scorer
    _cleanup_gpu()

    if verify_reload and probe_inputs is not None and probe_outputs is not None:
        reloaded, _, _ = load_lora_scorer(
            ckpt_dir,
            model_name_or_path=model_name_or_path,
            is_trainable=False,
            attn_implementation=resolved_attn,
            torch_dtype=torch_dtype,
            device=device,
            expected_protocol_sha256=protocol_sha256,
            expected_fold=fold,
            expected_template_version=SCORER_TEMPLATE_VERSIONS[prompt_layout],
            trust_remote_code=trust_remote_code,
        )
        with torch.no_grad():
            reloaded_out = reloaded(
                input_ids=probe_inputs["input_ids"].to(device),
                attention_mask=probe_inputs["attention_mask"].to(device),
            )
        logits_diff = (
            reloaded_out["logits"].detach().cpu().to(dtype=torch.float32) - probe_outputs["logits"]
        ).abs().max().item()
        lp_diff = (
            reloaded_out["log_probs"].detach().cpu().to(dtype=torch.float32) - probe_outputs["log_probs"]
        ).abs().max().item()
        require(
            logits_diff <= 1e-4 and lp_diff <= 1e-4,
            f"Reload forward consistency check failed: logits_diff={logits_diff:.6g}, lp_diff={lp_diff:.6g}",
        )
        fold_report["reload_consistency"] = {
            "passed": True,
            "max_abs_diff_logits": float(logits_diff),
            "max_abs_diff_log_probs": float(lp_diff),
        }
        del reloaded
        _cleanup_gpu()

    summary_name = "train_full_summary.json" if fold == "full" else f"oof_fold{fold}_summary.json"
    _atomic_write(out_dir / summary_name, json.dumps(fold_report, ensure_ascii=False, indent=2) + "\n")
    return fold_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, help="Self-contained scorer JSONL dataset")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    parser.add_argument("--mode", choices=("dialog_only", "memory"), default="dialog_only")
    parser.add_argument(
        "--prompt-layout",
        choices=("legacy", "memory_first"),
        default="legacy",
        help="Prompt layout for with_memory inputs ('memory_first' places retrieved memory before local_dialogue/target)",
    )
    parser.add_argument("--fold", choices=("0", "1", "2", "all", "full"), default="all")
    parser.add_argument(
        "--merge-oof",
        action="store_true",
        help="Merge oof_preds_fold{0,1,2}.jsonl and write consolidated OOF + summary JSON",
    )
    parser.add_argument(
        "--oof-files",
        nargs=3,
        type=Path,
        default=None,
        help="Optional explicit 3 fold OOF JSONL files for --merge-oof",
    )
    parser.add_argument(
        "--expected-total",
        type=int,
        default=9638,
        help="Expected total rows when merging OOF (pass 0 to disable count check)",
    )
    parser.add_argument("--model-name-or-path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--vault-path", type=Path, default=None, help="Optional train_gold_vault.json")
    parser.add_argument("--protocol-sha256", type=str, default=None)

    # LoRA & backbone architecture
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default=",".join(DEFAULT_LORA_TARGET_MODULES),
    )
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument(
        "--attn-implementation",
        choices=("auto", "flash_attention_2", "sdpa", "eager"),
        default="auto",
    )
    parser.add_argument("--torch-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--verify-reload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reload saved checkpoint after releasing GPU memory and verify forward consistency",
    )
    parser.add_argument("--trust-remote-code", action="store_true", default=False)

    # Optimization & schedule
    parser.add_argument("--lora-lr", type=float, default=5e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lr-scheduler", choices=("cosine", "linear", "constant"), default="cosine")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--effective-batch-size", type=int, default=16)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--bucket-size-mult", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=20)

    # Memory view mixing (active when --mode memory)
    parser.add_argument("--view-prob-full", type=float, default=0.60)
    parser.add_argument("--view-prob-no-fast", type=float, default=0.15)
    parser.add_argument("--view-prob-dialog-only", type=float, default=0.15)
    parser.add_argument("--view-prob-drop-one-fast", type=float, default=0.10)

    # Bootstrap settings
    parser.add_argument("--bootstrap-iters", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.merge_oof:
        oof_paths = (
            list(args.oof_files)
            if args.oof_files is not None
            else [args.out_dir / f"oof_preds_fold{f}.jsonl" for f in (0, 1, 2)]
        )
        summary = merge_oof_predictions(
            oof_paths,
            args.out_dir,
            mode=args.mode,
            data_path=args.data_path,
            expected_total=(args.expected_total if args.expected_total > 0 else None),
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_seed=args.bootstrap_seed,
            protocol_sha256=args.protocol_sha256,
            prompt_layout=args.prompt_layout,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.data_path is None:
        parser.error("--data-path is required unless --merge-oof is specified")

    target_modules = tuple(m.strip() for m in args.lora_target_modules.split(",") if m.strip())
    lora_cfg = ScorerLoRAConfig(
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    view_mix = MemoryViewMixConfig(
        prob_full=args.view_prob_full,
        prob_no_fast=args.view_prob_no_fast,
        prob_dialog_only=args.view_prob_dialog_only,
        prob_drop_one_fast=args.view_prob_drop_one_fast,
    )

    rows = load_scorer_dataset(args.data_path, mode=args.mode)
    single_exclude = int(args.fold) if args.fold in ("0", "1", "2") else None
    vault = load_label_vault(rows, vault_path=args.vault_path, exclude_fold=single_exclude)
    protocol_sha256 = resolve_protocol_sha256(
        rows, data_path=args.data_path, explicit_protocol_sha256=args.protocol_sha256
    )

    folds_to_run: list[int | Literal["full"]]
    if args.fold == "all":
        folds_to_run = [0, 1, 2]
    elif args.fold == "full":
        folds_to_run = ["full"]
    else:
        folds_to_run = [int(args.fold)]

    reports: list[dict[str, Any]] = []
    for fold in folds_to_run:
        report = train_and_eval_fold(
            rows,
            vault,
            fold=fold,
            out_dir=args.out_dir,
            mode=args.mode,
            protocol_sha256=protocol_sha256,
            model_name_or_path=args.model_name_or_path,
            lora_config=lora_cfg,
            lora_lr=args.lora_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type=args.lr_scheduler,
            epochs=args.epochs,
            micro_batch_size=args.micro_batch_size,
            eval_batch_size=args.eval_batch_size,
            effective_batch_size=args.effective_batch_size,
            max_grad_norm=args.max_grad_norm,
            max_seq_len=args.max_seq_len,
            bucket_size_mult=args.bucket_size_mult,
            attn_implementation=args.attn_implementation,
            torch_dtype=args.torch_dtype,
            gradient_checkpointing=args.gradient_checkpointing,
            verify_reload=args.verify_reload,
            seed=args.seed,
            log_steps=args.log_steps,
            view_mix=view_mix,
            prompt_layout=args.prompt_layout,
            trust_remote_code=args.trust_remote_code,
        )
        reports.append(report)

    if args.fold == "all":
        oof_paths = [args.out_dir / f"oof_preds_fold{f}.jsonl" for f in (0, 1, 2)]
        merged_summary = merge_oof_predictions(
            oof_paths,
            args.out_dir,
            mode=args.mode,
            data_path=args.data_path,
            expected_total=len(rows),
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_seed=args.bootstrap_seed,
            protocol_sha256=protocol_sha256,
            prompt_layout=args.prompt_layout,
        )
        print(json.dumps({"folds": reports, "merged_summary": merged_summary}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(reports[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
