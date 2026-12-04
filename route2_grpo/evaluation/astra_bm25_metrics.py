"""Paired Fold 0 comparisons for real BM25 scenes versus absent or replacement scenes."""

import math

from route2_grpo.models.scorer import EMOTIONS
from route2_grpo.protocol.episode_manifest import require
from route2_grpo.training.train_scorer import (
    compute_classification_and_nll_metrics, paired_episode_bootstrap,
)


def _compare(ids, real_by_id, reference_by_id, reference_name, bootstrap, seed):
    result = {"count": len(ids), "reference": reference_name}
    if not ids:
        return {**result, "metrics": None, "paired_bootstrap": None, "per_class_f1_delta": None,
                "rescued_count": 0, "regressed_count": 0, "rescued_ids": [], "regressed_ids": []}
    real = [real_by_id[sid] for sid in ids]
    reference = [reference_by_id[sid] for sid in ids]
    rescued, regressed = [], []
    for b, other in zip(real, reference, strict=True):
        gold = b["gold_emotion"]
        if b["pred_emotion"] == gold != other["pred_emotion"]:
            rescued.append(b["sample_id"])
        if other["pred_emotion"] == gold != b["pred_emotion"]:
            regressed.append(b["sample_id"])
    metrics = {"B": compute_classification_and_nll_metrics(real),
               reference_name: compute_classification_and_nll_metrics(reference)}
    paired = paired_episode_bootstrap(real, reference, num_iters=bootstrap, seed=seed)
    return {
        **result, "metrics": metrics, "paired_bootstrap": paired,
        "per_class_f1_delta": {e: metrics["B"]["per_class"][e]["f1"]
                               - metrics[reference_name]["per_class"][e]["f1"] for e in EMOTIONS},
        "rescued_count": len(rescued), "regressed_count": len(regressed),
        "rescued_ids": rescued, "regressed_ids": regressed,
    }


def summarize(rows, predictions, *, bootstrap=10000, seed=42):
    """Use B minus A/C throughout. C comparisons require equal scene counts for the same ID."""
    require(bootstrap >= 1, "bootstrap must be positive")
    roster = {r["sample_id"]: r for r in rows}
    require(len(roster) == len(rows) and roster, "Expected a nonempty roster with unique sample IDs")
    require(set(predictions) == {"A", "B", "C"}, "Expected prediction arms A/B/C")
    for sid, row in roster.items():
        k, c = row["bm25_count"], row["control_count"]
        require(type(k) is int and type(c) is int and 0 <= c <= k <= 5,
                f"Invalid BM25/control scene counts for {sid}")
    matched = {sid for sid, row in roster.items() if row["control_count"] == row["bm25_count"]}
    by_arm = {}
    for arm, scored in predictions.items():
        by_id = {r["sample_id"]: r for r in scored}
        require(len(by_id) == len(scored), f"Duplicate prediction ID for {arm}")
        required = matched if arm == "C" else roster.keys()
        require(required <= by_id.keys() <= roster.keys(), f"Prediction IDs differ for {arm}")
        for sid, pred in by_id.items():
            row = roster[sid]
            require(pred["episode_group"] == row["episode_group"]
                    and pred["gold_emotion"] == row["gold_emotion"]
                    and pred["gold_emotion"] in EMOTIONS and pred["pred_emotion"] in EMOTIONS
                    and math.isfinite(pred["gold_log_prob"]), f"Invalid prediction metadata for {arm}/{sid}")
        by_arm[arm] = by_id

    groups = {"all": list(roster), "bm25_hits": [sid for sid, r in roster.items() if r["bm25_count"] > 0]}
    result = {}
    for name, ids in groups.items():
        control_ids = [sid for sid in ids if sid in matched]
        result[name] = {
            "count": len(ids),
            "unmatched_control_ids": [sid for sid in ids if sid not in matched],
            "B_minus_A": _compare(ids, by_arm["B"], by_arm["A"], "A", bootstrap, seed),
            "B_minus_C": _compare(control_ids, by_arm["B"], by_arm["C"], "C", bootstrap, seed),
        }
    return result
