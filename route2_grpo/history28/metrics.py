"""Score saved predictions, or compare two runs against the same frozen test set."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class _Gold:
    labels: list[str]
    ids: list[str]
    episode: np.ndarray
    sol: np.ndarray
    gemini: np.ndarray  # -1 denotes an abstention


def _read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _index(rows, source, expected=None):
    by_id = {}
    for row in rows:
        uid = row.get("id") if isinstance(row, dict) else None
        if not isinstance(uid, str) or not uid.strip() or uid in by_id:
            raise ValueError(f"{source}: invalid or duplicate id {uid!r}")
        by_id[uid] = row
    if expected is not None and by_id.keys() != expected:
        missing = sorted(expected - by_id.keys())[:3]
        extra = sorted(by_id.keys() - expected)[:3]
        raise ValueError(f"{source}: test ids differ, missing={missing}, extra={extra}")
    return by_id


def _encode(rows, ids, labels, field):
    index = {label: i for i, label in enumerate(labels)}
    codes = []
    for uid in ids:
        row = rows[uid]
        if field == "gemini" and field in row and row[field] is None:
            codes.append(-1)
        elif not isinstance(row.get(field), str) or row[field] not in index:
            raise ValueError(f"{uid}: missing or invalid {field} label")
        else:
            codes.append(index[row[field]])
    return np.asarray(codes)


def _load_gold(data: Path, reference="sol") -> _Gold:
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    if (
        not isinstance(labels, list)
        or len(labels) != 28
        or any(not isinstance(label, str) or not label.strip() for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("labels.json must contain 28 distinct nonempty label names")
    test = _index(_read_rows(data / "test.jsonl"), "test")
    episodes = [row.get("episode") for row in test.values()]
    if not test or any(not isinstance(e, str) or not e.strip() for e in episodes):
        raise ValueError("Expected nonempty test data with an episode on each row")
    votes = _index(_read_rows(data / "test_labels.jsonl"), "test labels", test.keys())
    ids = list(test)
    return _Gold(
        labels=labels,
        ids=ids,
        episode=np.unique(episodes, return_inverse=True)[1],
        sol=_encode(votes, ids, labels, reference),
        gemini=_encode(votes, ids, labels, "gemini"),
    )


def _predictions(gold, predictions):
    rows = _index(predictions, "predictions", set(gold.ids))
    pred = _encode(rows, gold.ids, gold.labels, "pred")
    if not any("probs" in row for row in predictions):
        return pred, None
    probabilities = []
    for uid in gold.ids:
        values = rows[uid].get("probs")
        if (
            not isinstance(values, list)
            or len(values) != len(gold.labels)
            or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in values)
            or abs(sum(values) - 1.0) > 1e-5
        ):
            raise ValueError(f"{uid}: expected probabilities for all labels summing to 1")
        probabilities.append(values)
    return pred, np.asarray(probabilities, dtype=float)


def _f1(support, predicted, hits):
    # F1 = 2 TP / (gold count + predicted count). Unobserved classes get zero.
    return 2 * hits / np.maximum(1, support + predicted)


def _hard_metrics(labels, target, pred):
    n = len(target)
    support = np.bincount(target, minlength=len(labels))
    predicted = np.bincount(pred, minlength=len(labels))
    hits = np.bincount(target[target == pred], minlength=len(labels))
    f1 = _f1(support, predicted, hits)
    return {
        "n": n,
        "hits": int(hits.sum()),
        "accuracy": float(hits.sum() / n) if n else None,
        "weighted_f1": float(f1 @ support / n) if n else None,
        "macro_f1": float(f1.mean()) if n else None,
        "classes_present": int(np.count_nonzero(support)),
        "classes_predicted": int(np.count_nonzero(predicted)),
        "per_class": {
            label: {
                "support": int(support[i]),
                "predicted": int(predicted[i]),
                "precision": float(hits[i] / max(1, predicted[i])),
                "recall": float(hits[i] / max(1, support[i])),
                "f1": float(f1[i]),
            }
            for i, label in enumerate(labels)
        },
    }


def _probability_scores(probs, target):
    """Score against a one-hot reference or each item's normalized primary votes."""
    return {
        "brier": float(np.square(probs - target).sum(axis=1).mean()),
        "log_score": float((target * np.log(np.maximum(probs, 1e-15))).sum(axis=1).mean()),
    }


def score(data: Path, predictions: list[dict]) -> dict:
    """Align by ID in test order. Use the saved decision for all hard scores."""
    gold = _load_gold(data)
    pred, probs = _predictions(gold, predictions)
    valid = gold.gemini >= 0
    sol_hit = pred == gold.sol
    gemini_hit = pred == gold.gemini
    either = sol_hit | gemini_hit
    vote_hit = (sol_hit.astype(int) + gemini_hit) / (1 + valid)
    result = {
        "n": len(pred),
        "episodes": len(np.unique(gold.episode)),
        "macro_f1_policy": "All 28 classes, zero division = 0. Empty subsets return null averages.",
        "sol": _hard_metrics(gold.labels, gold.sol, pred),
        "gemini": _hard_metrics(gold.labels, gold.gemini[valid], pred[valid]),
        "either_primary_hits": int(either.sum()),
        "either_primary_accuracy": float(either.mean()),
        "average_vote_hit_rate": float(vote_hit.mean()),
        "probability_scores": None,
    }
    if probs is not None:
        one_hot = np.eye(len(gold.labels))
        sol = one_hot[gold.sol]
        votes = sol.copy()
        votes[valid] = (sol[valid] + one_hot[gold.gemini[valid]]) / 2
        result["probability_scores"] = {
            "definition": (
                "Mean sum of squared class errors (Brier, 0 to 2) and mean target-weighted "
                "ln(p), p floored at 1e-15."
            ),
            "sol": _probability_scores(probs, sol),
            "votes": _probability_scores(probs, votes),
        }
    return result


def _paired(data, draws, seed, reference="sol"):
    if not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    gold = _load_gold(data, reference)
    episodes = len(np.unique(gold.episode))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(episodes, [1 / episodes] * episodes, size=draws)
    # Row zero uses every episode exactly once for the observed point estimate.
    weights = np.vstack((np.ones(episodes, dtype=int), weights))

    def counts(labels, mask=slice(None)):
        per_episode = np.zeros((episodes, len(gold.labels)), dtype=int)
        np.add.at(per_episode, (gold.episode[mask], labels[mask]), 1)
        return weights @ per_episode

    support = counts(gold.sol)
    n = support.sum(axis=1)

    def estimates(pred):
        hits = counts(gold.sol, pred == gold.sol)
        f1 = _f1(support, counts(pred), hits)
        return hits.sum(axis=1) / n, (support * f1).sum(axis=1) / n

    return gold, estimates


def delta(base, new):
    changes = new - base
    return {
        "estimate": float(changes[0]),
        "ci_95": np.percentile(changes[1:], [2.5, 97.5]).tolist(),
    }


def interaction(data, predictions, *, draws=10000, seed=42):
    """Additional effect of generated reasoning with fixed memory, versus without it."""
    gold, estimates = _paired(data, draws, seed)
    values = {k: estimates(_predictions(gold, predictions[k])[0]) for k in ("t1", "d1", "t0", "d0")}
    return {metric: delta(values["t0"][i] - values["d0"][i],
                          values["t1"][i] - values["d1"][i])
            for i, metric in enumerate(("accuracy", "weighted_f1"))}


def label_sensitivity(data, predictions, *, draws=10000, seed=42):
    """Rescore identical decisions under each Sol reference, with matched episode draws."""
    history, score_history = _paired(data, draws, seed)
    local, score_local = _paired(data, draws, seed, "sol_local")
    changed = history.sol != local.sol
    counts, effects = {}, {}
    for name, rows in predictions.items():
        pred, _ = _predictions(history, rows)
        h = int(((pred == history.sol) & changed).sum())
        l = int(((pred == local.sol) & changed).sum())
        counts[name] = {"history": h, "local": l, "neither": int(changed.sum()) - h - l}
        if name in ("d0", "t0", "d1", "t1"):
            effects[name] = (score_local(pred), score_history(pred))
    contrasts = {}
    for d, t in (("d0", "t0"), ("d1", "t1")):
        contrasts[d + "->" + t] = {}
        for i, metric in enumerate(("accuracy", "weighted_f1")):
            a, b = [effects[t][r][i] - effects[d][r][i] for r in range(2)]
            contrasts[d + "->" + t][metric] = dict(local=float(a[0]), history=float(b[0]),
                                                      difference=delta(a, b))
    return {"changed": int(changed.sum()), "predictions_on_changed": counts,
            "reasoning_effect": contrasts}


def compare(data: Path, baseline: list[dict], candidate: list[dict], *, draws=10000, seed=42) -> dict:
    """Paired candidate-minus-baseline changes against Sol, resampling whole episodes."""
    gold, estimates = _paired(data, draws, seed)
    before, _ = _predictions(gold, baseline)
    after, _ = _predictions(gold, candidate)
    episodes = len(np.unique(gold.episode))
    base_acc, base_f1 = estimates(before)
    new_acc, new_f1 = estimates(after)
    corrected = (before != gold.sol) & (after == gold.sol)
    regressed = (before == gold.sol) & (after != gold.sol)
    return {
        "n": len(gold.ids),
        "reference": "sol",
        "direction": "candidate minus baseline",
        "bootstrap": {"unit": "episode", "episodes": episodes, "draws": draws, "seed": seed},
        "delta_accuracy": delta(base_acc, new_acc),
        "delta_weighted_f1": delta(base_f1, new_f1),
        "corrected_ids": [gold.ids[i] for i in np.flatnonzero(corrected)],
        "regressed_ids": [gold.ids[i] for i in np.flatnonzero(regressed)],
        "by_emotion": {
            label: {
                "support": int((gold.sol == i).sum()),
                "corrected": int((corrected & (gold.sol == i)).sum()),
                "regressed": int((regressed & (gold.sol == i)).sum()),
            }
            for i, label in enumerate(gold.labels)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("predictions", type=Path, help="Predictions JSONL, baseline for comparisons")
    parser.add_argument("candidate", type=Path, nargs="?", help="Second predictions JSONL")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    first = _read_rows(args.predictions)
    report = score(args.data, first)
    if args.candidate:
        second = _read_rows(args.candidate)
        report = {
            "baseline": report,
            "candidate": score(args.data, second),
            "comparison": compare(args.data, first, second, draws=args.draws, seed=args.seed),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
