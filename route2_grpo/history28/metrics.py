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
    sol_local: np.ndarray  # Group membership only. Missing and abstaining votes use -1.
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
        if field == "sol_local" and row.get(field) in (None, "abstain"):
            codes.append(-1)
        elif field == "gemini" and field in row and row[field] is None:
            codes.append(-1)
        elif not isinstance(row.get(field), str) or row[field] not in index:
            raise ValueError(f"{uid}: missing or invalid {field} label")
        else:
            codes.append(index[row[field]])
    return np.asarray(codes)


def _load_gold(data: Path) -> _Gold:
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
        sol=_encode(votes, ids, labels, "sol"),
        sol_local=_encode(votes, ids, labels, "sol_local"),
        gemini=_encode(votes, ids, labels, "gemini"),
    )


def _predictions(gold, predictions):
    rows = _index(predictions, "predictions", set(gold.ids))
    pred = _encode(rows, gold.ids, gold.labels, "pred")
    if not any("probs" in row for row in predictions):
        return pred
    for uid in gold.ids:
        values = rows[uid].get("probs")
        if (
            not isinstance(values, list)
            or len(values) != len(gold.labels)
            or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in values)
            or abs(sum(values) - 1.0) > 1e-5
        ):
            raise ValueError(f"{uid}: expected probabilities for all labels summing to 1")
    return pred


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
        "weighted_f1": float(f1 @ support / n) if n else None,
        "accuracy": float(hits.sum() / n) if n else None,
        "macro_f1": float(f1.mean()) if n else None,
    }


def score(data: Path, predictions: list[dict]) -> dict:
    """Align by ID in test order. Use the saved decision for all hard scores."""
    gold = _load_gold(data)
    pred = _predictions(gold, predictions)
    valid = gold.gemini >= 0
    # An abstention is encoded as -1, so only Sol can contribute on that item.
    either = (pred == gold.sol) | (pred == gold.gemini)
    return {
        "n": len(pred),
        "episodes": len(np.unique(gold.episode)),
        "macro_f1_policy": "All 28 classes, zero division = 0. Empty subsets return null averages.",
        "sol": _hard_metrics(gold.labels, gold.sol, pred),
        "gemini": _hard_metrics(gold.labels, gold.gemini[valid], pred[valid]),
        "either_primary_hits": int(either.sum()),
        "either_primary_accuracy": float(either.mean()),
    }


def _paired(data, draws, seed):
    if not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    gold = _load_gold(data)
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
        return {
            "weighted_f1": (support * f1).sum(axis=1) / n,
            "accuracy": hits.sum(axis=1) / n,
            "macro_f1": f1.mean(axis=1),
        }

    return gold, estimates


def delta(base, new):
    changes = new - base
    return {
        "estimate": float(changes[0]),
        "ci_95": np.percentile(changes[1:], [2.5, 97.5]).tolist(),
    }


def interaction(data, predictions, *, draws=10000, seed=42):
    """Retriever gain with the GRPO writer minus its gain with the SFT writer."""
    gold, estimates = _paired(data, draws, seed)
    arms = {name: estimates(_predictions(gold, predictions[name])) for name in "ABCD"}
    return {
        metric: delta(arms["B"][metric] - arms["A"][metric],
                      arms["D"][metric] - arms["C"][metric])
        for metric in arms["A"]
    }


def _changes(gold, before, after, mask=True):
    corrected = mask & (before != gold.sol) & (after == gold.sol)
    regressed = mask & (before == gold.sol) & (after != gold.sol)
    changes = [
        {
            "id": gold.ids[i],
            "sol": gold.labels[gold.sol[i]],
            "before": gold.labels[before[i]],
            "after": gold.labels[after[i]],
            "change": "corrected" if corrected[i] else "regressed",
        }
        for i in np.flatnonzero(corrected | regressed)
    ]
    return {
        "corrected": int(corrected.sum()),
        "regressed": int(regressed.sum()),
        "net_correct": int(corrected.sum() - regressed.sum()),
        "corrected_ids": [gold.ids[i] for i in np.flatnonzero(corrected)],
        "regressed_ids": [gold.ids[i] for i in np.flatnonzero(regressed)],
        "changes": changes,
    }


def compare(data: Path, baseline: list[dict], candidate: list[dict], *, draws=10000, seed=42) -> dict:
    """Paired candidate-minus-baseline changes against Sol, resampling whole episodes."""
    gold, estimates = _paired(data, draws, seed)
    before = _predictions(gold, baseline)
    after = _predictions(gold, candidate)
    base, new = estimates(before), estimates(after)
    return {
        "n": len(gold.ids),
        "reference": "sol",
        "direction": "candidate minus baseline",
        "bootstrap": {"unit": "episode", "episodes": len(np.unique(gold.episode)),
                      "draws": draws, "seed": seed},
        **{f"delta_{metric}": delta(base[metric], new[metric]) for metric in base},
        **_changes(gold, before, after),
    }


def by_local_change(data: Path, predictions: dict[str, list[dict]], *, other_local=None) -> dict:
    """Use Sol's two votes for grouping and its history vote for every score.

    For the reward ablation, both sets of Local predictions must agree by ID.
    """
    gold = _load_gold(data)
    arms = {name: _predictions(gold, rows) for name, rows in predictions.items()}
    pairs = [("Local", name) for name in arms if name != "Local"]
    valid = gold.sol_local >= 0
    masks = {}
    if other_local is not None:
        if not np.array_equal(arms["Local"], _predictions(gold, other_local)):
            raise ValueError("Local predictions differ between the two reward runs")
        pairs.append(("plain", "contrast"))
        masks["all"] = np.ones(len(gold.ids), dtype=bool)
    masks.update(unchanged=valid & (gold.sol_local == gold.sol),
                 changed=valid & (gold.sol_local != gold.sol), missing=~valid)
    groups = {}
    for group, mask in masks.items():
        if not mask.any():
            continue
        scores = {name: _hard_metrics(gold.labels, gold.sol[mask], pred[mask])
                  for name, pred in arms.items()}
        comparisons = {}
        for a, b in pairs:
            comparisons[f"{a}->{b}"] = {
                **{f"delta_{metric}": scores[b][metric] - scores[a][metric]
                   for metric in ("weighted_f1", "accuracy", "macro_f1")},
                **_changes(gold, arms[a], arms[b], mask),
            }
        groups[group] = {"n": int(mask.sum()), "conditions": scores, "comparisons": comparisons}
    return groups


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
