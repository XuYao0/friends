"""Blind inputs and paired scoring for the 056 frozen-Reader diagnostic."""

import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean


CONDITIONS = ("local", "reference", "random")


def _read_by_id(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            uid = row["id"]
            if uid in records:
                raise ValueError(f"{path}: duplicate sample {uid}")
            records[uid] = row
    return records


def _texts(row):
    # The original annotators saw the character card only in the two history arms.
    # Use identical headings for both arms so no text reveals the swap.
    material = row["input"]
    local = "Dialogue before the target:\n" + "\n".join(material["preceding_lines"])
    local += "\n\nTarget utterance:\n" + material["target"]
    profile = material.get("speaker_profile")
    history_prefix = f"Speaker background:\n{profile}\n\n" if profile else ""
    texts = {"local": local}
    reference, control = material["earlier_scenes"], row["control_scenes"]
    if not reference or len(reference) != len(control):
        raise ValueError(f"{row['id']}: expected matched, nonempty earlier scenes")
    for condition, scenes in (("reference", reference), ("random", control)):
        accounts = "\n\n".join(scene["account"] for scene in scenes)
        texts[condition] = f"{history_prefix}Earlier scenes:\n{accounts}\n\n{local}"
    return texts


def load_items(data_dir):
    """Read the 051–057 test directory, keeping the model's texts apart from gold."""
    data_dir = Path(data_dir)
    inputs = _read_by_id(data_dir / "inputs.jsonl")
    votes = _read_by_id(data_dir / "votes.jsonl")
    if not inputs or votes.keys() != inputs.keys():
        raise ValueError("Test inputs and votes must contain the same nonempty set of IDs")
    items = []
    for uid, row in inputs.items():
        vote = votes[uid]
        gold = {
            arm: {judge: vote[arm][judge]["primary"] for judge in ("sol", "gemini")}
            for arm in ("local", "history")
        }
        gold["control"] = vote["control"]["primary"]
        items.append({"id": uid, "texts": _texts(row), "gold": gold})
    return items


def _classification(pairs, labels):
    n = len(pairs)
    target_counts = Counter(gold for gold, pred in pairs)
    predicted_counts = Counter(pred for gold, pred in pairs)
    hits = Counter(gold for gold, pred in pairs if gold == pred)
    f1 = {}
    for label in labels:
        denom = target_counts[label] + predicted_counts[label]
        f1[label] = 2 * hits[label] / denom if denom else 0.0
    correct = sum(hits.values())
    return {
        "n": n, "hits": correct, "accuracy": correct / n if n else None,
        "weighted_f1": sum(target_counts[k] * f1[k] for k in labels) / n if n else None,
        "macro_f1": fmean(f1.values()) if n else None,
    }


def _soft_metrics(rows):
    """Each utterance has equal weight. Positive reductions favor reference memory."""
    result = {
        "n": len(rows),
        "mean_cross_entropy": {
            arm: fmean(row[arm] for row in rows) if rows else None for arm in CONDITIONS
        },
    }
    for baseline in ("random", "local"):
        reductions = [row[baseline] - row["reference"] for row in rows]
        wins = sum(d > 0 for d in reductions)
        result[f"reference_vs_{baseline}"] = {
            "mean_ce_reduction": fmean(reductions) if rows else None,
            "wins": wins,
            "ties": reductions.count(0),
            "losses": sum(d < 0 for d in reductions),
            "win_rate": wins / len(rows) if rows else None,
        }
    return result


def _soft_history(items, predictions, label_ids):
    groups = {"all": [], "both_history_votes": [], "shift_0": [], "shift_50": [], "shift_100": []}
    for item in items:
        gold = item["gold"]
        history = [label_ids[y] for y in gold["history"].values() if y != "abstain"]
        if not history:
            continue
        # The mean negative log probability of the individual votes is exactly
        # cross-entropy against their normalized histogram, including duplicate votes.
        scores = predictions[item["id"]]
        ce = {arm: -fmean(scores[arm][i] for i in history) for arm in CONDITIONS}
        groups["all"].append(ce)
        if len(history) == 2:
            groups["both_history_votes"].append(ce)
            local = [label_ids[y] for y in gold["local"].values() if y != "abstain"]
            if len(local) == 2:
                # Two judges swapping their votes leave the distribution unchanged.
                moved = sum((Counter(history) - Counter(local)).values())
                groups[f"shift_{50 * moved}"].append(ce)
    return {name: _soft_metrics(rows) for name, rows in groups.items()}


def _paired(items, predictions, top1, label_ids):
    deltas, local_deltas, margin_deltas = [], [], []
    helped = harmed = 0
    for item in items:
        uid, gold = item["id"], item["gold"]
        target = gold["history"]["sol"]
        h = label_ids[target]
        scores = predictions[uid]
        ref, rnd, loc = (scores[condition] for condition in ("reference", "random", "local"))
        deltas.append(ref[h] - rnd[h])
        local_deltas.append(ref[h] - loc[h])
        if gold["local"]["sol"] in label_ids and gold["local"]["sol"] != target:
            local_label = label_ids[gold["local"]["sol"]]
            margin_deltas.append((ref[h] - ref[local_label]) - (rnd[h] - rnd[local_label]))
        good_ref = top1[uid]["reference"] == target
        good_rnd = top1[uid]["random"] == target
        helped += int(good_ref and not good_rnd)
        harmed += int(good_rnd and not good_ref)
    return {
        "n": len(items),
        "reference_wins": sum(d > 0 for d in deltas),
        "ties": sum(d == 0 for d in deltas),
        "random_wins": sum(d < 0 for d in deltas),
        "mean_logp_reference_minus_random": fmean(deltas) if deltas else None,
        "mean_logp_reference_minus_local": fmean(local_deltas) if local_deltas else None,
        "history_vs_local_margin_n": len(margin_deltas),
        "mean_history_vs_local_margin_reference_minus_random":
            fmean(margin_deltas) if margin_deltas else None,
        "random_wrong_reference_correct": helped,
        "random_correct_reference_wrong": harmed,
    }


def summarize(items, predictions, labels):
    """Score normalized 28-choice log probabilities, keyed by item ID then condition."""
    label_ids = {label: i for i, label in enumerate(labels)}
    ids = {item["id"] for item in items}
    if len(label_ids) != 28 or len(labels) != 28:
        raise ValueError("Expected 28 distinct labels")
    if not items or len(ids) != len(items) or ids != predictions.keys():
        raise ValueError("Each evaluated target must have its own prediction")
    top1 = {}
    for uid, by_condition in predictions.items():
        if set(by_condition) != set(CONDITIONS):
            raise ValueError(f"{uid}: all three conditions are required")
        top1[uid] = {}
        for condition, logp in by_condition.items():
            if len(logp) != len(labels) or not all(math.isfinite(x) and x <= 0 for x in logp):
                raise ValueError(f"{uid}/{condition}: invalid log probabilities")
            if abs(sum(math.exp(x) for x in logp) - 1.0) > 1e-5:
                raise ValueError(f"{uid}/{condition}: expected probabilities normalized over labels")
            top1[uid][condition] = labels[max(range(len(labels)), key=logp.__getitem__)]

    def measure(scope, condition, vote, judge):
        pairs = []
        for item in scope:
            answer = item["gold"][vote] if vote == "control" else item["gold"][vote][judge]
            if answer == "abstain":
                continue
            if answer not in label_ids:
                raise ValueError(f"{item['id']}: unknown {vote}/{judge} label {answer!r}")
            pairs.append((answer, top1[item["id"]][condition]))
        return _classification(pairs, labels)

    classification = {}
    for judge in ("sol", "gemini"):
        classification[judge] = {
            "local_vs_local": measure(items, "local", "local", judge),
            "reference_vs_history": measure(items, "reference", "history", judge),
            "random_vs_history": measure(items, "random", "history", judge),
            "local_vs_history": measure(items, "local", "history", judge),
        }
    classification["sol"]["random_vs_control"] = measure(items, "random", "control", "sol")
    valid = [item for item in items if item["gold"]["history"]["sol"] in label_ids]
    changed = [item for item in valid if item["gold"]["local"]["sol"] in label_ids
               and item["gold"]["local"]["sol"] != item["gold"]["history"]["sol"]]
    agreed = [item for item in valid
              if item["gold"]["history"]["sol"] == item["gold"]["history"]["gemini"]]
    agreed_ids = {item["id"] for item in agreed}
    classification["reference_vs_joint_history"] = measure(agreed, "reference", "history", "sol")
    subsets = {"all": valid, "sol_changed": changed,
               "sol_changed_history_agreed": [item for item in changed if item["id"] in agreed_ids]}
    return {
        "soft_history": _soft_history(items, predictions, label_ids),
        "classification": classification,
        "paired_history_sol": {
            name: _paired(scope, predictions, top1, label_ids) for name, scope in subsets.items()
        },
    }
