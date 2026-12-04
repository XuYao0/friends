"""Paired deterministic decoding and episode-level comparisons for Qwen3."""

from collections import Counter

import numpy as np

from .data import EMOTIONS, parse, prompt

LABELS = list(EMOTIONS)


def predictions(model, tokenizer, rows, memory, max_new_tokens, batch_size):
    import torch

    model.eval()
    result = []
    previous_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            texts = [prompt(tokenizer, row, memory) for row in chunk]
            batch = tokenizer(
                texts,
                padding=True,
                add_special_tokens=False,
                return_token_type_ids=False,
                return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                tokens = model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
            replies = tokenizer.batch_decode(tokens[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
            for row, reply in zip(chunk, replies, strict=True):
                record = {k: row[k] for k in ("sample_id", "episode_group", "gold_emotion", "has_memory")}
                result.append(dict(record, raw=reply, prediction=parse(reply)))
    finally:
        tokenizer.padding_side = previous_side
    return result


def confusion(rows):
    matrix = np.zeros((7, 8), dtype=np.int64)  # final column is invalid output
    for r in rows:
        pred = r["prediction"]
        matrix[LABELS.index(r["gold_emotion"]), LABELS.index(pred) if pred in LABELS else 7] += 1
    return matrix


def f1_scores(cm):
    gold = cm.sum(axis=-1)
    predicted = cm[..., :7].sum(axis=-2)
    tp = cm[..., :7].diagonal(axis1=-2, axis2=-1)
    return 2 * tp / np.maximum(gold + predicted, 1)


def weighted(cm):
    support = cm.sum(axis=-1)
    return (f1_scores(cm) * support).sum(axis=-1) / np.maximum(support.sum(axis=-1), 1)


def metrics(rows):
    cm = confusion(rows)
    return {
        "n": len(rows),
        "accuracy": float(cm.trace() / len(rows)),
        "weighted_f1": float(weighted(cm)),
        "per_class_f1": dict(zip(LABELS, f1_scores(cm).tolist())),
        "invalid": int(cm[:, 7].sum()),
    }


def paired_report(runs, iterations=10000):
    """runs[(seed, stage, condition)] contains the complete, aligned Fold 0."""
    ids = None
    keyed = {}
    for key, rows in runs.items():
        by_id = {r["sample_id"]: r for r in rows}
        identity = {sid: (r["episode_group"], r["gold_emotion"], r["has_memory"]) for sid, r in by_id.items()}
        if len(by_id) != len(rows) or (ids is not None and ids != identity):
            raise ValueError(f"Unpaired evaluation rows: {key}")
        ids, keyed[key] = identity, by_id
    seeds = sorted({key[0] for key in runs})
    episodes = sorted({v[0] for v in ids.values()})
    rng = np.random.default_rng(42)
    draws = rng.multinomial(len(episodes), [1 / len(episodes)] * len(episodes), size=iterations)
    report = {}
    for subset in ("with_actual_memory", "full_fold"):
        samples = [sid for sid, (_, _, memory) in ids.items() if memory or subset == "full_fold"]
        per_seed, deltas, points = {}, {}, {}
        for seed in seeds:
            per_seed[seed] = {}
            for stage in ("sft", "grpo"):
                both, boot, scores = {}, {}, {}
                for condition in ("memory", "dialogue"):
                    rows = [keyed[seed, stage, condition][s] for s in samples]
                    both[condition] = rows
                    blocks = np.stack(
                        [confusion([r for r in rows if r["episode_group"] == g]) for g in episodes]
                    )
                    boot[condition] = weighted((draws @ blocks.reshape(len(episodes), -1)).reshape(-1, 7, 8))
                    scores[condition] = metrics(rows)
                changes = Counter(
                    (a["prediction"] == a["gold_emotion"], b["prediction"] == b["gold_emotion"])
                    for a, b in zip(both["dialogue"], both["memory"], strict=True)
                )
                points[seed, stage] = 100 * (
                    scores["memory"]["weighted_f1"] - scores["dialogue"]["weighted_f1"]
                )
                deltas[seed, stage] = 100 * (boot["memory"] - boot["dialogue"])
                per_seed[seed][stage] = {
                    "scores": scores,
                    "difference_pp": points[seed, stage],
                    "corrected": changes[False, True],
                    "regressed": changes[True, False],
                }
        summary = {}
        for stage in ("sft", "grpo", "grpo_minus_sft"):

            def values(table, stage):
                if stage == "grpo_minus_sft":
                    return [table[s, "grpo"] - table[s, "sft"] for s in seeds]
                return [table[s, stage] for s in seeds]

            distribution = np.mean(values(deltas, stage), axis=0)
            summary[stage] = {
                "mean_pp": float(np.mean(values(points, stage))),
                "episode_ci95_pp": np.quantile(distribution, [0.025, 0.975]).tolist(),
            }
        report[subset] = {
            "n": len(samples),
            "episode_count": len(episodes),
            "per_seed": per_seed,
            "mean": summary,
        }
    return report
