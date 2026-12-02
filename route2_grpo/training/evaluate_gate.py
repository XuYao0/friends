"""Paired train-OOF memory gate. All logarithms are natural and F1 is on [0, 1]."""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import random
import sys

FRIENDS = Path(__file__).resolve().parents[2]
if str(FRIENDS) not in sys.path:
    sys.path.insert(0, str(FRIENDS))

from memory_engine.prompts import EMOTIONS
from route2_grpo.protocol.episode_manifest import digest, file_hash, read_json, require, write_json
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl
from route2_grpo.training.infer_recognizer_oof import _group_counts
from route2_grpo.training.train_scorer import _metrics_from_group_picks, _summarize_bootstrap_samples

PAIR_FIELDS = ("fold", "episode_group", "gold_emotion", "exp014_needs_long_history")
DELTAS = ("delta_w_f1", "delta_m_f1", "delta_acc")


def _index(rows):
    index = {}
    for row in rows:
        sid = row["sample_id"]
        require(isinstance(sid, str) and sid and sid not in index, f"Missing or duplicate sample_id: {sid}")
        require(type(row["fold"]) is int and row["fold"] in (0, 1, 2)
                and isinstance(row["episode_group"], str) and row["episode_group"]
                and row["gold_emotion"] in EMOTIONS and type(row["exp014_needs_long_history"]) is bool,
                f"Invalid OOF metadata: {sid}")
        index[sid] = row
    require(index, "Empty OOF")
    return index


def _align(reference, rows):
    other = _index(rows)
    require(other.keys() == reference.keys(), "Paired OOF sample_id coverage mismatch")
    for sid, row in reference.items():
        for field in PAIR_FIELDS:
            require(row[field] == other[sid][field], f"Paired {field} mismatch: {sid}")
    return [other[sid] for sid in reference]


def _distribution(row):
    logs = row["log_probs"]
    require(len(logs) == len(EMOTIONS) and all(math.isfinite(x) and x <= 0 for x in logs)
            and math.isclose(sum(math.exp(x) for x in logs), 1., abs_tol=2e-5),
            f"Invalid seven-class log_probs: {row['sample_id']}")
    gold = logs[EMOTIONS.index(row["gold_emotion"])]
    require(math.isclose(gold, row["gold_log_prob"], abs_tol=1e-5) and row["pred_emotion"] in EMOTIONS,
            f"Inconsistent scorer output: {row['sample_id']}")
    return logs


def _slice_stats(pairs, episodes, iterations, seed):
    # Sample whole episodes with replacement. Retain empty episodes in a slice's
    # sampling frame, and count bootstrap replicates with no observations separately.
    by_episode = defaultdict(list)
    for pair in pairs:
        by_episode[pair[0]["episode_group"]].append(pair)
    if not pairs:
        return {"count": 0, "num_episode_groups": 0, "bootstrap_valid": 0,
                **dict.fromkeys(("d_fair", *DELTAS, "kl_mem_dialog", "kl_dialog_mem"))}
    groups = [by_episode[key] for key in episodes]
    sizes = [len(g) for g in groups]
    diffs = [math.fsum(p[2] for p in g) for g in groups]
    counts = [list(zip(*(_group_counts([pair[j] for pair in g]) for g in groups))) for j in (0, 1)]
    same_preds = counts[0] == counts[1]

    def metrics(picks, n):
        d = sum(diffs[i] for i in picks) / n
        if same_preds:
            return d, 0., 0., 0.
        mem, dia = (_metrics_from_group_picks(picks, *table) for table in counts)
        return (d, *(mem[j] - dia[j] for j in range(3)))

    population = range(len(episodes))
    point = metrics(population, len(pairs))
    samples = [[] for _ in point]
    rng = random.Random(seed)
    for _ in range(iterations):
        picks = rng.choices(population, k=len(episodes))
        n = sum(sizes[i] for i in picks)
        if n:
            for values, x in zip(samples, metrics(picks, n), strict=True):
                values.append(x)
    require(samples[0], "No nonempty bootstrap replicates for slice")
    stats = {name: _summarize_bootstrap_samples(value, values)
             for name, value, values in zip(("d_fair", *DELTAS), point, samples, strict=True)}
    d = samples[0]
    below = sum(x <= 0 for x in d) / len(d)
    above = sum(x >= 0 for x in d) / len(d)
    stats["d_fair"].update(p_boot_le_zero=below, p_two_sided=min(1., 2 * min(below, above)))
    return dict(count=len(pairs), num_episode_groups=sum(n > 0 for n in sizes), bootstrap_valid=len(d),
                kl_mem_dialog=math.fsum(p[3] for p in pairs) / len(pairs),
                kl_dialog_mem=math.fsum(p[4] for p in pairs) / len(pairs), **stats)


def _power(stats, episodes, test_episodes):
    result = {}
    for label, key in (("NLL", "d_fair"), ("WF1", "delta_w_f1")):
        se = stats[key]["bootstrap_std"]
        se_129 = se * math.sqrt(episodes / 129)
        test_se = se_129 * math.sqrt(129 / test_episodes)
        result[label] = dict(se_observed=se, se_129=se_129, se_test=test_se,
                             mde_129=2.8 * se_129, mde_test=2.8 * test_se,
                             mde_holm_129=3.22 * se_129, mde_holm_test=3.22 * test_se)
        result[label][f"se_{test_episodes}"] = test_se
    return dict(observed_episodes=episodes, test_episodes=test_episodes, power=.8, alpha=.05,
                holm_first_alpha=.05 / 3, multiplier=2.8, holm_multiplier=3.22, **result)


def _loo_signals(summary):
    """Read Step 5's decisions, or its variance threshold and 32-scene effect CI."""
    require(isinstance(summary, dict), "Step 5 LOO summary must be a JSON object")
    near_zero = summary.get("loo_near_zero")
    headroom = summary.get("significant_headroom")
    require(all(x is None or type(x) is bool for x in (near_zero, headroom)), "Invalid Step 5 decision flags")
    if near_zero is None and "loo_variance" in summary:
        variance = summary["loo_variance"]
        threshold = summary.get("loo_variance_threshold")
        require(math.isfinite(variance) and variance >= 0, "Invalid LOO variance")
        if threshold is not None:
            require(math.isfinite(threshold) and threshold >= 0, "Invalid LOO variance threshold")
            near_zero = variance <= threshold
        elif variance == 0:
            near_zero = True
    if headroom is None and "headroom_32" in summary:
        interval = summary["headroom_32"]
        low, high = interval["ci_95_low"], interval["ci_95_high"]
        require(math.isfinite(low) and math.isfinite(high) and low <= high, "Invalid 32-scene headroom interval")
        headroom = low > 0
    return near_zero, headroom


def evaluate_gate(memory_rows, dialog_rows, *, recognizer_rows=None, m1_indep_rows=None,
                  step5_loo_summary=None, bootstrap_iters=10000, seed=42, green_threshold=.01, test_episodes=37):
    require(bootstrap_iters >= 2 and test_episodes > 0 and math.isfinite(green_threshold), "Invalid gate settings")
    memory = _index(memory_rows)
    # The original MELD split encoded in the ID differs from the project episode split.
    # Derived from the verified 024 train_gold_vault.json, independent of OOF row order.
    if any(sid.startswith("MELD:") for sid in memory):
        identity = sorted((sid, r["fold"], r["gold_emotion"]) for sid, r in memory.items())
        require(digest(identity) == "a6f101ebc2d452bfecd9aba42240a1b6ebe83694cd3909758d9a94bd2c76c218",
                "Expected the complete frozen Scheme A train_all OOF population")
        require(len({r["episode_group"] for r in memory.values()}) == 129, "Expected 129 training episodes")
    dialog = _align(memory, dialog_rows)
    episode_fold = {}
    pairs = []
    for mem, dia in zip(memory.values(), dialog, strict=True):
        episode = mem["episode_group"]
        require(episode_fold.setdefault(episode, mem["fold"]) == mem["fold"], f"Episode spans folds: {episode}")
        m, d = _distribution(mem), _distribution(dia)
        diff = mem["gold_log_prob"] - dia["gold_log_prob"]
        kl_md = math.fsum(math.exp(x) * (x - y) for x, y in zip(m, d))
        kl_dm = math.fsum(math.exp(y) * (y - x) for x, y in zip(m, d))
        pairs.append((mem, dia, diff, kl_md, kl_dm))

    episodes = sorted(episode_fold)
    def summarize(rows, frame=episodes):
        return _slice_stats(rows, frame, bootstrap_iters, seed)

    overall = summarize(pairs)
    by_fold = {str(f): summarize([p for p in pairs if p[0]["fold"] == f],
                                 [ep for ep in episodes if episode_fold[ep] == f]) for f in range(3)}
    subsets = defaultdict(list)
    for p in pairs:
        neutral = "neutral" if p[0]["gold_emotion"] == "neutral" else "non_neutral"
        history = p[0]["exp014_needs_long_history"]
        subsets["gold_" + neutral].append(p)
        subsets["exp014_positive" if history else "exp014_negative"].append(p)
        if history:
            subsets["exp014_positive_" + neutral].append(p)
    slices = {k: summarize(subsets[k]) for k in ("gold_neutral", "gold_non_neutral", "exp014_positive",
              "exp014_negative", "exp014_positive_neutral", "exp014_positive_non_neutral")}

    scores = {}
    for key, data in (("recognizer", recognizer_rows), ("m1_indep", m1_indep_rows)):
        if data is not None:
            aligned = _align(memory, data)
            counts = _group_counts(aligned)
            scores[key] = _metrics_from_group_picks([0], *[[x] for x in counts])[0]
    wins = len(scores) < 2 or scores["recognizer"] > scores["m1_indep"]
    pos = sum(s["count"] > 0 and s["d_fair"]["point_estimate"] > 0 for s in by_fold.values())
    d = overall["d_fair"]
    point, low, high = (d[k] for k in ("point_estimate", "ci_95_low", "ci_95_high"))
    reasons = [f"Overall D_fair {point:.6f} nat/turn (95% CI {low:.6f} to {high:.6f}, "
               f"green threshold {green_threshold:g}). Positive folds: {pos}/3."]
    if len(scores) == 2:
        reasons.append(f"OOF W-F1: two-step {scores['recognizer']:.6f}, M1_indep {scores['m1_indep']:.6f}.")
    else:
        reasons.append("Optional paired recognizer W-F1 comparison unavailable.")
    nonneutral = slices["gold_non_neutral"]["d_fair"]
    if nonneutral:
        reasons.append(f"Non-neutral D_fair 95% upper bound: {nonneutral['ci_95_high']:.6f}.")
    loo_flat = step5_loo_summary is None
    if step5_loo_summary is not None:
        # Step 5 owns its variance threshold and headroom significance test.
        # Missing evidence cannot satisfy the optional RED condition.
        near_zero, headroom = _loo_signals(step5_loo_summary)
        loo_flat = near_zero is True and headroom is False
        reasons.append(f"Step 5 LOO near zero: {near_zero}; significant headroom: {headroom}.")
    if point >= green_threshold and low > 0 and pos >= 2 and wins:
        decision = "GREEN"
    elif high <= 0 and nonneutral and nonneutral["ci_95_high"] <= 0 and loo_flat:
        decision = "RED"
    else:
        decision = "YELLOW"
        reasons.append("Proceed with the 64-group Writer GRPO pilot.")
    return dict(decision=decision, reasons=reasons, overall=overall, by_fold=by_fold, slices=slices,
                bootstrap=dict(unit="episode_group", paired=True, iterations=bootstrap_iters, seed=seed,
                               interval="percentile", p_two_sided="twice the smaller inclusive sign-tail, capped at 1"),
                power=_power(overall, len(episodes), test_episodes), recognizer_weighted_f1=scores,
                green_threshold=green_threshold, step5_loo_summary=step5_loo_summary)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory-oof", required=True, type=Path)
    p.add_argument("--dialog-oof", required=True, type=Path)
    p.add_argument("--recognizer-oof", type=Path)
    p.add_argument("--m1-indep-oof", type=Path)
    p.add_argument("--step5-loo-summary", type=Path, help="Step 5 flags (loo_near_zero, significant_headroom), or loo_variance, "
                        "loo_variance_threshold and headroom_32 with ci_95_low/high")
    p.add_argument("--out-json", required=True, type=Path)
    p.add_argument("--bootstrap-iters", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--green-threshold", type=float, default=.01)
    p.add_argument("--test-episodes", type=int, default=37)
    args = p.parse_args(argv)
    report = evaluate_gate(iter_jsonl(args.memory_oof), iter_jsonl(args.dialog_oof),
                           recognizer_rows=iter_jsonl(args.recognizer_oof) if args.recognizer_oof else None,
                           m1_indep_rows=iter_jsonl(args.m1_indep_oof) if args.m1_indep_oof else None,
                           step5_loo_summary=read_json(args.step5_loo_summary) if args.step5_loo_summary else None,
                           bootstrap_iters=args.bootstrap_iters, seed=args.seed,
                           green_threshold=args.green_threshold, test_episodes=args.test_episodes)
    inputs = (args.memory_oof, args.dialog_oof, args.recognizer_oof, args.m1_indep_oof, args.step5_loo_summary)
    require(all(args.out_json.resolve() != path.resolve() for path in inputs if path), "Output would replace an input")
    report["inputs"] = {key: {"path": str(path), "sha256": file_hash(path)}
                        for key, path in zip(("memory", "dialog", "recognizer", "m1_indep", "loo"), inputs) if path}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out_json, report)
    print(f"{report['decision']}  {report['reasons'][0]}")


if __name__ == "__main__":
    main()
