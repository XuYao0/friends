"""Sparse counterfactual sums and Dr. GRPO group centering, in nats."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

from memory_engine.prompts import EMOTIONS
from route2_grpo.retrieval.prefix_index import CounterfactualDiff
from route2_grpo.rewards.source_checks import SourceCheckResult

type RewardScope = Literal["full_bank_sparse", "old_hits_only", "single_target", "binary_01"]
type LogProbs = float | Sequence[float] | Mapping[str, float]


@dataclass(frozen=True)
class CandidateRewardResult:
    hard_failed: bool
    s_cf: float
    r_cf_per_query: float
    raw_reward: float
    s_cf_neutral: float
    s_cf_non_neutral: float
    changed_neutral_count: int
    changed_non_neutral_count: int
    mean_delta_kl: float | None


@dataclass(frozen=True)
class GroupRewardSummary:
    final_rewards: list[float]
    advantages: list[float]
    skip_update: bool


def _vector(value):
    if isinstance(value, Mapping):
        value = [value[e] for e in EMOTIONS]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, str)):
        if len(value) != len(EMOTIONS) or not all(math.isfinite(v) for v in value):
            raise ValueError("expected seven finite log probabilities in MELD order")
        if not math.isclose(sum(math.exp(v) for v in value), 1., rel_tol=1e-4):
            raise ValueError("seven-class log probabilities must be normalized")
        return value
    return None


def _kl(p, q):
    return math.fsum(math.exp(x) * (x-y) for x, y in zip(p, q))


def compute_candidate_outcome_reward(diff: CounterfactualDiff, new_log_probs: Mapping[str, LogProbs],
                                     baseline_log_probs: Mapping[str, LogProbs],
                                     query_meta: Mapping[str, Mapping[str, Any]], check: SourceCheckResult,
                                     *, total_queries: int = 9638, lambda_fact: float = .1,
                                     scope: RewardScope = "full_bank_sparse", target_sample_id: str | None = None,
                                     membership_churn_weight: float = 1., new_preds: Mapping[str, str] | None = None,
                                     baseline_preds: Mapping[str, str] | None = None) -> CandidateRewardResult:
    """With vectors, report KL(new || baseline). If dialog_log_probs are supplied for
    each scoped item, report KL(new || dialog) - KL(baseline || dialog) instead.
    Scalars represent the log probability of that sample's gold emotion.
    """
    if total_queries <= 0 or not 0 <= membership_churn_weight <= 1 or not math.isfinite(lambda_fact) or lambda_fact < 0:
        raise ValueError("invalid reward scale")
    if scope not in ("full_bank_sparse", "old_hits_only", "single_target", "binary_01"):
        raise ValueError(f"unknown reward scope {scope}")
    if check.hard_failed:
        return CandidateRewardResult(True, 0., 0., 0., 0., 0., 0, 0, None)
    if scope == "single_target" and target_sample_id is None:
        raise ValueError("single_target requires target_sample_id")
    if scope == "binary_01" and (new_preds is None or baseline_preds is None):
        raise ValueError("binary_01 requires both prediction maps")
    neutral, other, kls = [], [], []
    kl_modes = set()
    for item in diff.changed_items:
        sid, kind = item.sample_id, item.change_kind
        if scope == "single_target" and sid != target_sample_id:
            continue
        if scope == "old_hits_only" and kind not in ("drop", "still_hit"):
            continue
        meta = query_meta[sid]
        gold = meta.get("gold_emotion", meta.get("gold"))
        if gold not in EMOTIONS:
            raise ValueError(f"missing or invalid gold emotion for {sid}")
        if scope == "binary_01":
            delta = int(new_preds[sid] == gold) - int(baseline_preds[sid] == gold)
        if scope != "binary_01" or (sid in new_log_probs and sid in baseline_log_probs):
            new, old = new_log_probs[sid], baseline_log_probs[sid]
            a, b = _vector(new), _vector(old)
            if (a is None) != (b is None):
                raise ValueError(f"inconsistent log probability shapes for {sid}")
            if a is not None:
                dialog = _vector(meta.get("dialog_log_probs"))
                kl_modes.add(dialog is None)
                kls.append(_kl(a, b) if dialog is None else _kl(a, dialog) - _kl(b, dialog))
                new, old = a[EMOTIONS.index(gold)], b[EMOTIONS.index(gold)]
            if scope != "binary_01":
                delta = new - old
        if not math.isfinite(delta):
            raise ValueError(f"nonfinite reward delta for {sid}")
        if kind in ("new", "drop"):
            delta *= membership_churn_weight
        (neutral if gold == "neutral" else other).append(delta)
    if len(kl_modes) > 1:
        raise ValueError("inconsistent dialog reference for KL ledger")
    sn, so = math.fsum(neutral), math.fsum(other)
    total = sn + so
    return CandidateRewardResult(False, total, total / total_queries, total - lambda_fact * check.soft_penalty,
                                 sn, so, len(neutral), len(other), math.fsum(kls)/len(kls) if kls else None)


def score_writer_group(results: Sequence[CandidateRewardResult]) -> GroupRewardSummary:
    valid = [r.raw_reward for r in results if not r.hard_failed]
    floor = min(0., min(valid, default=0.)) - 1.
    rewards = [floor if r.hard_failed else r.raw_reward for r in results]
    if not valid or min(rewards) == max(rewards):
        return GroupRewardSummary(rewards, [0.]*len(rewards), True)
    mean = math.fsum(rewards) / len(rewards)
    return GroupRewardSummary(rewards, [r - mean for r in rewards], False)
