"""Differentiable scores for Qwen3 trajectories and the 28-way emotion head."""

import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _decode(model, input_ids, attention_mask):
    # PEFT injects LoRA into the decoder's projections in place.
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
    ).last_hidden_state
    return base, hidden


def action_logps(model, input_ids, attention_mask, action_mask, temperature=1.0):
    """Return B x T log probabilities at sampled token positions, zero elsewhere.

    The caller marks sampled actions only. Prompts, forced tokens and tool replies
    condition later actions but have no policy loss of their own.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if input_ids.shape != action_mask.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("token and mask shapes must match")
    base, hidden = _decode(model, input_ids, attention_mask)
    attention = attention_mask.bool()
    # Hidden state t predicts token t+1. Token zero has no predictor.
    valid = action_mask[:, 1:].bool() & attention[:, 1:] & attention[:, :-1]
    rows, predictors = valid.nonzero(as_tuple=True)
    states = hidden[rows, predictors]
    result = hidden.new_zeros(input_ids.shape, dtype=torch.float32)
    if rows.numel() == 0:
        return result + states.float().sum()
    targets = input_ids[rows, predictors + 1]

    def score(chunk, ids):
        logits = base.lm_head(chunk).float() / temperature
        return -F.cross_entropy(logits, ids, reduction="none")

    # Recompute each large vocabulary projection in backward so the saved
    # activations scale with hidden size even for long multi-turn trajectories.
    values = []
    for chunk, ids in zip(states.split(128), targets.split(128), strict=True):
        if torch.is_grad_enabled() and states.requires_grad:
            values.append(checkpoint(score, chunk, ids, use_reentrant=False))
        else:
            values.append(score(chunk, ids))
    result[rows, predictors + 1] = torch.cat(values)
    return result


def head_logits(model, head, input_ids, attention_mask):
    """Apply a linear classifier to the last real token of each right-padded row."""
    _, hidden = _decode(model, input_ids, attention_mask)
    last = attention_mask.long().sum(-1) - 1
    rows = torch.arange(len(input_ids), device=input_ids.device)
    return head(hidden[rows, last].to(head.weight.dtype)).float()


def advantages(rewards, eps=1e-6):
    """Standardize rewards within each prompt group using population variance."""
    rewards = rewards.float()
    std, mean = torch.std_mean(rewards, dim=-1, correction=0, keepdim=True)
    return (rewards - mean) / (std + eps)


def grpo_loss(logps, old, ref, mask, adv, *, beta=0.04, clip=0.2, weights=None):
    """Clipped policy loss plus k3 KL, equally weighting trajectories.

    A trajectory with no sampled action contributes zero to the batch mean.
    """
    if logps.shape != old.shape or logps.shape != ref.shape or logps.shape != mask.shape:
        raise ValueError("log probabilities and mask must have the same shape")
    if adv.shape != (logps.shape[0],):
        raise ValueError("expected one advantage per trajectory")
    mask = mask.bool()
    current = logps.float().masked_fill(~mask, 0)
    rollout = old.detach().float().masked_fill(~mask, 0)
    reference = ref.detach().float().masked_fill(~mask, 0)
    advantage = adv.detach().to(current)[:, None]
    # Cap only the exponential tails to keep extreme log ratios finite in FP32.
    ratio = (current - rollout).clamp_max(30).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    delta = (reference - current).clamp_max(30)
    kl = delta.expm1() - delta
    loss = (beta * kl - surrogate).masked_fill(~mask, 0)
    trajectory = loss.sum(-1) / mask.sum(-1).clamp_min(1)
    if weights is None:
        return trajectory.mean()
    if weights.shape != trajectory.shape:
        raise ValueError("Expected one global weight per trajectory")
    return (trajectory * weights).sum()
