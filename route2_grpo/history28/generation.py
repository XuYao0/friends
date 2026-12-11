"""One Qwen3 assistant turn. Only sampled tokens are policy actions."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import GenerationConfig

from .actions import parse_completion


@dataclass
class Turn:
    prompt: list[int]
    response: list[int]


def batches(lengths, size, token_budget, *, sort=True):
    """Yield original row positions, capping both padding and the number of sequences."""
    if min(size, token_budget) < 1:
        raise ValueError("Positive batch and token budget required")
    positions = range(len(lengths))
    if sort:
        positions = sorted(positions, key=lengths.__getitem__)
    current, width = [], 0
    for i in positions:
        if current and (len(current) == size or max(width, lengths[i]) * (len(current) + 1) > token_budget):
            yield current
            current, width = [], 0
        current.append(i)
        width = max(width, lengths[i])
    if current:
        yield current


def _pad(sequences, pad_id, device, *, left):
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        pos = width - len(seq) if left else 0
        ids[i, pos:pos + len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, pos:pos + len(seq)] = 1
    return ids.to(device), mask.to(device)


def action_batch(turns, pad_id, device):
    """Include the thought, closing tag, final action and one EOS in the loss."""
    if any(not t.prompt or not t.response for t in turns):
        raise ValueError("Empty prompt or response")
    ids, attention = _pad([t.prompt + t.response for t in turns], pad_id, device, left=False)
    boundary = torch.tensor([len(t.prompt) for t in turns], device=device)
    actions = attention.bool() & (torch.arange(ids.size(1), device=device) >= boundary[:, None])
    return ids, attention, actions


@torch.no_grad()
def generate(model, tok, prompts, *, sample, limit, batch, token_budget):
    """Untruncated full scenes. Temperature 1 and full support match action_logps."""
    if not prompts:
        return []
    lengths = [len(p) + limit for p in prompts]
    if max(lengths) > model.config.max_position_embeddings:
        raise ValueError("Scene and completion exceed Qwen3 context; no silent clipping")
    cfg = GenerationConfig(
        do_sample=sample, num_beams=1, use_cache=True, max_new_tokens=limit,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id, temperature=1.0, top_p=1.0, top_k=0 if sample else 50,
        repetition_penalty=1.0,
    )
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    result = [None] * len(prompts)
    try:
        for positions in batches(lengths, batch, token_budget):
            ids, mask = _pad([prompts[i] for i in positions], tok.pad_token_id, device, left=True)
            seq = model.generate(input_ids=ids, attention_mask=mask,
                                 generation_config=cfg, use_model_defaults=False)
            for i, answer in zip(positions, seq[:, ids.size(1):].tolist(), strict=True):
                if tok.eos_token_id in answer:
                    answer = answer[:answer.index(tok.eos_token_id) + 1]
                result[i] = Turn(prompts[i], answer)
    finally:
        model.train(was_training)
    return result


def decode(tok, turn, role):
    """Never index a thought. Preserve invalid output separately from an intentional SKIP."""
    if role not in ("writer", "retriever"):
        raise ValueError(role)
    record = dict(input_tokens=len(turn.prompt), output_tokens=len(turn.response),
                  raw=tok.decode(turn.response, skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False))
    key = "summary" if role == "writer" else "query"
    try:
        parsed = parse_completion(tok, turn.prompt, turn.response, role)
    except ValueError as exc:
        # Empty memory for deployment. Invalid rollouts get no policy update.
        record.update(valid=False, error=str(exc))
        record[key] = "SKIP" if role == "writer" else {"action": "SKIP"}
    else:
        record.update(valid=True)
        record[key] = parsed["action"]
    return record
