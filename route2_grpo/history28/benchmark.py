"""GPU 0 batch calibration on disposable adapters. No optimizer or checkpoint writes."""
from __future__ import annotations

import gc
import time

import torch
import torch.nn.functional as F

from .generation import action_batch, batches, decode, generate
from .policy import action_logps
from .retrieval import Index, parse_query


_GIB = 2**30
# Leave space on the policy GPU for two frozen BF16 4B copies, Adam states,
# and longer sampled completions. Never count another GPU's memory as available.
_RESERVE_GIB = 24
_ROLES = ("writer", "retriever", "reader")


def _sample(lengths, count):
    """Evenly spaced length quantiles, including the shortest and longest item."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    if not order:
        raise ValueError("Empty benchmark training pool")
    n = min(count, len(order))
    return [order[i * (len(order) - 1) // max(n - 1, 1)] for i in range(n)]


def _reader_inputs(pipe, reader):
    summaries = pipe.teachers["writer"]
    index = Index(pipe.scenes, {s["id"]: summaries[s["id"]]["final"] if s["id"] in summaries
                                else "SKIP" for s in pipe.scenes})
    cards, lengths = [], []
    for row in pipe.train:
        query = parse_query(pipe.teachers["retriever"][row["id"]]["final"])
        cards.append(index.search(row, query))
        lengths.append(len(reader.encode(row, cards[-1])))
    return cards, lengths


def _timed(fn, modules):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(0)
    free, _ = torch.cuda.mem_get_info(0)
    available = (free + torch.cuda.memory_reserved(0)) / _GIB
    torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    try:
        n, tokens, detail = fn()
        torch.cuda.synchronize(0)
        seconds = time.perf_counter() - start
        stats = dict(seconds=seconds, samples=n, tokens=tokens, samples_s=n / seconds,
                     tokens_s=tokens / seconds, **detail)
    except torch.cuda.OutOfMemoryError:
        stats = {"oom": True}
    finally:
        for module in modules:
            module.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_reserved(0) / _GIB
    stats.update(peak_GiB=torch.cuda.max_memory_allocated(0) / _GIB,
                 peak_reserved_GiB=peak, available_GiB=available,
                 safe=not stats.get("oom") and peak + _RESERVE_GIB <= available)
    return stats


def _backward(lengths, size, budget, modules, loss_for):
    params = [p for module in modules for p in module.parameters() if p.requires_grad]
    losses, padded, widths = [], 0, []
    for indices in batches(lengths, size, budget):
        loss = loss_for(indices)
        losses.append(loss.detach())
        # Keep accumulated gradients resident through the next microbatch.
        (loss * (len(indices) / len(lengths))).backward()
        widths.append(len(indices))
        padded += len(indices) * max(lengths[i] for i in indices)
    if not torch.isfinite(torch.stack(losses)).all():
        raise FloatingPointError("Nonfinite benchmark loss")
    if not params or any(p.grad is None for p in params):
        raise RuntimeError("Missing benchmark gradients on trainable parameters")
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    for module in modules:
        module.zero_grad(set_to_none=True)
    return len(lengths), sum(lengths), dict(finite_gradients=True, grad_norm=float(norm),
                                           padded_tokens=padded, batch_sizes=widths)


def _generate(pipe, role, model, prompts, size, budget):
    limit, tok = pipe.limits[role], pipe.tok
    turns = generate(model, tok, prompts, sample=False, limit=limit, batch=size, token_budget=budget)
    stopped, valid, tokens = 0, 0, 0
    for prompt, turn in zip(prompts, turns, strict=True):
        response = turn.response
        if (turn.prompt != prompt or not 0 < len(response) <= limit
                or tok.eos_token_id in response[:-1]
                or (response[-1] != tok.eos_token_id and len(response) != limit)):
            raise RuntimeError(f"Invalid {role} generation boundary")
        tokens += len(response)
        stopped += response[-1] == tok.eos_token_id
        valid += decode(tok, turn, role)["valid"]
    n = len(prompts)
    return n, tokens, dict(prompt_tokens=sum(map(len, prompts)), limit=limit, stopped=stopped,
                           stop_rate=stopped / n, valid_rate=valid / n)


def _probe(pipe, role, candidates, results):
    reader = pipe.reader() if role == "reader" else None
    if reader is not None:
        model = reader.model
        cards, train_lengths = _reader_inputs(pipe, reader)
        prompt_lengths = train_lengths
        modules = [model, reader.head]
    else:
        model = pipe.make()
        turns = pipe.examples[role]
        prompt_lengths = [len(t.prompt) for t in turns]
        train_lengths = [len(t.prompt) + len(t.response) for t in turns]
        modules = [model]

    # Same data for every candidate, selected separately by training and prompt length.
    train = _sample(train_lengths, 16)
    forward = _sample(prompt_lengths, 32)
    lengths = [train_lengths[i] for i in train]
    inputs = [prompt_lengths[i] for i in forward]
    results["probes"][role] = dict(train_indices=train, train_lengths=lengths,
                                   forward_indices=forward, input_lengths=inputs)
    device = next(model.parameters()).device
    if device != torch.device("cuda:0") or not any(p.requires_grad for p in model.parameters()):
        raise RuntimeError(f"Expected a disposable trainable {role} adapter on GPU 0")

    def loss_for(indices):
        positions = [train[i] for i in indices]
        if reader is not None:
            rows = [pipe.train[i] for i in positions]
            y = torch.tensor([pipe.targets[r["id"]] for r in rows], device=device)
            return F.cross_entropy(reader.logits(rows, [cards[i] for i in positions]), y)
        args = action_batch([turns[i] for i in positions], pipe.tok.pad_token_id, device)
        logp = action_logps(model, *args)
        return -logp.sum() / args[2].sum()

    def inference(size, budget):
        if reader is None:
            prompts = [turns[i].prompt for i in forward]
            return _generate(pipe, role, model, prompts, size, budget)
        reader.batch, reader.token_budget = size, budget
        scores = reader.logprobs([pipe.train[i] for i in forward], [cards[i] for i in forward])
        if (scores.shape != (len(forward), 28) or not torch.isfinite(scores).all()
                or scores.logsumexp(-1).abs().max() > 1e-4):
            raise FloatingPointError("Invalid 28-way reader scores")
        return len(forward), sum(inputs), dict(normalized=True)

    for module in modules:
        module.train()
    _backward(lengths[:1], 1, lengths[0], modules, loss_for)
    for mode, choices in candidates.items():
        if mode == "generate":
            for module in modules:
                module.eval()
            if reader is None:
                generate(model, pipe.tok, [turns[forward[0]].prompt], sample=False,
                         limit=4, batch=1, token_budget=inputs[0] + 4)
            else:
                reader.logprobs([pipe.train[forward[0]]], [cards[forward[0]]])
        for size, budget in choices.items():
            if mode == "train":
                stats = _timed(lambda: _backward(lengths, size, budget, modules, loss_for), modules)
            else:
                stats = _timed(lambda: inference(size, budget), modules)
                widths = [n + pipe.limits.get(role, 0) for n in inputs]
                stats["batch_sizes"] = [len(group) for group in batches(widths, size, budget)]
            results["measurements"][mode][size][role] = stats
            print("benchmark", role, mode, size, budget, stats, flush=True)
            if stats.get("oom"):
                break


def benchmark_batches(pipe):
    """Choose one measured configuration per mode that fits all three roles."""
    # Permit a full singleton, then split groups by padded width. Generation
    # reserves the full response cap for every prompt, including GRPO rollouts.
    single = max(8192, max(len(t.prompt) + max(len(t.response), pipe.limits[role])
                           for role in ("writer", "retriever") for t in pipe.examples[role]))
    candidates = {
        "train": {n: max(single, 1536 * n) for n in (1, 2, 4, 8)},
        "generate": {n: max(single, 1280 * n) for n in (8, 16, 32)},
    }
    results = dict(gpu=torch.cuda.get_device_name(0), device=0, visible_gpus=torch.cuda.device_count(),
                   capacity_GiB=torch.cuda.get_device_properties(0).total_memory / _GIB,
                   reserve_GiB=_RESERVE_GIB, budgets=candidates, probes={},
                   measurements={mode: {n: {} for n in choices} for mode, choices in candidates.items()})
    for role in _ROLES:
        _probe(pipe, role, candidates, results)
        gc.collect()
        torch.cuda.empty_cache()

    for mode, batch_key, budget_key in (("train", "micro", "train_tokens"),
                                         ("generate", "generate_batch", "generate_tokens")):
        # Minimize total time for the same three fixed workloads, including
        # reader scoring. A failed or missing probe disqualifies the whole size.
        times = {n: sum(s["seconds"] for s in stats.values())
                 for n, stats in results["measurements"][mode].items()
                 if len(stats) == len(_ROLES) and all(s["safe"] for s in stats.values())}
        if not times:
            raise RuntimeError(f"No safe {mode} batch on GPU 0 with {_RESERVE_GIB} GiB headroom")
        size = min(times, key=times.get)
        results[batch_key], results[budget_key] = size, candidates[mode][size]
    return results
