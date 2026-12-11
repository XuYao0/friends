"""Single-A100 preflight using real training inputs and the actual LoRA model."""
import gc
import time

import torch
import torch.nn.functional as F

from .policy import action_logps
from .reader import action_batch, chunks
from .training import gold


def timed(fn):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t = time.perf_counter()
    try:
        samples, tokens, extra = fn()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        return dict(seconds=elapsed, samples_s=samples / elapsed, tokens_s=tokens / elapsed,
                    peak_GiB=torch.cuda.max_memory_allocated() / 2**30, **extra)
    except torch.cuda.OutOfMemoryError:
        return {"oom": True}


def benchmark_batches(pipe):
    reader = pipe.reader(train=True)
    ranked = sorted(pipe.train, key=lambda r: len(r["target"]) + sum(map(len, r["context"])))
    rows = [ranked[i * (len(ranked) - 1) // 31] for i in range(32)]
    # Prime kernels, include both ends of the training length distribution.
    reader.traces(rows[:1], pipe.index, "fixed", True)
    capacity = torch.cuda.get_device_properties(0).total_memory / 2**30
    measurements = {"generate": {}, "train": {}}
    generated = []

    def generation():
        nonlocal generated
        generated = reader.traces(rows, pipe.index, "fixed", True)
        if not all(t.sequence[-1] == reader.end[0] for t in generated):
            raise RuntimeError("Classification boundary lost")
        return len(rows), sum(len(t.reasoning.response) for t in generated), {
            "closed": sum(t.closed for t in generated)}

    for size in (4, 8, 16, 32):
        reader.batch = size
        stats = timed(generation)
        measurements["generate"][size] = stats
        print("benchmark generation", size, stats, flush=True)
        if stats.get("oom"):
            break

    def training(size):
        # Longest inputs; include backward through both the classifier and vocabulary head.
        traces = sorted(generated, key=lambda t: len(t.sequence), reverse=True)[:8]
        answers = {r["id"]: r for r in rows}
        for part in chunks(traces, size):
            y = gold(reader, [answers[t.uid] for t in part], pipe.targets)
            loss = F.cross_entropy(reader.logits(part), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite classifier loss")
            loss.backward()
            args = action_batch([t.reasoning for t in part], reader.pad_id, reader.device)
            nll = -action_logps(reader.model, *args).sum() / args[2].sum()
            if not torch.isfinite(nll):
                raise FloatingPointError("Nonfinite policy loss")
            nll.backward()
            torch.nn.utils.clip_grad_norm_(reader.model.parameters(), 1.0, error_if_nonfinite=True)
            reader.model.zero_grad(set_to_none=True)
            reader.head.zero_grad(set_to_none=True)
        return len(traces), sum(len(t.sequence) for t in traces), {}

    if not generated:
        raise RuntimeError("Cannot generate at batch=4. Inspect GPU memory.")
    for size in (1, 2, 4, 8):
        stats = timed(lambda: training(size))
        measurements["train"][size] = stats
        print("benchmark train", size, stats, flush=True)
        if stats.get("oom"):
            break

    def pick(mode, rate):
        # Hold room for a second 4B reference/reader, optimizer, and longer sampled actions.
        valid = {k: v[rate] for k, v in measurements[mode].items()
                 if not v.get("oom") and v["peak_GiB"] < 0.68 * capacity}
        if not valid:
            raise RuntimeError(f"No {mode} batch left space for a second model")
        return max(valid, key=valid.get)

    return dict(micro=pick("train", "samples_s"), generate_batch=pick("generate", "tokens_s"),
                gpu=torch.cuda.get_device_name(0), capacity_GiB=capacity,
                measurements=measurements, train_ids=[r["id"] for r in rows])
