"""Compare batch sizes on identical real inputs on the allocated GPU."""

import gc
from time import perf_counter

import torch


def representatives(ordered, count):
    return [ordered[i * (len(ordered) - 1) // (count - 1)] for i in range(count)]


def fastest(candidates, measure, units):
    stats = []
    for size in candidates:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = perf_counter()
        try:
            work = measure(size)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            print(f"batch={size} OOM", flush=True)
            break
        elapsed = perf_counter() - start
        rate = work / elapsed
        peak = torch.cuda.max_memory_allocated() / 2**30
        stats.append(dict(batch=size, rate=rate, peak_GiB=peak))
        print(f"batch={size} {rate:.1f} {units}/s  peak={peak:.1f} GiB", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    if not stats:
        raise RuntimeError("Insufficient free GPU memory for the minimum batch")
    size = max(stats, key=lambda stat: stat["rate"])["batch"]
    print(f"Selected batch={size}", flush=True)
    return size, stats
