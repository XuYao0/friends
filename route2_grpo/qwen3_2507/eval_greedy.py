"""Length-bucketed HF generation, restartable per batch on one or two replicas."""

import argparse
import gc
import inspect
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from peft import PeftModel
from transformers import AutoModelForCausalLM, GenerationConfig

from route2_grpo.qwen3.data import fingerprint, read_rows
from route2_grpo.qwen3_thinking.performance import fastest, representatives
from .common import bind, frozen, load, save, save_rows, signature, token_limit, tokenizer, valid_files
from .metrics import scores
from .prepare_data import half_test
from .protocol import FORMATS, decode, parse, prefix


class Decoder:
    def __init__(self, model, adapter, device):
        self.tok = tokenizer(model)
        self.tok.padding_side = "left"
        net = AutoModelForCausalLM.from_pretrained(
            model,
            local_files_only=True,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        self.net = (PeftModel.from_pretrained(net, adapter) if adapter else net).to(device).eval()
        self.device = device
        eos = net.generation_config.eos_token_id or self.tok.eos_token_id
        self.stops = {eos} if isinstance(eos, int) else set(eos)
        self.stops.add(self.tok.eos_token_id)
        self.gen_defaults = (
            {"use_model_defaults": False}
            if "use_model_defaults" in inspect.signature(net.generate).parameters
            else {}
        )

    @torch.inference_mode()
    def generate(self, batch, mode, limit, sample=False):
        tokens = self.tok.pad(
            {"input_ids": [p.ids for _, p in batch]},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)
        width = tokens.input_ids.shape[1]
        if width + limit > self.net.config.max_position_embeddings:
            raise ValueError("Generation would exceed model context")
        config = GenerationConfig(
            do_sample=sample,
            num_beams=1,
            top_k=0 if sample else 50,
            temperature=1.0,
            top_p=1.0,
            use_cache=True,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=sorted(self.stops),
        )
        output = self.net.generate(
            **tokens, generation_config=config, do_sample=sample, max_new_tokens=limit, **self.gen_defaults
        )[:, width:].tolist()
        records = []
        for (row, p), ids in zip(batch, output, strict=True):
            end = next((i for i, t in enumerate(ids) if t in self.stops), len(ids))
            raw = decode(self.tok, ids[:end])
            records.append(
                dict(
                    sample_id=row["sample_id"],
                    gold_emotion=row["gold_emotion"],
                    episode_group=row["episode_group"],
                    has_memory=row["has_memory"],
                    prediction=parse(raw, mode, p.open_think),
                    raw=raw,
                    generated_tokens=end,
                    finish_reason="length" if end == len(ids) else "eos",
                )
            )
        return records

    def benchmark(self, ordered, mode, limit):
        probes = representatives(ordered, 16)
        self.generate(probes[:1], mode, 1)
        reference = {}

        def measure(size):
            count, changed = 0, 0
            for start in range(0, len(probes), size):
                for r in self.generate(probes[start : start + size], mode, min(limit, 32)):
                    count += r["generated_tokens"]
                    changed += reference.setdefault(r["sample_id"], r["raw"]) != r["raw"]
            print(f"batch={size} changed greedy prefixes={changed}/{len(probes)}", flush=True)
            return count

        return fastest((1, 2, 4, 8, 16), measure, "generated tokens")


def dataset(path, target):
    if target == "selector_974":
        return frozen(path)
    return half_test(path)


def evaluate(model, adapter, path, out, mode, target, limit=None, batch_size=None, cpu=False):
    if (batch_size is not None and batch_size < 1) or (limit is not None and limit < 1):
        raise ValueError("Batch size and generation limit must be positive")
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world not in (1, 2):
        raise ValueError("Expected one or two inference shards")
    device = torch.device("cpu" if cpu else f"cuda:{rank}")
    if not cpu:
        torch.cuda.set_device(device)
    limit = limit or token_limit(mode)
    if world > 1:
        from datetime import timedelta

        dist.init_process_group("gloo", timeout=timedelta(hours=8))
    try:
        if rank == 0:
            bind(out, signature(model, mode, path, adapter, target=target, limit=limit, do_sample=False))
        if world > 1:
            dist.barrier()
        marker = out / "metrics.json"
        if marker.exists() and valid_files(out, load(marker)["artifacts"]):
            print(f"Verified evaluation: {out}", flush=True)
            return
        rows = dataset(path, target)
        # Names use sample IDs from each batch, allowing a retry with different GPUs or batch sizes.
        batches = out / "batches"
        batches.mkdir(exist_ok=True)

        def completed():
            result = {}
            expected = {r["sample_id"]: r for r in rows}
            for file in sorted(batches.glob("*.jsonl")):
                for r in read_rows(file):
                    sid = r["sample_id"]
                    if sid in result or any(
                        r[k] != expected[sid][k] for k in ("gold_emotion", "has_memory", "episode_group")
                    ):
                        raise ValueError(f"Conflicting evaluation batch: {file}")
                    result[sid] = r
            return result

        done = completed()
        pending = [r for r in rows[rank::world] if r["sample_id"] not in done]
        if world > 1:
            dist.barrier()
        if pending:
            decoder = Decoder(model, adapter, device)
            ordered = sorted(
                [(r, prefix(decoder.tok, r, mode)) for r in pending], key=lambda item: len(item[1].ids)
            )
            timings = []
            if batch_size is None:
                batch_size, timings = decoder.benchmark(ordered, mode, limit)
            save(out / f"benchmark-rank{rank}.json", dict(batch=batch_size, timings=timings))
            offset = 0
            while offset < len(ordered):
                chunk = ordered[offset : offset + batch_size]
                begin = perf_counter()
                try:
                    result = decoder.generate(chunk, mode, limit)
                except torch.cuda.OutOfMemoryError:
                    if batch_size <= 1:
                        raise
                    batch_size //= 2
                else:
                    elapsed = perf_counter() - begin
                    peak = 0 if cpu else torch.cuda.max_memory_allocated(device) / 2**30
                    for r in result:
                        r.update(batch_seconds_per_row=elapsed / len(result), peak_GiB=peak, shard=rank)
                    name = result[0]["sample_id"].replace(":", "-")
                    save_rows(batches / (name + ".jsonl"), result)
                    offset += len(result)
                    rate = sum(r["generated_tokens"] for r in result) / elapsed
                    print(
                        f"rank={rank} {offset}/{len(ordered)} {rate:.1f} tokens/s peak={peak:.2f} GiB",
                        flush=True,
                    )
                    continue
                gc.collect()
                torch.cuda.empty_cache()
        if world > 1:
            dist.barrier()
        if rank == 0:
            done = completed()
            if len(done) != len(rows):
                raise ValueError("Incomplete evaluation")
            result = [done[r["sample_id"]] for r in rows]
            save_rows(out / "predictions.jsonl", result)
            report = scores(result)
            shards = set(r["shard"] for r in result)
            seconds = max(sum(r["batch_seconds_per_row"] for r in result if r["shard"] == s) for s in shards)
            report.update(
                slices={
                    k: scores([r for r in result if r["has_memory"] == flag])
                    for k, flag in (("has_memory", True), ("no_memory", False))
                },
                generated_tokens_per_second=sum(r["generated_tokens"] for r in result) / seconds,
                samples_per_second=len(result) / seconds,
                peak_GiB=max(r["peak_GiB"] for r in result),
                artifacts={"predictions.jsonl": fingerprint(out / "predictions.jsonl")},
            )
            save(marker, report)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--protocol", choices=FORMATS, required=True)
    p.add_argument("--target", choices=("selector_974", "half_test_1489"), required=True)
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--batch-size", type=int)
    a = p.parse_args()
    evaluate(a.model, a.adapter, a.data, a.out, a.protocol, a.target, a.max_new_tokens, a.batch_size)
