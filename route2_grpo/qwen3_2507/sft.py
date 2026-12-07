"""Seed-42 LoRA SFT. Launch one process or torchrun --nproc-per-node=2."""

import argparse
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq, set_seed

from route2_grpo.qwen3_thinking.performance import fastest, representatives
from .common import adapter_signature, bind, frozen, load, save, sft_name, signature, tokenizer, valid_files
from .protocol import FORMATS, sft_tokens

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def benchmark(net, collate, ordered, device, world):
    probes = representatives(ordered, 16)

    def measure(size):
        for start in range(0, len(probes), size):
            net.zero_grad(set_to_none=True)
            loss = net(**collate(probes[start : start + size]).to(device)).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite benchmark loss")
            loss.backward()
        return len(probes)

    measure_warmup = collate([probes[-1]]).to(device)
    net(**measure_warmup).loss.backward()
    net.zero_grad(set_to_none=True)
    _, local = fastest([b for b in (1, 2, 4, 8, 16) if b * world <= 16], measure, "examples")
    net.zero_grad(set_to_none=True)
    timings = [local]
    if world > 1:
        timings = [None] * world
        dist.all_gather_object(timings, local)
    rates = [{r["batch"]: r["rate"] for r in rank} for rank in timings]
    feasible = set.intersection(*(set(rank) for rank in rates))
    return max(sorted(feasible), key=lambda size: min(rank[size] for rank in rates)), timings


def train(model, data, mode, out, smoke=False, micro_batch=None, cpu=False):
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world not in (1, 2) or (cpu and not smoke):
        raise ValueError("Use one or two GPUs for formal SFT")
    device = torch.device("cpu" if cpu else f"cuda:{rank}")
    if not cpu:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo" if cpu else "nccl")
    try:
        path = data / sft_name(mode)
        rows = frozen(path)
        epochs, effective = (1, world) if smoke else (2, 16)
        settings = signature(
            model,
            mode,
            path,
            smoke=smoke,
            world=world,
            micro_batch=micro_batch,
            epochs=epochs,
            effective_batch=effective,
            lr=1e-4,
            lora_r=32,
            alpha=64,
        )
        if rank == 0:
            bind(out, settings)
        if world > 1:
            dist.barrier()
        meta = out / "sft_meta.json"
        if meta.exists() and valid_files(out, load(meta)["artifacts"]):
            print(f"Verified SFT: {out}", flush=True)
            return
        if smoke:
            rows = [r for flag in (True, False) for r in [x for x in rows if x["has_memory"] == flag][:world]]
            if len(rows) != 2 * world:
                raise ValueError("Smoke needs two real updates, including both memory conditions")
        set_seed(42)
        tok = tokenizer(model)
        tok.padding_side = "right"
        items = [sft_tokens(tok, r, mode) for r in rows]
        net = AutoModelForCausalLM.from_pretrained(
            model,
            local_files_only=True,
            attn_implementation="sdpa",
            torch_dtype=torch.float32 if cpu else torch.bfloat16,
        )
        if max(len(r["input_ids"]) for r in items) > net.config.max_position_embeddings:
            raise ValueError("SFT example exceeds context")
        net = get_peft_model(
            net,
            LoraConfig(task_type="CAUSAL_LM", r=32, lora_alpha=64, lora_dropout=0, target_modules=MODULES),
        ).to(device)
        net.config.use_cache = False
        net.train()
        if not cpu:
            net.enable_input_require_grads()
            net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        collate = DataCollatorForSeq2Seq(tok, padding=True, return_tensors="pt")
        timings = []
        if smoke:
            micro_batch = 1
        elif micro_batch is None:
            micro_batch, timings = benchmark(
                net, collate, sorted(items, key=lambda x: len(x["input_ids"])), device, world
            )
        if micro_batch < 1 or effective % (micro_batch * world):
            raise ValueError("micro_batch * GPUs must divide effective batch")
        if rank == 0:
            save(out / "batch_benchmark.json", dict(micro_batch=micro_batch, world=world, timings=timings))
        wrapped = DistributedDataParallel(net, device_ids=None if cpu else [rank]) if world > 1 else net
        params = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
        step, log, checkpoints, artifacts = 0, [], {}, {}
        set_seed(42)
        for epoch in range(1, epochs + 1):
            order = list(range(len(items)))
            random.Random(42 + epoch - 1).shuffle(order)
            for offset in range(0, len(order), effective):
                start = perf_counter()
                indices = order[offset : offset + effective]
                # Weight token losses over the entire update, including the partial final batch.
                tokens = sum(sum(t != -100 for t in items[i]["labels"]) for i in indices)
                optimizer.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=device)
                stride = world * micro_batch
                for j in range(0, len(indices), stride):
                    local = indices[j + rank * micro_batch : min(j + (rank + 1) * micro_batch, len(indices))]
                    # A rank without real rows still participates in the final DDP reduction.
                    batch = collate([items[i] for i in local or indices[:1]]).to(device)
                    count = batch["labels"].ne(-100).sum() if local else 0
                    sync = world == 1 or j + stride >= len(indices)
                    with nullcontext() if sync else wrapped.no_sync():
                        loss = wrapped(**batch).loss * (count * world / tokens)
                        loss.backward()
                    total_loss += loss.detach() / world
                if world > 1:
                    dist.all_reduce(total_loss)
                if not torch.isfinite(total_loss):
                    raise ValueError(f"Nonfinite SFT loss at update {step + 1}")
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                if not cpu:
                    torch.cuda.synchronize(device)
                step += 1
                record = dict(
                    step=step,
                    epoch=epoch,
                    loss=total_loss.item(),
                    samples=len(indices),
                    samples_per_second=len(indices) / (perf_counter() - start),
                    peak_GiB=0 if cpu else torch.cuda.max_memory_allocated(device) / 2**30,
                )
                if rank == 0:
                    log.append(record)
                    print(record, flush=True)
            if rank == 0:
                folder = out / f"checkpoint-{step}"
                net.save_pretrained(folder)
                checkpoints[str(epoch)] = dict(path=folder.name, step=step)
                artifacts.update({f"{folder.name}/{k}": v for k, v in adapter_signature(folder).items()})
            if world > 1:
                dist.barrier()
        if step != (2 if smoke else epochs * math.ceil(len(items) / effective)):
            raise ValueError("Unexpected SFT update count")
        if rank == 0:
            save(out / "training_log.json", log)
            from route2_grpo.qwen3.data import fingerprint

            for name in ("training_log.json", "batch_benchmark.json"):
                artifacts[name] = fingerprint(out / name)
            save(
                meta,
                dict(
                    seed=42,
                    protocol=mode,
                    rows=len(rows),
                    checkpoints=checkpoints,
                    steps=step,
                    artifacts=artifacts,
                    effective_batch=effective,
                    micro_batch=micro_batch,
                ),
            )
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--protocol", choices=FORMATS, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--micro-batch", type=int)
    a = p.parse_args()
    train(a.model, a.data, a.protocol, a.out, a.smoke, a.micro_batch)
