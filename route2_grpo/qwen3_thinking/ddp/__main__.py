"""Launched by torchrun: one model replica and a different minibatch on each device."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from accelerate import PartialState
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from route2_grpo.qwen3.data import read_rows
from route2_grpo.qwen3.train import MODULES, backbone, save_json, training_args
from ..performance import fastest, representatives
from ..protocol import sft_tokens


def benchmark(model, collate, ordered, state):
    # Both ranks probe the same length range. Compare feasible batches using
    # the slower replica, since both must finish before gradients synchronize.
    probes = representatives(ordered, 8)

    def measure(size):
        for i in range(0, len(probes), size):
            batch = collate(probes[i:i + size]).to(state.device)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite SFT probe loss")
            loss.backward()
            model.zero_grad(set_to_none=True)
        return len(probes)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model(**collate([probes[4]]).to(state.device)).loss.backward()
    model.zero_grad(set_to_none=True)
    _, local = fastest((1, 2, 4, 8), measure, "examples")
    model.zero_grad(set_to_none=True)
    timings = [None] * state.num_processes
    dist.all_gather_object(timings, local)
    rates = [{m["batch"]: m["rate"] for m in rank} for rank in timings]
    sizes = set.intersection(*(set(r) for r in rates))
    return max(sorted(sizes), key=lambda size: min(r[size] for r in rates)), timings


def train(model_path, data_path, dest, smoke=False):
    state = PartialState()
    if state.num_processes != 2 or not dist.is_initialized():
        raise RuntimeError("Launch with two local torchrun processes")
    cpu = state.device.type == "cpu"
    if cpu and not smoke:
        raise RuntimeError("Formal SFT needs two GPUs")
    seed = 42
    set_seed(seed)
    opts = SimpleNamespace(model=model_path, dtype=torch.float32 if cpu else torch.bfloat16, cpu=cpu, seed=seed)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    rows = read_rows(data_path)
    if len(rows) != 1024:
        raise ValueError("Expected the 1024 frozen SFT examples")
    if smoke:
        with_memory = [r for r in rows if r["has_memory"]]
        without_memory = [r for r in rows if not r["has_memory"]]
        rows = with_memory[:2] + without_memory[:2]
    items = [sft_tokens(tok, row) for row in rows]
    model = get_peft_model(backbone(opts), LoraConfig(
        task_type="CAUSAL_LM", r=32, lora_alpha=64, lora_dropout=0.0, target_modules=MODULES
    )).to(state.device)
    model.config.use_cache = False
    ordered = sorted(items, key=lambda row: len(row["input_ids"]))
    if len(ordered[-1]["input_ids"]) > model.config.max_position_embeddings:
        raise ValueError("SFT input exceeds model context")
    collate = DataCollatorForSeq2Seq(tok, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    effective, epochs = (2, 1) if smoke else (16, 2)
    opts.micro_batch, timings = (1, []) if smoke else benchmark(model, collate, ordered, state)
    accumulation = effective // (state.num_processes * opts.micro_batch)
    print(f"rank={state.process_index} device={state.device} world=2 micro_batch={opts.micro_batch} "
          f"accumulation={accumulation} global_batch={effective}", flush=True)
    set_seed(seed)
    config = TrainingArguments(
        **training_args(opts, dest), num_train_epochs=epochs, learning_rate=1e-4,
        gradient_accumulation_steps=accumulation, save_strategy="epoch", save_only_model=True,
        label_names=["labels"], group_by_length=True, ddp_find_unused_parameters=False,
        average_tokens_across_devices=True,
    )
    trainer = Trainer(model=model, args=config, train_dataset=Dataset.from_list(items),
                      processing_class=tok, data_collator=collate)
    trainer.train()
    if not isinstance(trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel):
        raise RuntimeError("Trainer did not wrap both replicas in distributed data parallel")
    steps_per_epoch = len(items) // effective
    if trainer.state.global_step != epochs * steps_per_epoch:
        raise ValueError(f"Unexpected number of DDP updates: {trainer.state.global_step}")
    state.wait_for_everyone()
    if state.is_main_process:
        for epoch in range(1, epochs + 1):
            cp = dest / f"checkpoint-{epoch * steps_per_epoch}"
            if not (cp / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"Missing SFT checkpoint at {cp}")
        save_json(dest / "training_log.json", trainer.state.log_history)
        save_json(dest / "batch_benchmark.json", dict(world_size=2, micro_batch=opts.micro_batch,
                  gradient_accumulation_steps=accumulation, effective_batch=effective, timings_by_rank=timings))
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "data", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    train(a.model, a.data, a.out, a.smoke)
