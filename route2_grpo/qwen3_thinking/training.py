"""Single-seed native-thinking SFT on the fixed cold-start set."""

from types import SimpleNamespace

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from route2_grpo.qwen3.train import MODULES, backbone, save_json, training_args
from .performance import fastest, representatives
from .protocol import sft_tokens


def fit(model_path, tok, rows, out):
    seed, effective_batch = 42, 16
    set_seed(seed)
    args = SimpleNamespace(model=model_path, dtype=torch.bfloat16, cpu=False, seed=seed)
    model = get_peft_model(backbone(args), LoraConfig(
        task_type="CAUSAL_LM", r=32, lora_alpha=64, lora_dropout=0.0, target_modules=MODULES
    )).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tok.padding_side = "right"
    collate = DataCollatorForSeq2Seq(tok, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    items = [sft_tokens(tok, row) for row in rows]
    ordered = sorted(items, key=lambda x: len(x["input_ids"]))
    if len(ordered[-1]["input_ids"]) > model.config.max_position_embeddings:
        raise ValueError("SFT input exceeds model context")
    probes = representatives(ordered, 8)

    def measure(batch_size):
        for i in range(0, len(probes), batch_size):
            batch = collate(probes[i:i + batch_size]).to("cuda")
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite SFT probe loss")
            loss.backward()
            model.zero_grad(set_to_none=True)
        return len(probes)

    # Warm the CUDA kernels. The probes never take an optimizer step.
    model.train()
    measure_warmup = collate([ordered[len(ordered) // 2]]).to("cuda")
    model(**measure_warmup).loss.backward()
    model.zero_grad(set_to_none=True)
    del measure_warmup
    args.micro_batch, timings = fastest((1, 2, 4, 8), measure, "examples")
    model.zero_grad(set_to_none=True)
    set_seed(seed)
    config = TrainingArguments(
        **training_args(args, out), num_train_epochs=2, learning_rate=1e-4,
        gradient_accumulation_steps=effective_batch // args.micro_batch, save_strategy="epoch",
        save_only_model=True, label_names=["labels"], group_by_length=True,
    )
    trainer = Trainer(model=model, args=config, train_dataset=Dataset.from_list(items),
                      processing_class=tok, data_collator=collate)
    trainer.train()
    if trainer.state.global_step != 128:
        raise ValueError(f"Expected 128 updates, saw {trainer.state.global_step}")
    for step in (64, 128):
        if not (out / f"checkpoint-{step}" / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Missing SFT checkpoint at step {step}")
    save_json(out / "batch_benchmark.json", {"micro_batch": args.micro_batch, "timings": timings})
    save_json(out / "training_log.json", trainer.state.log_history)
