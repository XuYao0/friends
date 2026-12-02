"""Train Qwen2.5 BF16/SDPA LoRA on an exported Step 4b-1 bundle."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
import time

FRIENDS = Path(__file__).resolve().parents[2]
if str(FRIENDS) not in sys.path:
    sys.path.insert(0, str(FRIENDS))

from memory_engine.store import _directory_lock
from route2_grpo.models import recognizer as rec
from route2_grpo.models.scorer import (
    DEFAULT_LORA_TARGET_MODULES,
    HAS_TORCH,
    _cast_trainable_params_to_fp32,
    disable_backbone_training_hooks,
)
from route2_grpo.protocol.episode_manifest import digest, file_hash, require, write_json
from route2_grpo.training.export_dialog_scorer_data import _quantile_stats, iter_jsonl
from route2_grpo.training.export_recognizer_bundle import EVAL, RECOGNIZER, VAULT, WRITER, verify_frozen
from route2_grpo.training.train_scorer import (
    StandaloneGoldVault, build_length_bucket_batches, build_lr_scheduler, seed_everything,
)

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def select_training_rows(rows, task, fold, vault=None):
    selected = []
    seen = set()
    require((task == "writer" and fold == "full") or
            (task in ("recognizer", "dialog_only") and fold in (0, 1, 2, "full") and vault is not None),
            "Invalid task/fold or missing training vault")
    for row in rows:
        sid = row["record_id" if task == "writer" else "sample_id"]
        require(sid not in seen, f"Duplicate training row: {sid}")
        seen.add(sid)
        if task == "writer":
            require(row["split"] == "train", f"Non-training writer scene: {sid}")
        else:
            actual = vault.fold_of(sid)
            require(type(row["fold"]) is int and row["fold"] == actual, f"Vault fold mismatch: {sid}")
            if actual == fold:
                continue
            gold = vault.get_gold(sid, exclude_fold=None if fold == "full" else fold)
            require(gold == row["gold_emotion"], f"Vault gold mismatch: {sid}")
        selected.append(row)
    require(selected and (fold == "full" or all(r["fold"] != fold for r in selected)),
            "Invalid training fold selection")
    return selected


def audit_mask(tokenizer, item, messages):
    """Independently decode each supervised run, including its terminator."""
    from itertools import groupby
    runs = []
    for supervised, group in groupby(zip(item["input_ids"], item["labels"], strict=True),
                                     key=lambda pair: pair[1] != -100):
        segment = list(group)
        if supervised:
            require(all(i == label for i, label in segment), "Changed supervised token ID")
            runs.append(tokenizer.decode([i for i, _ in segment], skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False))
    replies = [m for m in messages if m["role"] == "assistant"]
    for run, msg in zip(runs, replies, strict=True):
        require(run.endswith(("<|im_end|>", "<|im_end|>\n")), "Masked assistant terminator")
        body = run.removesuffix("\n").removesuffix("<|im_end|>")
        if msg.get("tool_calls"):
            parsed = rec.parse_round1_output(body)
            require(parsed["strict_format_ok"] and parsed["query"] == msg["tool_calls"][0]["function"]["arguments"]
                    and body.startswith(msg["content"]), "Incorrect supervised reasoning/tool call")
        else:
            require(body == msg["content"], "Incomplete supervised answer")
            if messages[0]["content"] == rec.RECOGNIZER_THINK_SYSTEM_PROMPT:
                require(rec.parse_round2_output(body)["strict_format_ok"], "Invalid supervised think/answer tags")
        require("<tool_response>" not in run, "Tool response in supervised region")
    for m in messages:
        if m["role"] == "tool":
            require(f"<tool_response>\n{m['content']}\n</tool_response>" in item["rendered_text"],
                    "Tool response missing from masked context")


def collate(items, pad_id, device):
    import torch
    width = max(item["total_tokens"] for item in items)
    result = {}
    for key, fill in (("input_ids", pad_id), ("attention_mask", 0), ("labels", -100)):
        result[key] = torch.tensor([x[key] + [fill] * (width - len(x[key])) for x in items],
                                   dtype=torch.long, device=device)
    return result


def load_backbone(path):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")


def _validation_logits(model, probe):
    import torch
    model.eval()
    with torch.inference_mode():
        return model(input_ids=probe, use_cache=False).logits.detach().cpu()


def lock_readonly_tree(destination):
    for path in sorted(destination.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        path.chmod(0o444 if path.is_file() else 0o555)
    destination.chmod(0o555)


def copy_readonly_reference(source, destination, *, lock=True):
    shutil.copytree(source, destination)
    for path in destination.rglob("*"):
        if path.is_file():
            require(file_hash(path) == file_hash(source / path.relative_to(destination)),
                    f"Writer reference checksum mismatch: {path.name}")
    if lock:
        lock_readonly_tree(destination)


def train_fold(args, rows, fold, source_sha, vault_sha):
    require(rows and (fold == "full" or all(row["fold"] != fold for row in rows)),
            f"Held-out examples or empty selection for fold {fold}")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    writer = args.task == "writer"
    name = "W_0" if writer else f"checkpoint_fold{fold}"
    dialog = args.task == "dialog_only"
    save_ref = writer or getattr(args, "save_sft_ref", False)
    ref = out / ("writer_sft_ref" if writer else name + "_sft_ref")
    require(not (out / name).exists() and not (save_ref and ref.exists()), f"Output already exists: {name}")
    seed_everything(args.seed)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="right")
    if tokenizer.pad_token_id is None:
        require(tokenizer.eos_token is not None, "Tokenizer has neither pad_token nor eos_token")
        tokenizer.pad_token = tokenizer.eos_token
    converter = rec.convert_writer_row_to_messages if writer else rec.convert_024_row_to_recognizer_messages
    tools = None if writer else rec.QWEN_SEARCH_MEMORY_TOOLS
    if dialog:
        converter, tools = rec.convert_eval_row_to_dialog_only_messages, None
    items = []
    audited = set()
    for index, row in enumerate(rows):
        messages = converter(row)
        try:
            item = rec.build_sft_token_labels(tokenizer, messages, tools=tools, max_seq_len=args.max_seq_len)
        except ValueError as exc:
            raise ValueError(f"{row.get('sample_id', row.get('record_id'))}: {exc}") from exc
        kind = row.get("searched", "writer")
        if kind not in audited:
            audit_mask(tokenizer, item, messages)
            print(f"mask audit row={index} total={item['total_tokens']} supervised={item['supervised_tokens']}"
                  f"\n{item['rendered_text']}", flush=True)
            audited.add(kind)
        del item["rendered_text"]
        items.append(item)
    backbone = load_backbone(args.model_name_or_path)
    model = get_peft_model(backbone, LoraConfig(task_type="CAUSAL_LM", r=args.lora_r,
                           lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                           target_modules=list(DEFAULT_LORA_TARGET_MODULES), bias="none"))
    _cast_trainable_params_to_fp32(model)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    lengths = [i["total_tokens"] for i in items]
    accumulation = args.effective_batch_size // args.micro_batch_size
    total_steps = math.ceil(math.ceil(len(rows) / args.micro_batch_size) / accumulation) * args.epochs
    scheduler = build_lr_scheduler(opt, total_steps=total_steps, warmup_ratio=0.05)
    losses = []
    steps = 0
    for epoch in range(args.epochs):
        model.train()
        batches = build_length_bucket_batches(lengths, args.micro_batch_size, seed=args.seed, epoch=epoch)
        epoch_loss = 0.
        epoch_tokens = 0
        for offset in range(0, len(batches), accumulation):
            group = batches[offset:offset + accumulation]
            group_tokens = sum(items[i]["supervised_tokens"] for batch in group for i in batch)
            opt.zero_grad(set_to_none=True)
            for batch in group:
                micro = [items[i] for i in batch]
                ntokens = sum(x["supervised_tokens"] for x in micro)
                loss = model(**collate(micro, tokenizer.pad_token_id, "cuda"), use_cache=False).loss
                require(torch.isfinite(loss).item(), f"Nonfinite loss at step {steps}")
                (loss * (ntokens / group_tokens)).backward()
                epoch_loss += loss.detach().item() * ntokens
                del loss
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            epoch_tokens += group_tokens
            steps += 1
            if steps % 20 == 0:
                print(f"fold={fold} epoch={epoch + 1} step={steps}/{total_steps} loss={epoch_loss / epoch_tokens:.5f}",
                      flush=True)
        losses.append(epoch_loss / epoch_tokens)
    require(steps == total_steps, "Optimizer step count mismatch")
    # A fixed, label-free probe independent of all three folds; compare every logit.
    disable_backbone_training_hooks(model)
    probe = tokenizer("Please identify the speaker's emotion.", return_tensors="pt").input_ids.to("cuda")
    reference = _validation_logits(model, probe)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp) / name
        model.save_pretrained(stage)
        del model, backbone, opt, scheduler, trainable
        gc.collect()
        torch.cuda.empty_cache()
        reloaded = PeftModel.from_pretrained(load_backbone(args.model_name_or_path), stage)
        diff = (_validation_logits(reloaded, probe).float() - reference.float()).abs().max().item()
        require(diff == 0., f"Reload logits mismatch: {diff}")
        del reloaded
        gc.collect()
        torch.cuda.empty_cache()
        version = rec.WRITER_TEMPLATE_VERSION if writer else rec.RECOGNIZER_TEMPLATE_VERSION
        if dialog:
            version = rec.DIALOG_ONLY_RECOGNIZER_TEMPLATE_VERSION
        meta = dict(task=args.task, fold=fold, template_version=version, data_sha256=source_sha,
                    train_ids_sha256=digest([r["record_id" if writer else "sample_id"] for r in rows]),
                    tokenizer_sha256=digest([tokenizer.chat_template, tokenizer.get_vocab()]),
                    vault_sha256=vault_sha, config={k: str(v) if isinstance(v, Path) else v
                    for k, v in vars(args).items()}, lora_targets=list(DEFAULT_LORA_TARGET_MODULES),
                    dtype="bfloat16", attention="sdpa", warmup_ratio=.05, scheduler="cosine",
                    optimizer="AdamW", train_rows=len(rows), optimizer_steps=steps, epoch_losses=losses,
                    token_lengths=_quantile_stats(lengths),
                    supervised_tokens=_quantile_stats([x["supervised_tokens"] for x in items]),
                    peak_memory_bytes=torch.cuda.max_memory_allocated(), elapsed_seconds=time.monotonic()-started,
                    reload_max_abs_diff=diff, adapter_sha256=file_hash(stage / "adapter_model.safetensors"),
                    adapter_config_sha256=file_hash(stage / "adapter_config.json"),
                    environment={"python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
                                 "cuda": torch.version.cuda, "torch_runtime": str(torch.__version__),
                                 **{k: importlib.metadata.version(k) for k in
                                    ("torch", "transformers", "peft", "accelerate")}})
        write_json(stage / "sft_meta.json", meta)
        ref_stage = Path(temp) / ref.name
        if save_ref:
            copy_readonly_reference(stage, ref_stage, lock=False)
        if args.zip_checkpoints:
            zipped = shutil.make_archive(str(Path(temp) / name), "zip", temp, name)
        with _directory_lock(out, exclusive=True):
            require(not (out / name).exists() and not (save_ref and ref.exists()), f"Concurrent output: {name}")
            stage.rename(out / name)
            if save_ref:
                ref_stage.rename(ref)
                lock_readonly_tree(ref)
            if args.zip_checkpoints:
                Path(zipped).replace(out / (name + ".zip"))
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("recognizer", "writer", "dialog_only"), default="recognizer")
    p.add_argument("--fold", choices=("0", "1", "2", "all", "full"))
    p.add_argument("--data-path", type=Path)
    p.add_argument("--vault", "--vault-path", type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--model-name-or-path", default=MODEL)
    p.add_argument("--epochs", type=int)
    p.add_argument("--save-sft-ref", action="store_true", default=argparse.SUPPRESS)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--effective-batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--max-grad-norm", type=float, default=1.)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-seq-len", type=int, default=6144)
    p.add_argument("--zip-checkpoints", action="store_true")
    args = p.parse_args(argv)
    writer = args.task == "writer"
    if args.epochs is None:
        args.epochs = 1 if args.task == "dialog_only" else 2
    args.fold = args.fold or ("full" if writer else "all")
    require(not writer or args.fold == "full", "Writer requires --fold full")
    require(args.epochs > 0 and 0 < args.micro_batch_size <= args.effective_batch_size
            and args.effective_batch_size % args.micro_batch_size == 0, "Invalid epochs/batch sizes")
    require(HAS_TORCH, "Install the CFFF GPU training dependencies")
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA GPU required")
    source = {"writer": WRITER, "recognizer": RECOGNIZER, "dialog_only": EVAL}[args.task]
    args.data_path = args.data_path or Path(source)
    data_sha = file_hash(args.data_path) if args.task == "dialog_only" else verify_frozen(args.data_path, source)
    vault = vault_sha = None
    if not writer:
        args.vault = args.vault or args.data_path.with_name(VAULT)
        vault_sha = verify_frozen(args.vault, VAULT)
        vault = StandaloneGoldVault.load(args.vault)
    folds = [0, 1, 2] if args.fold == "all" else ["full" if args.fold == "full" else int(args.fold)]
    dialog_rows = None
    if args.task == "dialog_only":
        dialog_rows = list(iter_jsonl(args.data_path))
        require(len(dialog_rows) == 9638, "Expected the full 9,638-row dialog-only training corpus")
    for fold in folds:
        source_rows = dialog_rows if dialog_rows is not None else iter_jsonl(args.data_path)
        rows = select_training_rows(source_rows, args.task, fold, vault)
        print(json.dumps(train_fold(args, rows, fold, data_sha, vault_sha), indent=2), flush=True)


if __name__ == "__main__":
    main()
