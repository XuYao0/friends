"""Replay the three frozen 058 Readers on their fitted and held-out questions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..history28.metrics import _hard_metrics
from ..history28.pipeline import bind
from ..history28.preflight import load, rows, save, sha


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"File differs from the Reader training run: {path}")


def replay_inputs(data, root, inputs, checkpoint):
    for name in ("labels.json", "scenes.jsonl", "train.jsonl", "test.jsonl",
                 "train_labels.jsonl", "test_labels.jsonl"):
        verify(data / name, inputs["data"][name])
    labels = load(data / "labels.json")
    questions = rows(data / "train.jsonl") + rows(data / "test.jsonl")
    gold = {r["id"]: r["sol"] for split in ("train", "test")
            for r in rows(data / f"{split}_labels.jsonl")}
    ids = {r["id"] for r in questions}
    assigned = inputs["reader_held_out_fold"]
    aux = ids - assigned.keys()
    if len(questions) != len(ids) or ids != gold.keys() or len(aux) != 339:
        raise ValueError("Questions and labels do not match the recorded 058 split")

    bank = root / "cache" / "writer_sft_scenes"
    verify(bank / "complete.json", checkpoint["cache"]["writer_sft_scenes"])
    summaries = {}
    for name, digest in load(bank / "complete.json").items():
        if name == "source.json":
            continue
        verify(bank / name, digest)
        summaries.update((r["id"], r["summary"]) for r in load(bank / name))
    cards = {s["id"]: dict(id=s["id"], order=s["order"], text=summaries[s["id"]])
             for s in rows(data / "scenes.jsonl")}

    history = {}
    inputs_hash = sha(root / "inputs.json")
    for fold in "ABC":
        folder = root / "reader_sft" / fold
        for name in ("complete.json", "retrieval.jsonl"):
            verify(folder / name, checkpoint["files"][f"{fold}/{name}"])
        settings = load(folder / "complete.json")["settings"]
        if settings["inputs"] != inputs_hash:
            raise ValueError(f"Reader {fold} belongs to a different training run")
        split = settings["split"]
        held = {uid for uid, f in assigned.items() if f == fold}
        traces = rows(folder / "retrieval.jsonl")
        fitted = [r["id"] for r in traces]
        if (split["held_out_fold"] != fold or len(held) != 451 or set(split["score_ids"]) != held
                or set(fitted) != ids - held or fitted != split["fit_ids"]):
            raise ValueError(f"Wrong fitted or held-out questions for Reader {fold}")
        # Every held-out question is a fitted question for the other two Readers.
        # All three see the same historical input for an ID under this diagnostic.
        for trace in traces:
            uid = trace["id"]
            if history.setdefault(uid, trace) != trace:
                raise ValueError(f"Inconsistent Reader training inputs for {uid}")
    return labels, questions, gold, assigned, cards, history


def load_scorer(model_dir, root, inputs, checkpoint, labels, assigned):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ..history28.fold_scorer import FoldScorer
    from ..history28.reader import Reader

    for name, digest in inputs["model"].items():
        verify(model_dir / name, digest)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    adapters = {f: root / "reader_sft" / f / "adapter" for f in "ABC"}
    for fold, folder in adapters.items():
        for name in ("adapter_config.json", "adapter_model.safetensors", "head.safetensors"):
            verify(folder / name, checkpoint["files"][f"{fold}/adapter/{name}"])
    base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                               torch_dtype=torch.bfloat16,
                                               attn_implementation="sdpa", device_map={"": "cuda:0"})
    model = PeftModel.from_pretrained(base, str(adapters["A"]), local_files_only=True,
                                      is_trainable=False)
    cfg = inputs["batch"]
    reader = Reader(model, tok, labels, batch=cfg["generate_batch"],
                    token_budget=cfg["generate_tokens"], head_path=adapters["A"] / "head.safetensors")
    return FoldScorer(reader, adapters, assigned)


def population(uid, fold, assigned):
    if uid not in assigned:
        return "fit_aux"
    return "held_out_policy" if assigned[uid] == fold else "fit_policy"


def predict_fold(path, fold, scorer, questions, assigned, cards, history, gold):
    scorer._select(fold)  # Score the fitted examples too, using this fixed LoRA and its own head.
    tmp = path.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf-8") as stream:
        for start in range(0, len(questions), 128):
            batch = questions[start:start + 128]
            traces = [history[q["id"]] for q in batch]
            memories = [[cards[sid] for sid in tr["retrieved"]] for tr in traces]
            for pred, trace in zip(scorer.reader.predict(batch, memories), traces, strict=True):
                uid = pred["id"]
                entry = dict(**pred, reader_fold=fold, split=population(uid, fold, assigned),
                             gold=gold[uid], query=trace["query"], retrieved=trace["retrieved"])
                stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            print(f"Reader {fold}: {start + len(batch)}/{len(questions)}", flush=True)
    tmp.replace(path)


def metrics(records, labels):
    enc = {label: i for i, label in enumerate(labels)}
    target = np.array([enc[r["gold"]] for r in records], dtype=int)
    predicted = np.array([enc[r["pred"]] for r in records], dtype=int)
    return _hard_metrics(labels, target, predicted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("experiment", "out", "model"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    root = args.out / "reward-training"
    dest = args.out / "reader-diagnostics"
    inputs = load(root / "inputs.json")
    checkpoint = load(root / "reader_sft" / "complete.json")
    labels, questions, gold, assigned, cards, history = replay_inputs(
        args.experiment / "data", root, inputs, checkpoint)
    source = dict(inputs=sha(root / "inputs.json"), reader_sft=sha(root / "reader_sft/complete.json"),
                  labels=labels, input_source="recorded reader_sft retrieval and SFT Writer summaries")
    bind(dest / "source.json", source)
    scorer = None
    by_fold, pooled = {}, []
    for fold in "ABC":
        path = dest / f"{fold}.jsonl"
        if not path.exists():
            if scorer is None:
                scorer = load_scorer(args.model, root, inputs, checkpoint, labels, assigned)
            predict_fold(path, fold, scorer, questions, assigned, cards, history, gold)
        records = rows(path)
        for pred, q in zip(records, questions, strict=True):
            uid = q["id"]
            if (pred["id"] != uid or pred["reader_fold"] != fold or pred["gold"] != gold[uid]
                    or pred["split"] != population(uid, fold, assigned)):
                raise ValueError(f"Wrong prediction in {path} for {uid}")
        groups = {key: [r for r in records if r["split"] == key]
                  for key in ("fit_policy", "fit_aux", "held_out_policy")}
        groups["fit"] = groups["fit_policy"] + groups["fit_aux"]
        by_fold[fold] = {key: metrics(part, labels) for key, part in groups.items()}
        pooled.extend(groups["held_out_policy"])
        print(f"Reader {fold}: {json.dumps(by_fold[fold])}", flush=True)
    save(dest / "metrics.json", dict(folds=by_fold, pooled_held_out_policy=metrics(pooled, labels)))
    print(dest / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
