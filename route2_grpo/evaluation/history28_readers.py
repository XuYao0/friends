"""Replay the three frozen 058 Readers on their fitted and held-out questions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..history28.metrics import _hard_metrics
from ..history28.pipeline import bind
from ..history28.preflight import load, local_targets, rows, save, sha


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"File differs from the Reader training run: {path}")


def writer_cards(root, scenes, checkpoint):
    bank = root / "cache" / "writer_sft_scenes"
    verify(bank / "complete.json", checkpoint["cache"]["writer_sft_scenes"])
    summaries = {}
    for name, digest in load(bank / "complete.json").items():
        if name == "source.json":
            continue
        verify(bank / name, digest)
        summaries.update((r["id"], r["summary"]) for r in load(bank / name))
    return {s["id"]: dict(id=s["id"], order=s["order"], text=summaries[s["id"]])
            for s in scenes}


def replay_inputs(data, root, inputs, checkpoint):
    for name in ("labels.json", "scenes.jsonl", "train.jsonl", "test.jsonl",
                 "train_labels.jsonl", "test_labels.jsonl", "manifest.json"):
        verify(data / name, inputs["data"][name])
    labels = load(data / "labels.json")
    train = rows(data / "train.jsonl")
    aux = rows(data / "test.jsonl")
    questions = train + aux
    train_votes = rows(data / "train_labels.jsonl")
    gold = {r["id"]: r["sol"] for r in train_votes + rows(data / "test_labels.jsonl")}
    local = {uid: None if i is None else labels[i]
             for uid, i in local_targets(data, train_votes, labels).items()}
    ids = {r["id"] for r in questions}
    assigned = inputs["reader_held_out_fold"]
    if (len(questions) != len(ids) or ids != gold.keys() or local.keys() != assigned.keys()
            or {r["id"] for r in train} != assigned.keys() or len(aux) != 339):
        raise ValueError("Questions and labels do not match the recorded 058 split")

    reference_run = "reader_memory" in inputs
    trace_name = "reference_inputs.jsonl" if reference_run else "retrieval.jsonl"
    history = {}
    inputs_hash = sha(root / "inputs.json")
    for fold in "ABC":
        folder = root / "reader_sft" / fold
        for name in ("complete.json", trace_name):
            verify(folder / name, checkpoint["files"][f"{fold}/{name}"])
        settings = load(folder / "complete.json")["settings"]
        if settings["inputs"] != inputs_hash:
            raise ValueError(f"Reader {fold} belongs to a different training run")
        split = settings["split"]
        held = {uid for uid, f in assigned.items() if f == fold}
        traces = rows(folder / trace_name)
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
    scenes = rows(data / "scenes.jsonl")
    if reference_run:
        from ..history28.references import load_references

        if inputs["reader_memory"]["type"] != "reference_scenes":
            raise ValueError(f"Unknown Reader input source: {inputs['reader_memory']['type']}")
        memories, sources = load_references(data, scenes, train, aux)
        if sources != inputs["reader_memory"]["sources"]:
            raise ValueError("Reference materials differ from the Reader training run")
        for uid, trace in history.items():
            if trace["source_ids"] != [card["id"] for card in memories[uid]]:
                raise ValueError(f"Reference scenes differ from Reader training for {uid}")
    else:
        cards = writer_cards(root, scenes, checkpoint)
        memories = {uid: [cards[sid] for sid in trace["retrieved"]] for uid, trace in history.items()}
    return labels, questions, gold, local, assigned, memories, history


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


def predict_fold(path, fold, scorer, questions, assigned, memories, history, gold):
    scorer._select(fold)  # Score the fitted examples too, using this fixed LoRA and its own head.
    tmp = path.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf-8") as stream:
        for start in range(0, len(questions), 128):
            batch = questions[start:start + 128]
            inputs = [memories[q["id"]] for q in batch]
            for q, pred in zip(batch, scorer.reader.predict(batch, inputs), strict=True):
                uid = q["id"]
                if pred["id"] != uid:
                    raise ValueError(f"Prediction out of order for Reader {fold}: {uid}")
                entry = dict(pred | history[uid], reader_fold=fold, split=population(uid, fold, assigned),
                             gold=gold[uid])
                stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            print(f"Reader {fold}: {start + len(batch)}/{len(questions)}", flush=True)
    tmp.replace(path)


def metrics(records, labels):
    enc = {label: i for i, label in enumerate(labels)}
    target = np.array([enc[r["gold"]] for r in records], dtype=int)
    predicted = np.array([enc[r["pred"]] for r in records], dtype=int)
    return _hard_metrics(labels, target, predicted)


def changed_vote_hits(held_out, local):
    changed = [r for r in held_out if local[r["id"]] is not None and local[r["id"]] != r["gold"]]
    history_hits = sum(r["pred"] == r["gold"] for r in changed)
    local_hits = sum(r["pred"] == local[r["id"]] for r in changed)
    return dict(n=len(changed), history_hits=history_hits, local_hits=local_hits,
                other=len(changed) - history_hits - local_hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("experiment", "out", "model"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    root = args.out / "reward-training"
    dest = args.out / "reader-diagnostics"
    inputs = load(root / "inputs.json")
    checkpoint = load(root / "reader_sft" / "complete.json")
    labels, questions, gold, local, assigned, memories, history = replay_inputs(
        args.experiment / "data", root, inputs, checkpoint)
    source = dict(inputs=sha(root / "inputs.json"), reader_sft=sha(root / "reader_sft/complete.json"),
                  labels=labels, input_source="recorded reader_sft retrieval and SFT Writer summaries")
    if "reader_memory" in inputs:
        source["input_source"] = inputs["reader_memory"]
    bind(dest / "source.json", source)
    scorer = None
    by_fold, pooled = {}, []
    for fold in "ABC":
        path = dest / f"{fold}.jsonl"
        if not path.exists():
            if scorer is None:
                scorer = load_scorer(args.model, root, inputs, checkpoint, labels, assigned)
            predict_fold(path, fold, scorer, questions, assigned, memories, history, gold)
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
    changed = changed_vote_hits(pooled, local)
    save(dest / "metrics.json", dict(folds=by_fold, pooled_held_out_policy=metrics(pooled, labels),
                                     changed_held_out_policy=changed))
    print("Changed Sol primary (held out):", json.dumps(changed), flush=True)
    print(dest / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
