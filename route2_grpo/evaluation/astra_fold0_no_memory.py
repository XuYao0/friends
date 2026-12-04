"""Re-evaluate the frozen Astra-query Fold 0 classifier with dialogue alone."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from route2_grpo.models.scorer import EMOTIONS, EMOTION_TO_ID, load_lora_scorer
from route2_grpo.protocol.episode_manifest import file_hash, require, write_json
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic
from route2_grpo.training.train_scorer import (
    _collate_right_padded, _tokenize_items, build_length_bucket_batches,
    compute_classification_and_nll_metrics, validate_oof_row,
)

EXPERIMENT = "030_Astra检索词分类头_fold0_去除全部记忆"
ASTRA_RUN = "memory_scorer_027_astra_f0"
DATA_FILE = "train_all_mem_from_027_astra_9638.jsonl"
DATA_SHA = "65e598b5f33b4b70ec0c6178544fb618eedf7d13002ed4d1eb56949d996f5424"
OOF_SHA = "7b4fadd7998b3327bd1582f848aa955cb2d8ee956d00740e35f8127130f8d7ad"
CHECKPOINT_HASHES = {
    "classifier_head.pt": "a53e20066dc980dad3c3aa38da4cde1e9361ec077c070d9559bfe6f6667cefef",
    "lora_adapter/adapter_model.safetensors": "171dc89e77f7f894480c47afb2c781c1a20a4eb5fed0e84175fe412e62233434",
    "lora_adapter/adapter_config.json": "f41f8a311987fb4a5730af2bc7b70dd9bb862d36e7f8ec2d124ea37d9a5137b5",
}


def load_fold(data, original, *, original_sha=OOF_SHA):
    require(file_hash(data) == DATA_SHA, f"Expected frozen Astra-query dataset: {data}")
    require(file_hash(original) == original_sha, f"Expected frozen Astra predictions: {original}")
    baseline = {r["sample_id"]: r for r in iter_jsonl(original)}
    rows = [r for r in iter_jsonl(data) if r["fold"] == 0]
    require(len(rows) == len(baseline) == 3224, "Incomplete Fold 0")
    require({r["sample_id"] for r in rows} == baseline.keys(), "Fold 0 sample IDs differ")
    for r in rows:
        before = baseline[r["sample_id"]]
        require(before["fold"] == 0 and r["gold_emotion"] == before["gold_emotion"],
                f"Fold or label mismatch: {r['sample_id']}")
    return rows, baseline


@contextmanager
def frozen_checkpoint(source, hashes=CHECKPOINT_HASHES):
    with TemporaryDirectory() as tmp:
        checkpoint = source / "checkpoint_fold0"
        if not checkpoint.is_dir():
            with ZipFile(source / "checkpoint_fold0.zip") as archive:
                for name in hashes:
                    archive.extract(f"checkpoint_fold0/{name}", tmp)
            checkpoint = Path(tmp) / "checkpoint_fold0"
        for name, expected in hashes.items():
            require(file_hash(checkpoint / name) == expected, f"Wrong Astra classifier: {name}")
        yield checkpoint


def predict(rows, baseline, checkpoint, model_path, batch_size):
    import torch

    model, tokenizer, _ = load_lora_scorer(
        checkpoint, model_path, expected_fold=0, expected_protocol_sha256=rows[0]["protocol_sha256"],
        expected_template_version="route2_scorer_v1", device="cuda", attn_implementation="sdpa",
    )
    # Only these fields can reach the tokenizer. Gold and retrieved evidence stay outside.
    inputs = [{key: r[key] for key in ("sample_id", "local_dialogue", "target")} for r in rows]
    items, _ = _tokenize_items(inputs, tokenizer=tokenizer, mode="dialog_only", max_seq_len=4608)
    batches = build_length_bucket_batches([item["token_len"] for item in items], batch_size, shuffle=False)
    by_id = {}
    with torch.inference_mode():
        for batch_no, indices in enumerate(batches, 1):
            batch = [items[i] for i in indices]
            tensors = _collate_right_padded(batch, pad_token_id=tokenizer.pad_token_id, include_labels=False)
            scores = model(**{k: v.to("cuda") for k, v in tensors.items()})
            logits = scores["logits"].float().cpu().tolist()
            log_probs = scores["log_probs"].float().cpu().tolist()
            for item, values, probs in zip(batch, logits, log_probs, strict=True):
                by_id[item["sample_id"]] = dict(
                    pred_emotion=EMOTIONS[values.index(max(values))], logits=values, log_probs=probs,
                    input_sha256=item["input_sha256"], token_len=item["token_len"],
                )
            if batch_no % 25 == 0:
                print(f"Scored {len(by_id)}/{len(rows)}", flush=True)

    predictions = []
    for r in rows:
        before = baseline[r["sample_id"]]
        prediction = by_id[r["sample_id"]]
        changed = prediction["input_sha256"] != before["input_sha256"]
        require(changed == bool(r["tool_output"]), f"Unexpected input change: {r['sample_id']}")
        row = {k: r[k] for k in ("sample_id", "fold", "season", "episode", "episode_group", "gold_emotion")}
        row.update(prediction, gold_log_prob=prediction["log_probs"][EMOTION_TO_ID[r["gold_emotion"]]],
                   original_tool_output=changed, original_pred_emotion=before["pred_emotion"],
                   original_input_sha256=before["input_sha256"])
        validate_oof_row(row)
        predictions.append(row)
    return predictions


def compare(rows, baseline):
    before = [baseline[r["sample_id"]] for r in rows]
    full = compute_classification_and_nll_metrics(before)
    removed = compute_classification_and_nll_metrics(rows)
    return {
        "original": full, "without_memory": removed,
        "delta_pp": {k: 100 * (removed[k] - full[k]) for k in ("accuracy", "weighted_f1", "macro_f1")},
        "changed_predictions": sum(r["pred_emotion"] != b["pred_emotion"] for r, b in zip(rows, before)),
        "wrong_to_correct": sum(r["pred_emotion"] == r["gold_emotion"] != b["pred_emotion"]
                                for r, b in zip(rows, before)),
        "correct_to_wrong": sum(b["pred_emotion"] == r["gold_emotion"] != r["pred_emotion"]
                                for r, b in zip(rows, before)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, help="New result directory on persistent storage")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    require(args.batch_size > 0, "Expected a positive inference batch size")
    bundle = args.bundle_dir.resolve()
    out = args.out_dir or bundle.parent / "experiment" / EXPERIMENT / "runs" / "fold0"
    require(not out.exists(), f"Results already exist: {out}. Select another --out-dir to repeat.")
    source = bundle / "runs" / ASTRA_RUN
    rows, baseline = load_fold(bundle / DATA_FILE, source / "oof_preds_fold0.jsonl")
    with frozen_checkpoint(source) as checkpoint:
        predictions = predict(rows, baseline, checkpoint, args.model_dir, args.batch_size)

    groups = {"all": predictions,
              "original_tool_output": [r for r in predictions if r["original_tool_output"]],
              "original_dialog_only": [r for r in predictions if not r["original_tool_output"]]}
    comparisons = {name: compare(group, baseline) for name, group in groups.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "fold0"
        pred_path = staged / "predictions.jsonl"
        write_jsonl_atomic(pred_path, predictions)
        write_json(staged / "summary.json", {
            "fold": 0, "original_run": ASTRA_RUN, "protocol_sha256": rows[0]["protocol_sha256"],
            "data_sha256": DATA_SHA, "original_predictions_sha256": OOF_SHA,
            "checkpoint_sha256": CHECKPOINT_HASHES, "model_path": str(args.model_dir.resolve()),
            "batch_size": args.batch_size, "emotion_order": list(EMOTIONS),
            "view": "dialog_only", "predictions_sha256": file_hash(pred_path), "comparisons": comparisons,
        })
        staged.rename(out)
    for name, report in comparisons.items():
        old, new, delta = report["original"], report["without_memory"], report["delta_pp"]
        print(f"{name} (n={new['count']})  Acc {old['accuracy']:.2%} -> {new['accuracy']:.2%} "
              f"({delta['accuracy']:+.2f} pp)  W-F1 {old['weighted_f1']:.2%} -> {new['weighted_f1']:.2%} "
              f"({delta['weighted_f1']:+.2f} pp)")
    print(f"Saved {out.resolve()}")


if __name__ == "__main__":
    main()
