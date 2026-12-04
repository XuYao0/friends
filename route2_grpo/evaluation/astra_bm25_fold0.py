"""Evaluate fixed Astra-query BM25 evidence with the frozen memory-first Fold 0 classifier."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from memory_engine.prompts import format_retrieval_tool_output
from memory_engine.retriever import RetrievalResult, RetrievedFastRecord, SearchQuery
from route2_grpo.evaluation.astra_bm25_metrics import summarize
from route2_grpo.evaluation.astra_fold0_no_memory import DATA_FILE, DATA_SHA, frozen_checkpoint, load_fold
from route2_grpo.models.recognizer import load_composite_store_snapshot
from route2_grpo.models.scorer import (
    EMOTIONS, EMOTION_TO_ID, SCORER_TEMPLATE_VERSIONS, _load_hf_tokenizer, compute_input_sha256,
    load_lora_scorer, parse_tool_output_sections, render_scorer_input,
)
from route2_grpo.protocol.episode_manifest import digest, file_hash, read_json, require, write_json
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic
from route2_grpo.training.recent_scene_ablation import FixedHistory, INPUTS
from route2_grpo.training.train_scorer import _collate_right_padded, build_length_bucket_batches, validate_oof_row

RUN = "memory_scorer_027_memfirst_f0"
OOF_SHA = "2145d5a3e285e1bb90b7c9cdfb1467406b58a9225e8d74e9bad8f6a79468acf1"
WEIGHTS = {
    "classifier_head.pt": "2cc968d7a656ce11431ac5ad6967ec42cfd3d5b4c3af1bf995181c3d3ee27366",
    "lora_adapter/adapter_model.safetensors": "f25e9dfaf8d1d3b7b46329c5a9354df76ce1f35d046333f0482eb5d4a96fdd1a",
    "lora_adapter/adapter_config.json": "24ae3cbb2d3528bba4a4df2c5591f846d72fdd87fab15b733fecb19adaa6d799",
}
MAX_LENGTH = 4608
SEED = 42
META = ("sample_id", "fold", "season", "episode", "episode_group", "gold_emotion")
ARMS = ("A", "B", "C")


@contextmanager
def publish_directory(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        yield stage
        stage.rename(path)


def match_controls(lengths, pool, true, sample_id):
    """Match each true slot to an unused, nearest-token-count scene. Break ties independently by ID."""
    available = list(pool)  # Stable record_id order from the frozen bank.
    require(len(available) >= len(true), f"Too few causal control scenes for {sample_id}")
    rng = random.Random(f"{SEED}/{sample_id}")
    controls = []
    for rid in true:
        nearest = min(abs(lengths[c] - lengths[rid]) for c in available)
        choices = [c for c in available if abs(lengths[c] - lengths[rid]) == nearest]
        chosen = rng.choice(choices)
        controls.append(chosen)
        available.remove(chosen)
    return controls


def memory_text(row, cards, scenes, *, keep_position):
    if not cards and not scenes:
        return f"Current position: S{row['season']:02d}E{row['episode']:02d}" if keep_position else None
    hits = [RetrievedFastRecord(s, "bm25", 0., [], []) for s in scenes]
    return format_retrieval_tool_output(RetrievalResult(SearchQuery(), cards, hits),
                                        current_season=row["season"], current_episode=row["episode"])


def quantiles(values):
    values = sorted(values)
    return {"n": len(values), "mean": sum(values) / len(values), "median": values[(len(values)-1)//2],
            "p95": values[(95*len(values)+99)//100-1], "max": values[-1]} if values else {"n": 0}


def stage_inputs(rows, original, store, tokenizer, out, signature):
    history = FixedHistory(store)
    records = {r.record_id: r for r in store.fast_records if not r.skipped}
    cards = {c.card_id: c for c in store.character_cards}
    lengths = {rid: len(tokenizer.encode(text, add_special_tokens=False)) for rid, text in history.scene_text.items()}
    sorted_ids = sorted(records)
    evidence, rendered = [], {}
    gaps, prompt_gaps = [], []
    probe_counts = Counter()

    def register(row, text):
        prompt = render_scorer_input(row["local_dialogue"], row["target"], tool_output=text,
                                     max_seq_len=MAX_LENGTH, tokenizer=tokenizer, prompt_layout="memory_first")
        require(not prompt.truncated, f"Truncated evidence for {row['sample_id']}; cannot compare complete scenes")
        if prompt.input_sha256 not in rendered:
            ids = tokenizer.encode(prompt.text, add_special_tokens=False)
            rendered[prompt.input_sha256] = {"input_sha256": prompt.input_sha256, "text": prompt.text,
                                              "token_len": len(ids), "tokens_sha256": digest(ids)}
        return prompt.input_sha256

    for row in rows:
        sid = row["sample_id"]
        card = history.evidence(row)["card_id"]
        fixed_cards = [cards[card]] if card else []
        require(all(c.season_end < row["season"] for c in fixed_cards), f"Future card: {sid}")
        hits = row["recalled_fast_records"]
        excluded = {h["record_id"] for h in hits}
        require(len(excluded) == len(hits), f"Duplicate original scene: {sid}")
        for h in hits:
            scene = records[h["record_id"]]
            require(h["slot_source"] in {"bm25", "recent_update"} and
                    scene.end_order == h["end_order"] < row["target_order"] and
                    scene.end_scene_pk == h["end_scene_pk"] != row["scene_pk"], f"Invalid source hit: {sid}")
        true = [h["record_id"] for h in hits if h["slot_source"] == "bm25"]
        controls = []
        if true:
            pool = [rid for rid in sorted_ids if rid not in excluded and records[rid].end_order < row["target_order"]
                    and records[rid].end_scene_pk != row["scene_pk"]]
            controls = match_controls(lengths, pool, true, sid)
        actual = memory_text(row, fixed_cards, [records[r] for r in true], keep_position=bool(true))
        if true:
            old_blocks = parse_tool_output_sections(row["tool_output"])[2]
            real_blocks = parse_tool_output_sections(actual)[2]
            require(real_blocks == [b for b in old_blocks if b.startswith("[BM25 #")],
                    f"BM25 text differs from the frozen Astra retrieval: {sid}")
        no_scenes = memory_text(row, fixed_cards, [], keep_position=bool(true))
        ref = register(row, no_scenes)
        by_arm = dict.fromkeys(ARMS, ref)
        if true:
            by_arm["B"] = register(row, actual)
            substitute = memory_text(row, fixed_cards, [records[c] for c in controls], keep_position=True)
            by_arm["C"] = register(row, substitute)
            require(len(set(by_arm.values())) == 3, f"Non-distinct intervention prompts: {sid}")
            gaps.extend(abs(lengths[r] - lengths[c]) for r, c in zip(true, controls, strict=True))
            prompt_gaps.append(abs(rendered[by_arm["B"]]["token_len"] - rendered[by_arm["C"]]["token_len"]))
        entry = {k: row[k] for k in META}
        entry.update(target_order=row["target_order"], scene_pk=row["scene_pk"], card_id=card,
                     bm25_count=len(true), control_count=len(controls), bm25_ids=true, control_ids=controls,
                     excluded_recent_ids=[h["record_id"] for h in hits if h["slot_source"]=="recent_update"],
                     bm25_tokens=[lengths[r] for r in true], control_tokens=[lengths[c] for c in controls],
                     inputs=by_arm)
        # Additional original-view checks with confident original predictions in both input types.
        probe_type = "memory" if row["tool_output"] else "dialog"
        old = original[sid]
        margin = sorted(old["logits"], reverse=True)
        if probe_counts[probe_type] < 8 and margin[0] - margin[1] >= 0.5:
            probe_hash = register(row, row["tool_output"])
            require(probe_hash == old["input_sha256"], f"Original prompt mismatch: {sid}")
            entry["original_probe"] = {"input_sha256": probe_hash, "pred_emotion": old["pred_emotion"],
                                       "logits": old["logits"]}
            probe_counts[probe_type] += 1
        evidence.append(entry)

    hist = Counter(r["bm25_count"] for r in evidence)
    require(hist == {0: 2058, 1: 74, 2: 62, 3: 46, 4: 29, 5: 955}, "Unexpected Fold 0 hit counts")
    require(probe_counts == {"memory": 8, "dialog": 8}, "Original-view probe coverage changed")
    write_jsonl_atomic(out / "evidence.jsonl", evidence)
    write_jsonl_atomic(out / "inputs.jsonl", rendered.values())
    write_json(out / "preparation.json", {
        "signature": signature, "total": len(rows), "hit_count": len(rows)-hist[0], "bm25_count_histogram": hist,
        "with_target_card": sum(bool(r["card_id"]) for r in evidence), "distinct_inputs_including_probes": len(rendered),
        "scene_abs_token_difference": quantiles(gaps), "B_C_abs_prompt_token_difference": quantiles(prompt_gaps),
        "max_input_tokens": max(r["token_len"] for r in rendered.values()), "truncated_inputs": 0,
        "original_view_probes": dict(probe_counts),
        "files": {n: file_hash(out / n) for n in ("evidence.jsonl", "inputs.jsonl")},
    })


def evaluate(prepared, out, checkpoint, model_path, batch_size, protocol, *, device="cuda"):
    import torch
    model, tokenizer, _ = load_lora_scorer(checkpoint, model_path, expected_fold=0, expected_protocol_sha256=protocol,
                                          expected_template_version=SCORER_TEMPLATE_VERSIONS["memory_first"],
                                          device=device, attn_implementation="sdpa")
    require(not model.training, "Frozen classifier must run in evaluation mode")
    items, scores = [], {}
    for r in iter_jsonl(prepared / "inputs.jsonl"):
        ids = tokenizer.encode(r["text"], add_special_tokens=False)
        require(compute_input_sha256(r["text"]) == r["input_sha256"] and digest(ids) == r["tokens_sha256"]
                and len(ids) == r["token_len"] <= MAX_LENGTH, "Prepared prompt or tokenizer mismatch")
        items.append({"input_sha256": r["input_sha256"], "input_ids": ids, "token_len": len(ids)})
    batches = build_length_bucket_batches([r["token_len"] for r in items], batch_size, shuffle=False)
    with torch.inference_mode():
        for number, indices in enumerate(batches, 1):
            batch = [items[i] for i in indices]
            tensors = _collate_right_padded(batch, pad_token_id=tokenizer.pad_token_id, include_labels=False)
            pred = model(**{k: v.to(device) for k, v in tensors.items()})
            for row, logits, lp in zip(batch, pred["logits"].float().cpu().tolist(),
                                       pred["log_probs"].float().cpu().tolist(), strict=True):
                scores[row["input_sha256"]] = dict(pred_emotion=EMOTIONS[logits.index(max(logits))],
                                                   logits=logits, log_probs=lp, input_sha256=row["input_sha256"],
                                                   token_len=row["token_len"])
            if number % 50 == 0:
                print(f"Scored {len(scores)}/{len(items)} distinct prompts", flush=True)
    rows = list(iter_jsonl(prepared / "evidence.jsonl"))
    probes = []
    for r in rows:
        if orig := r.get("original_probe"):
            new = scores[orig["input_sha256"]]
            probes.append({
                "sample_id": r["sample_id"], "reference_prediction": orig["pred_emotion"],
                "reloaded_prediction": new["pred_emotion"], "same_prediction": orig["pred_emotion"] == new["pred_emotion"],
                "max_abs_logit_difference": max(abs(a-b) for a, b in zip(orig["logits"], new["logits"], strict=True)),
            })
    require(len(probes) == 16, "Missing original-view probes")
    results = {}
    for arm in ARMS:
        preds = []
        for r in rows:
            scored = scores[r["inputs"][arm]]
            pred = {**{k: r[k] for k in META}, **scored,
                    "gold_log_prob": scored["log_probs"][EMOTION_TO_ID[r["gold_emotion"]]]}
            validate_oof_row(pred)
            preds.append(pred)
        write_jsonl_atomic(out / f"predictions_{arm}.jsonl", preds)
        results[arm] = preds
    write_json(out / "original_probes.json", probes)
    write_json(out / "comparison.json", summarize(rows, results))
    passed = all(p["same_prediction"] for p in probes)
    write_json(out / "run.json", {"batch_size": batch_size, "model_dir": str(model_path),
                                  "original_probe_predictions_agree": passed,
                                  "preparation_sha256": file_hash(prepared / "preparation.json"),
                                  "files": {p.name: file_hash(p) for p in sorted(out.iterdir())}})
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-run", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path(".runs/astra_bm25_fold0"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    require(args.batch_size >= 1, "Batch size must be positive")
    require(args.model_dir.is_dir(), "Supply the local Qwen2.5-7B-Instruct directory")
    source = args.checkpoint_run or args.bundle_dir / "runs" / RUN
    rows, old = load_fold(args.data or args.bundle_dir / DATA_FILE, source / "oof_preds_fold0.jsonl", original_sha=OOF_SHA)
    snapshot = args.bundle_dir / "composite_memory_016_023.json"
    require(file_hash(snapshot) == INPUTS[snapshot.name], "Frozen memory snapshot changed")
    protocol = rows[0]["protocol_sha256"]
    require(all(r["protocol_sha256"] == protocol for r in rows), "Mixed training protocols")
    signature = {"recipe": "single_bm25_target_card_v1", "weights": WEIGHTS, "original_oof_sha256": OOF_SHA,
                 "data_sha256": DATA_SHA, "memory_sha256": INPUTS[snapshot.name], "seed": SEED,
                 "tokenizer_files": {f: file_hash(args.model_dir / f) for f in ("tokenizer_config.json", "tokenizer.json")},
                 "model": "Qwen/Qwen2.5-7B-Instruct", "layout": "memory_first", "protocol_sha256": protocol}
    prepared = args.out_dir / "prepared"
    with frozen_checkpoint(source, WEIGHTS) as checkpoint:
        if not prepared.exists():
            tok = _load_hf_tokenizer(args.model_dir, trust_remote_code=False)
            with publish_directory(prepared) as staged:
                stage_inputs(rows, old, load_composite_store_snapshot(snapshot), tok, staged, signature)
        info = read_json(prepared / "preparation.json")
        require(info["signature"] == signature and all(file_hash(prepared / f) == h for f,h in info["files"].items()),
                "Prepared artifact fingerprint mismatch")
        print(f"Prepared {info['total']} rows, {info['hit_count']} with BM25 hits: {prepared.resolve()}", flush=True)
        if args.prepare_only:
            return
        output = args.out_dir / "scored"
        require(not output.exists(), f"Scored output already exists: {output}")
        with publish_directory(output) as staged:
            passed = evaluate(prepared, staged, checkpoint, args.model_dir, args.batch_size, protocol)
        print(f"Saved three paired arms to {output.resolve()}")
        require(passed, f"Original-view predictions differ. Inspect {output / 'original_probes.json'} before using these scores.")


if __name__ == "__main__":
    main()
