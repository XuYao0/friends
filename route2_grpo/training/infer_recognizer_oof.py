"""Run fold-isolated two-round generation, causal retrieval and episode-cluster evaluation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
from itertools import islice, zip_longest
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

FRIENDS = Path(__file__).resolve().parents[2]
if str(FRIENDS) not in sys.path:
    sys.path.insert(0, str(FRIENDS))

from memory_engine.prompts import EMOTIONS, format_retrieval_tool_output
from memory_engine.retriever import retrieve
from memory_engine.store import _directory_lock
from route2_grpo.data.blind_queries import RETRIEVAL
from route2_grpo.models import recognizer as rec
from route2_grpo.models.scorer import HAS_TORCH
from route2_grpo.protocol.episode_manifest import digest, file_hash, read_json, require, write_json
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic
from route2_grpo.training.export_recognizer_bundle import (
    EVAL, SNAPSHOT, VAULT, RECOGNIZER, FROZEN_SHA256, verify_frozen,
)
from route2_grpo.training.train_recognizer_sft import MODEL, load_backbone
from route2_grpo.training.train_scorer import (
    StandaloneGoldVault, _metrics_from_group_picks, _summarize_bootstrap_samples,
)

MEM_FIELDS = ("searched", "query", "tool_output", "recalled_card_ids", "recalled_fast_records",
              "r1_action", "r1_strict_format_ok", "r2_strict_format_ok")
METRICS = ("weighted_f1", "macro_f1", "accuracy")


def replay(row, query, store):
    params = dict(RETRIEVAL)
    top_k = params.pop("bm25_slots") + params["recency_slots"]
    result = retrieve(store, query, top_k=top_k, target_order=row["target_order"],
                      current_scene_pk=row["scene_pk"], target_season=row["season"], **params)
    hits = []
    for hit in result.fast_records:
        record = hit.record
        if not (record.end_order < row["target_order"] and record.end_scene_pk != row["scene_pk"]):
            raise AssertionError(f"Noncausal fast record {record.record_id} for {row['sample_id']}")
        hits.append(dict(record_id=record.record_id, end_order=record.end_order, end_scene_pk=record.end_scene_pk,
                         score=hit.score, slot_source=hit.slot_source, matched_people=hit.matched_people,
                         matched_keywords=hit.matched_keywords))
    for card in result.character_cards:
        if card.season_end >= row["season"]:
            raise AssertionError(f"Noncausal card {card.card_id} for {row['sample_id']}")
    return dict(tool_output=format_retrieval_tool_output(result, current_season=row["season"],
                                                         current_episode=row["episode"]),
                recalled_fast_records=hits, recalled_card_ids=[c.card_id for c in result.character_cards])


def infer_batch(rows, fold, store, generate):
    require(all(type(r["fold"]) is int and r["fold"] == fold for r in rows), "OOF fold mismatch")
    prompts = [rec.build_round1_inference_messages(r["local_dialogue"], r["target"]) for r in rows]
    records, followups, pending = [], [], []
    for row, raw in zip(rows, generate(prompts), strict=True):
        r1 = rec.parse_round1_output(raw)
        searched = r1["action"] == "search_memory"
        record = dict(sample_id=row["sample_id"], fold=fold, searched=searched, r1_action=r1["action"],
                      query=r1["query"], r1_strict_format_ok=r1["strict_format_ok"], r1_raw=raw,
                      r1_error=r1["error"], r1_has_think=r1["has_think"], r2_strict_format_ok=None,
                      r2_error=None, r2_raw=None, r2_has_think=None, pred_emotion=r1["emotion"],
                      tool_output=None, recalled_card_ids=[], recalled_fast_records=[])
        if searched:
            record.update(replay(row, r1["query"], store))
            followups.append(rec.build_round2_inference_messages(row["local_dialogue"], row["target"],
                                     raw, r1["query"], record["tool_output"]))
            pending.append(record)
        records.append(record)
    if pending:
        for record, raw in zip(pending, generate(followups), strict=True):
            r2 = rec.parse_round2_output(raw)
            record.update(r2_raw=raw, r2_strict_format_ok=r2["strict_format_ok"], r2_error=r2["error"],
                          r2_has_think=r2["has_think"], pred_emotion=r2["emotion"])
    return records


def make_generator(base_path, checkpoint, max_seq_len, max_new_tokens):
    from peft import PeftModel
    import torch
    from transformers import AutoTokenizer, GenerationConfig
    tokenizer = AutoTokenizer.from_pretrained(base_path, padding_side="left")
    if tokenizer.pad_token_id is None:
        require(tokenizer.eos_token is not None, "Tokenizer has neither pad_token nor eos_token")
        tokenizer.pad_token = tokenizer.eos_token
    require(digest([tokenizer.chat_template, tokenizer.get_vocab()]) ==
            read_json(checkpoint / "sft_meta.json")["tokenizer_sha256"], "Checkpoint tokenizer mismatch")
    model = PeftModel.from_pretrained(load_backbone(base_path), checkpoint).eval()
    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                              eos_token_id=eos_ids,
                              pad_token_id=tokenizer.pad_token_id, use_cache=True)

    def generate(conversations):
        rendered = [tokenizer.apply_chat_template(m, tools=rec.QWEN_SEARCH_MEMORY_TOOLS,
                    tokenize=False, add_generation_prompt=True) for m in conversations]
        inputs = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
        width = inputs.input_ids.shape[1]
        require(width + max_new_tokens <= max_seq_len,
                f"Generation needs {width}+{max_new_tokens} tokens, limit {max_seq_len}; no truncation")
        with torch.inference_mode():
            output = model.generate(**inputs.to("cuda"), generation_config=config)
        stop = config.eos_token_id
        terminators = set(stop if isinstance(stop, list) else [stop])
        continuations = []
        for ids in output[:, width:].tolist():
            end = next((i for i, token in enumerate(ids) if token in terminators), len(ids))
            continuations.append(ids[:end])
        return tokenizer.batch_decode(continuations, skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False)
    return generate


def _group_counts(rows):
    # Keep invalid generations in gold support and the accuracy denominator. They
    # have no predicted class and add no true positives. No artificial label/NLL.
    sup, pred, tp = ([0] * len(EMOTIONS) for _ in range(3))
    for row in rows:
        g = EMOTIONS.index(row["gold_emotion"])
        sup[g] += 1
        if row["pred_emotion"] is not None:
            p = EMOTIONS.index(row["pred_emotion"])
            pred[p] += 1
            tp[g] += int(g == p)
    return len(rows), sum(tp), 0., tuple(tp), tuple(sup), tuple(pred)


def _metrics(picks, groups):
    values = _metrics_from_group_picks(picks, *groups)
    return dict(zip(METRICS, values[:3], strict=True))


def slice_summary(rows):
    if not rows:
        return {"count": 0}
    n = len(rows)
    searched = sum(r["searched"] for r in rows)
    r2_ok = sum(r["r2_strict_format_ok"] is True for r in rows)
    groups = [[value] for value in _group_counts(rows)]
    return dict(count=n, **_metrics([0], groups), searched=searched,
                search_rate=searched / n, r1_invalid=sum(r["r1_action"] == "invalid" for r in rows),
                r2_invalid=sum(r["searched"] and r["pred_emotion"] is None for r in rows),
                r1_strict_rate=sum(r["r1_strict_format_ok"] for r in rows) / n,
                r2_strict_rate=r2_ok / searched if searched else None,
                strict_format_rate=sum(r["r1_strict_format_ok"] and
                    (not r["searched"] or r["r2_strict_format_ok"]) for r in rows) / n)


def summarize(rows, iterations=10000, seed=42):
    require(rows and iterations > 0, "Cannot bootstrap empty results")
    groups = defaultdict(list)
    for row in rows:
        groups[row["episode_group"]].append(row)
    counts = list(zip(*(_group_counts(groups[k]) for k in sorted(groups))))
    indices = range(len(groups))
    point = _metrics(indices, counts)
    samples = {k: [] for k in METRICS}
    rng = random.Random(seed)
    for _ in range(iterations):
        for k, val in _metrics(rng.choices(indices, k=len(groups)), counts).items():
            samples[k].append(val)
    slices = {}
    for positive in (False, True):
        label = "exp014_positive" if positive else "exp014_negative"
        subset = [r for r in rows if r["exp014_needs_long_history"] == positive]
        slices[label] = slice_summary(subset)
        for neutral in (True, False):
            key = "neutral" if neutral else "non_neutral"
            slices[f"{label}_{key}"] = slice_summary([r for r in subset if (r["gold_emotion"] == "neutral") == neutral])
    for neutral in (True, False):
        key = "gold_neutral" if neutral else "gold_non_neutral"
        slices[key] = slice_summary([r for r in rows if (r["gold_emotion"] == "neutral") == neutral])
    return dict(overall=slice_summary(rows), slices=slices,
                by_fold={str(f): slice_summary([r for r in rows if r["fold"] == f]) for f in range(3)},
                bootstrap=dict(num_iters=iterations, num_episode_groups=len(groups), ci_level=.95, seed=seed,
                               metrics={k: _summarize_bootstrap_samples(point[k], samples[k]) for k in METRICS}))


def run_fold(rows, fold, directory, store, generator_factory, *, batch_size, signature, provenance=None):
    """Atomic completed batches. Input/model/config changes use a different resume directory."""
    require(batch_size > 0, "Invalid batch size")
    selected = [r for r in rows if r["fold"] == fold]
    path = directory / ".batches" / f"fold{fold}" / signature
    path.mkdir(parents=True, exist_ok=True)
    results = []
    generate = None
    with _directory_lock(path, exclusive=True):
        for i in range(0, len(selected), batch_size):
            batch = selected[i:i + batch_size]
            shard = path / f"{i:05d}.jsonl"
            if shard.exists():
                records = list(iter_jsonl(shard))
            else:
                if generate is None:
                    generate = generator_factory()
                records = infer_batch(batch, fold, store, generate)
                write_jsonl_atomic(shard, records)
            require([(r["sample_id"], r["fold"]) for r in records] ==
                    [(r["sample_id"], fold) for r in batch], f"Batch identity mismatch: {shard}")
            results.extend(records)
            if i % (batch_size * 10) == 0:
                print(f"fold={fold} completed={len(results)}/{len(selected)}", flush=True)
        final = directory / f"oof_recognizer_fold{fold}.jsonl"
        with _directory_lock(directory, exclusive=True):
            write_jsonl_atomic(final, results)
            write_json(final.with_suffix(".json"), dict(fold=fold, rows=len(results), sha256=file_hash(final),
                                                        signature=signature, provenance=provenance))
    return results


def read_completed_fold(directory, fold, rows, inputs, checkpoint_sha):
    final = directory / f"oof_recognizer_fold{fold}.jsonl"
    with _directory_lock(directory, exclusive=False):
        receipt = read_json(final.with_suffix(".json"))
        provenance = receipt["provenance"]
        require(receipt["fold"] == fold and receipt["sha256"] == file_hash(final)
                and provenance["inputs"] == inputs and provenance["checkpoint_meta_sha256"] == checkpoint_sha,
                f"Fold {fold} input, checkpoint or prediction checksum mismatch")
        records = list(iter_jsonl(final))
    expected = [r["sample_id"] for r in rows if r["fold"] == fold]
    require(len(expected) == receipt["rows"] and
            [(r["sample_id"], r["fold"]) for r in records] == [(sid, fold) for sid in expected],
            f"Fold {fold} completed predictions differ from requested population")
    return records, provenance


def publish_oof(rows, predictions, out, *, iterations=10000, provenance=None):
    by_id = {r["sample_id"]: r for r in predictions}
    require(len(predictions) == len(by_id) == len(rows) and set(by_id) == {r["sample_id"] for r in rows},
            "Incomplete or duplicate OOF coverage")
    oof, memory = [], []
    for row in rows:
        pred = by_id[row["sample_id"]]
        require(pred["fold"] == row["fold"], f"Cross-fold prediction: {row['sample_id']}")
        oof.append({**row, **pred})
        memory.append({**row, **{k: pred[k] for k in MEM_FIELDS}})
    summary = summarize(oof, iterations)
    n = len(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with _directory_lock(out, exclusive=True), TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        for stem, data in ((f"oof_recognizer_sft_{n}", oof), (f"train_all_mem_from_sft_{n}", memory)):
            filename = stem + ".jsonl"
            count = write_jsonl_atomic(stage / filename, data)
            report = dict(**summary, total_samples=count, dataset_file=filename,
                          dataset_sha256=file_hash(stage / filename), provenance=provenance)
            write_json(stage / (stem + "_summary.json"), report)
        for path in sorted(stage.iterdir(), key=lambda p: p.suffix != ".jsonl"):
            path.replace(out / path.name)
    return summary


def check_checkpoint(path, fold, vault_sha):
    meta = read_json(path / "sft_meta.json")
    require(meta["task"] == "recognizer" and type(meta["fold"]) is int and meta["fold"] == fold
            and meta["template_version"] == rec.RECOGNIZER_TEMPLATE_VERSION
            and meta["vault_sha256"] == vault_sha and meta["data_sha256"] == FROZEN_SHA256[RECOGNIZER]
            and meta["reload_max_abs_diff"] == 0., f"Wrong or unverified OOF checkpoint: {path}")
    require(file_hash(path / "adapter_model.safetensors") == meta["adapter_sha256"]
            and file_hash(path / "adapter_config.json") == meta["adapter_config_sha256"],
            f"Adapter checksum mismatch: {path}")
    return file_hash(path / "sft_meta.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-data", type=Path, default=Path(EVAL))
    p.add_argument("--memory-snapshot", type=Path, default=Path(SNAPSHOT))
    p.add_argument("--vault", type=Path, default=Path(VAULT))
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--fold", choices=("0", "1", "2", "all"), default="all")
    p.add_argument("--merge-oof", action="store_true", help="Merge previously completed batches on CPU")
    p.add_argument("--model-name-or-path", default=MODEL)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--max-seq-len", type=int, default=12288)
    p.add_argument("--limit", type=int, help="Maximum total examples for this smoke run")
    args = p.parse_args(argv)
    require(args.batch_size > 0 and args.max_seq_len > args.max_new_tokens > 0, "Invalid decoding limits")
    vault_sha = verify_frozen(args.vault, VAULT)
    hashes = {"eval": file_hash(args.eval_data), "snapshot": file_hash(args.memory_snapshot), "vault": vault_sha}
    manifest_path = args.eval_data.with_name("bundle_manifest.json")
    if manifest_path.exists():
        files = read_json(manifest_path)["files"]
        require(hashes["eval"] == files[EVAL]["sha256"] and hashes["snapshot"] == files[SNAPSHOT]["sha256"],
                "Bundle checksum mismatch")
    vault = StandaloneGoldVault.load(args.vault)
    rows = list(iter_jsonl(args.eval_data))
    require(len(rows) == len({r["sample_id"] for r in rows}) == 9638
            and len({r["episode_group"] for r in rows}) == 129, "Invalid OOF population")
    for r in rows:
        sid = r["sample_id"]
        require(type(r["fold"]) is int and r["fold"] == vault.fold_of(sid)
                and r["gold_emotion"] == vault.get_gold(sid), f"Invalid OOF row: {sid}")
    folds = [0, 1, 2] if args.fold == "all" or args.merge_oof else [int(args.fold)]
    out = args.out_dir
    if args.limit is not None:
        require(args.limit > 0, "Limit must be positive")
        # Draw in round-robin fold order; keep the original 025 order for publication.
        by_fold = [[r for r in rows if r["fold"] == f] for f in folds]
        chosen = {r["sample_id"] for r in islice((r for group in zip_longest(*by_fold)
                                                  for r in group if r is not None), args.limit)}
        rows = [r for r in rows if r["sample_id"] in chosen]
        out = out / f"smoke_{args.limit}_{args.fold}"
    store = None if args.merge_oof else rec.load_composite_store_snapshot(args.memory_snapshot)
    predictions = []
    settings = dict(inputs=hashes, model=args.model_name_or_path, max_new_tokens=args.max_new_tokens,
                    max_seq_len=args.max_seq_len, batch_size=args.batch_size, retrieval=RETRIEVAL,
                    template=rec.RECOGNIZER_TEMPLATE_VERSION, inference_sha256=file_hash(Path(__file__)),
                    recognizer_sha256=file_hash(Path(rec.__file__)))
    fold_settings = {}
    for fold in folds:
        checkpoint = args.checkpoint_dir / f"checkpoint_fold{fold}"
        checkpoint_sha = check_checkpoint(checkpoint, fold, vault_sha)
        if args.merge_oof:
            records, fold_settings[fold] = read_completed_fold(out, fold, rows, hashes, checkpoint_sha)
            predictions.extend(records)
            continue
        fold_settings[fold] = {**settings, "checkpoint_meta_sha256": checkpoint_sha,
                               "tokenizer_sha256": read_json(checkpoint / "sft_meta.json").get("tokenizer_sha256")}
        # Exclude machine-local model path string from resume signature; model identity is pinned by tokenizer_sha256 + checkpoint_meta_sha256.
        sig_cfg = {k: v for k, v in fold_settings[fold].items() if k != "model"}
        signature = digest([sig_cfg, [r["sample_id"] for r in rows if r["fold"] == fold]])
        def factory():
            require(HAS_TORCH, "CUDA PyTorch required for generation")
            return make_generator(args.model_name_or_path, checkpoint, args.max_seq_len, args.max_new_tokens)
        predictions.extend(run_fold(rows, fold, out, store, factory, batch_size=args.batch_size,
                                   signature=signature, provenance=fold_settings[fold]))
        gc.collect()
        if HAS_TORCH:
            try:
                import torch
            except ImportError:
                torch = None
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
    if len(folds) == 3:
        common = {digest({k: v for k, v in cfg.items() if k not in ("checkpoint_meta_sha256", "batch_size", "model")})
                  for cfg in fold_settings.values()}
        require(len(common) == 1, "Different inference protocols across OOF folds")
        report = publish_oof(rows, predictions, out, provenance={"folds": fold_settings})
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
