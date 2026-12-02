"""Greedily rewrite a selected Writer population and publish a checksummed memory snapshot."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

from memory_engine.schema import COORDINATES, parse_fast_markdown
from memory_engine.store import MemoryStore, _atomic_write, _directory_lock
from route2_grpo.models.recognizer import load_composite_store_snapshot
from route2_grpo.models.writer import build_writer_generation_messages, load_scene_specs, make_writer_generator
from route2_grpo.protocol.episode_manifest import digest, file_hash, read_json, require, write_json
from route2_grpo.rewards.source_checks import check_writer_candidate

SCOPES = {"full": None, "unseen_test": "test", "train_only": "train"}


def target_sources(specs, scope, freeze_skip):
    require(scope in SCOPES, f"Unknown rewrite scope: {scope}")
    split = SCOPES[scope]
    return [spec for spec in specs.values() if (split is None or spec.split == split)
            and (not freeze_skip or not spec.reference_record.skipped)]


def checked_rewrite(raw, spec, *, freeze_skip, freeze_keywords):
    check = check_writer_candidate(raw, spec, freeze_skip=freeze_skip, freeze_keywords=freeze_keywords)
    # The parser takes its SKIP fast path before applying keyword freezing.
    if freeze_keywords and check.record is not None and check.record.skipped:
        check = replace(check, record=replace(check.record, keywords=spec.reference_record.keywords,
                                              max_keywords=spec.reference_record.max_keywords))
    return check


def apply_rewrites_to_store(base_store, specs, generated_markdowns, *, scope, freeze_skip=True,
                            freeze_keywords=False) -> tuple[MemoryStore, dict[str, Any]]:
    """Missing target outputs are failed attempts. Omitted specs (e.g. --limit) are never rewritten."""
    targets = target_sources(specs, scope, freeze_skip)
    original = {r.record_id: r for r in base_store.fast_records}
    updated = original.copy()
    reasons = Counter()
    failures = {}
    changes = skip_changes = keyword_changes = parsed = 0
    for rid, spec in specs.items():
        ref = spec.reference_record
        require(ref is not None and rid == spec.record_id and rid in original and
                all(getattr(spec, k) == getattr(original[rid], k) == getattr(ref, k) for k in COORDINATES),
                f"Source identity mismatch: {rid}")
        if scope == "unseen_test" and spec.split != "test":
            require(original[rid] == ref, f"Non-test source already differs from 016: {rid}")
    for spec in targets:
        rid = spec.record_id
        raw = generated_markdowns.get(rid)
        if raw is None:
            failed = ["missing_generation"]
        else:
            check = checked_rewrite(raw, spec, freeze_skip=freeze_skip, freeze_keywords=freeze_keywords)
            failed = check.hard_fail_reasons
            # A policy failure (including a forbidden but syntactically valid SKIP)
            # need not be a Markdown parse failure. Check the actual parser for rejections.
            if failed:
                try:
                    parse_fast_markdown(raw, metadata={k: getattr(spec, k) for k in COORDINATES},
                                        present=list(spec.present_speakers))
                except (TypeError, ValueError):
                    pass
                else:
                    parsed += 1
            else:
                parsed += 1
            if not check.hard_failed:
                updated[rid] = check.record
                keyword_changes += check.record.keywords != original[rid].keywords
                skip_changes += check.record.skipped != original[rid].skipped
                changes += check.record != original[rid]
        if failed:
            reasons.update(failed)
            failures[rid] = failed

    if scope == "unseen_test":
        test_ids = {s.record_id for s in targets}
        require(all(updated[rid] == r for rid, r in original.items() if rid not in test_ids),
                "Non-target record changed in unseen_test")
    bank = MemoryStore()
    bank._fast = updated
    bank._cards = {c.card_id: c for c in base_store.character_cards}
    n = len(targets)
    passed = n - len(failures)
    return bank, dict(scope=scope, freeze_skip=freeze_skip, freeze_keywords=freeze_keywords,
                      total_scenes=len(original), target_count=n, passed=passed,
                      parse_pass_rate=parsed / n if n else 1., fact_pass_rate=passed / n if n else 1.,
                      hard_failed=len(failures), hard_fail_reasons=dict(reasons), failures=failures,
                      changed_count=changes, keywords_changed=keyword_changes,
                      keyword_change_rate=keyword_changes / n if n else 0., skip_changes=skip_changes)


def generate_bank_rewrites(base, specs, writer_gen_fn, *, scope, freeze_skip=True, freeze_keywords=False,
                           batch_size=16, limit=None):
    require(batch_size > 0 and (limit is None or limit >= 0), "Invalid rewrite limits")
    sources = target_sources(specs, scope, freeze_skip)[:limit]
    generated = {}
    for start in range(0, len(sources), batch_size):
        chunk = sources[start:start + batch_size]
        outputs = writer_gen_fn([build_writer_generation_messages(s) for s in chunk])
        for spec, output in zip(chunk, outputs, strict=True):
            generated[spec.record_id] = output["text"]
    selected = specs
    if limit is not None:
        # Retain all non-test references for the unseen population invariant.
        selected = {rid: spec for rid, spec in specs.items()
                    if rid in generated or (scope == "unseen_test" and spec.split != "test")}
    return apply_rewrites_to_store(base, selected, generated, scope=scope, freeze_skip=freeze_skip,
                                   freeze_keywords=freeze_keywords)


def write_bank_snapshot(path, store):
    payload = dict(fast=[asdict(r) for r in store.fast_records], cards=[asdict(c) for c in store.character_cards])
    checksum = digest(payload)
    _atomic_write(Path(path), json.dumps(dict(**payload, payload_sha256=checksum), ensure_ascii=False,
                                         separators=(",", ":")))
    return dict(payload_sha256=checksum, sha256=file_hash(Path(path)))


def rewrite_bank(base_store, specs, writer_gen_fn, *, out_snapshot, out_report, min_pass_rate=.95,
                 provenance=None, **options):
    require(0 <= min_pass_rate <= 1 and Path(out_snapshot).resolve() != Path(out_report).resolve(),
            "Invalid publication options")
    bank, report = generate_bank_rewrites(base_store, specs, writer_gen_fn, **options)
    report.update(min_pass_rate=min_pass_rate, provenance=provenance or {},
                  published=report["fact_pass_rate"] >= min_pass_rate)
    parent = Path(out_snapshot).parent
    parent.mkdir(parents=True, exist_ok=True)
    with _directory_lock(parent, exclusive=True):
        if report["published"]:
            report.update(write_bank_snapshot(out_snapshot, bank))
        write_json(out_report, report)
    require(report["published"], f"Rewrite pass rate {report['fact_pass_rate']:.3f} below {min_pass_rate}")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scenes", "base-snapshot", "writer-checkpoint", "out-snapshot", "out-report"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--scope", choices=SCOPES, required=True)
    p.add_argument("--freeze-keywords", action="store_true")
    p.add_argument("--allow-skip", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-seq-len", type=int, default=6144)
    p.add_argument("--min-pass-rate", type=float, default=.95)
    p.add_argument("--limit", type=int)
    args = p.parse_args(argv)
    from peft import PeftModel
    from transformers import AutoTokenizer
    from route2_grpo.training.train_recognizer_sft import load_backbone

    base = load_composite_store_snapshot(args.base_snapshot)
    specs = load_scene_specs(args.scenes, allow_skipped=True)
    require(len(specs) == 3552 and all(specs[r.record_id].reference_record == r for r in base.fast_records),
            "Expected complete source export and original 016 snapshot")
    checkpoint = args.writer_checkpoint
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    meta = read_json(checkpoint / "sft_meta.json")
    require(meta["task"] == "writer" and meta["tokenizer_sha256"] == digest([tokenizer.chat_template,
            tokenizer.get_vocab()]) and meta["adapter_sha256"] == file_hash(checkpoint / "adapter_model.safetensors")
            and meta["adapter_config_sha256"] == file_hash(checkpoint / "adapter_config.json"),
            "Writer checkpoint or tokenizer mismatch")
    model = PeftModel.from_pretrained(load_backbone(args.model_name_or_path), checkpoint, is_trainable=False)
    generate = make_writer_generator(model, tokenizer, sample=False, max_new_tokens=args.max_new_tokens,
                                     max_seq_len=args.max_seq_len)
    provenance = dict(base_sha256=file_hash(args.base_snapshot), scenes_sha256=file_hash(args.scenes),
                      writer_adapter_sha256=meta["adapter_sha256"], model_name_or_path=args.model_name_or_path)
    return rewrite_bank(base, specs, generate, out_snapshot=args.out_snapshot, out_report=args.out_report,
                        provenance=provenance,
                        scope=args.scope, freeze_skip=not args.allow_skip, freeze_keywords=args.freeze_keywords,
                        batch_size=args.batch_size, limit=args.limit, min_pass_rate=args.min_pass_rate)


if __name__ == "__main__":
    main()
