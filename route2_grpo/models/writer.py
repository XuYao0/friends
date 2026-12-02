"""Portable source scenes and token-exact Writer generation."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from memory_engine.db import SceneScript, ScriptUtterance, load_scenes
from memory_engine.prompts import build_fast_writer_messages, scene_record_id
from memory_engine.schema import COORDINATES, FastMemoryRecord
from memory_engine.stage_a import scene_metadata
from route2_grpo.protocol.episode_manifest import (
    ANON_DB_PATH, WriterSourceGuard, file_hash, load_composite_store, require,
)
from route2_grpo.rewards.source_checks import SourceSceneSpec
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic

WRITER_SCENE_EXPORT_VERSION = "route2_writer_scenes_v1"
SPLITS = {"train", "dev", "test", "unmapped"}


def build_writer_generation_messages(source: SourceSceneSpec, *, max_keywords: int = 8) -> list[dict[str, str]]:
    turns = [ScriptUtterance(i, line["speaker"], line["text"]) for i, line in enumerate(source.script_lines)]
    scene = SceneScript(source.file_id, "", source.season, source.episode, source.start_scene_pk,
                        source.start_scene_id, None, turns, source.start_order, source.end_order,
                        list(source.present_speakers), shared_episode="_f" in source.record_id)
    return [dict(role=m.role, content=m.content) for m in build_fast_writer_messages(scene, max_keywords)]


def export_all_scenes_dataset(out_path, *, db_path=ANON_DB_PATH, store=None) -> dict[str, Any]:
    store = load_composite_store() if store is None else store
    sources = WriterSourceGuard(store).sources
    scenes = load_scenes(db_path, skip_empty=True)
    by_id = {scene_record_id(s): s for s in scenes}
    require(len(by_id) == len(scenes), "Duplicate script scene ID")
    counts = Counter(split for split, skipped in sources.values())
    eligible = sum(v == ("train", False) for v in sources.values())
    records = sorted(store.fast_records, key=lambda r: r.start_order)
    require(len(sources) == len(records) == 3552 and eligible == 1892, "Unexpected 016 source population")

    def rows():
        for record in records:
            scene = by_id[record.record_id]
            coords = {k: getattr(record, k) for k in COORDINATES}
            meta = scene_metadata(scene, record.max_keywords)
            require(all(meta[k] == v for k, v in coords.items()), f"Script alignment mismatch: {record.record_id}")
            split, skipped = sources[record.record_id]
            yield dict(**coords, split=split, skipped_in_016=skipped, present_speakers=scene.present_speakers,
                       script_lines=[dict(speaker=u.speaker, text=u.text) for u in scene.utterances],
                       messages=[dict(role=m.role, content=m.content) for m in build_fast_writer_messages(scene)],
                       reference_record=asdict(record))

    count = write_jsonl_atomic(out_path, rows())
    return dict(version=WRITER_SCENE_EXPORT_VERSION, total_scenes=count, train_non_skipped=eligible,
                counts_by_split=dict(counts), sha256=file_hash(Path(out_path)))


def load_scene_specs(scenes_jsonl_path, *, allowed_splits=None, allow_skipped=False,
                     assert_train_only=False) -> dict[str, SourceSceneSpec]:
    if isinstance(allowed_splits, str):
        allowed_splits = {allowed_splits}
    if allowed_splits is not None:
        allowed_splits = set(allowed_splits)
        require(allowed_splits <= SPLITS, "Invalid split filter")
    specs, seen = {}, set()
    for row in iter_jsonl(scenes_jsonl_path):
        rid, split, skipped = row["record_id"], row["split"], row["skipped_in_016"]
        require(rid not in seen and split in SPLITS and type(skipped) is bool, f"Invalid source: {rid}")
        seen.add(rid)
        if (allowed_splits is not None and split not in allowed_splits) or (skipped and not allow_skipped):
            continue
        if assert_train_only and split != "train":
            raise PermissionError(f"Non-training Writer source: {rid} ({split})")
        record = FastMemoryRecord(**row["reference_record"])
        coords = {k: row[k] for k in COORDINATES}
        require(record.skipped == skipped and all(getattr(record, k) == v for k, v in coords.items()),
                f"Reference mismatch: {rid}")
        spec = SourceSceneSpec(**coords, split=split, present_speakers=row["present_speakers"],
                               script_lines=row["script_lines"], reference_record=record)
        require(build_writer_generation_messages(spec) == row["messages"], f"Writer prompt mismatch: {rid}")
        specs[rid] = spec
    return specs


def make_writer_generator(model, tokenizer, *, temperature=1.0, top_p=1.0, max_new_tokens=512,
                          max_seq_len=6144, sample=True):
    """Return generate(batch_of_message_lists). sampled_ids include the first sampled EOS, never padding."""
    import torch
    from transformers import GenerationConfig

    require(0 < max_new_tokens < max_seq_len and temperature > 0 and 0 < top_p <= 1, "Invalid generation limits")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    require(eos is not None and tokenizer.pad_token_id is not None, "Writer requires EOS and padding tokens")
    stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
    config = GenerationConfig(do_sample=sample, num_beams=1, max_new_tokens=max_new_tokens,
                              eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True,
                              **(dict(temperature=temperature, top_p=top_p, top_k=0) if sample else {}))

    def generate(conversations):
        if not conversations:
            return []
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in conversations]
        batch = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        width = batch.input_ids.shape[1]
        require(width + max_new_tokens <= max_seq_len, f"Writer prompt exceeds token budget: {width}")
        model.eval()
        with torch.inference_mode():
            sequences = model.generate(**batch.to(model.device), generation_config=config)
        result = []
        for prompt, mask, tail in zip(batch.input_ids.tolist(), batch.attention_mask.tolist(),
                                      sequences[:, width:].tolist(), strict=True):
            end = next((i for i, token in enumerate(tail) if token in stops), len(tail))
            result.append(dict(text=tokenizer.decode(tail[:end], skip_special_tokens=False,
                                                     clean_up_tokenization_spaces=False),
                               prompt_ids=[v for v, keep in zip(prompt, mask, strict=True) if keep],
                               sampled_ids=tail[:end + 1]))
        return result
    return generate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-path", required=True, type=Path)
    print(json.dumps(export_all_scenes_dataset(parser.parse_args().out_path), indent=2))
