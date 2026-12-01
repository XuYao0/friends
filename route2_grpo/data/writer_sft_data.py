"""Build Step 3 writer supervision from Scheme A train scenes and frozen 016 records."""

import argparse
from collections import Counter
from pathlib import Path

from memory_engine.db import load_scenes
from memory_engine.prompts import build_fast_writer_messages, scene_record_id
from memory_engine.schema import parse_fast_markdown, render_fast_markdown
from memory_engine.stage_a import scene_metadata
from memory_engine.store import _directory_lock
from route2_grpo.data.sft_output import encode, length_stats, publish
from route2_grpo.protocol.episode_manifest import (
    ANON_DB_PATH, WriterSourceGuard, load_composite_store, require,
)


def writer_example(scene, record, guard):
    guard.assert_train_writer_source(record.record_id, allow_skipped=False)
    require(not record.skipped and scene_record_id(scene) == record.record_id,
            f"source scene mismatch: {record.record_id}")
    target = render_fast_markdown(record)
    recovered = parse_fast_markdown(target, scene_metadata(scene, record.max_keywords))
    require(recovered == record, f"writer round trip failed: {record.record_id}")
    messages = [{"role": m.role, "content": m.content} for m in build_fast_writer_messages(scene)]
    messages.append({"role": "assistant", "content": target})
    return dict(record_id=record.record_id, split="train", season=scene.season, episode=scene.episode,
                scene_pk=scene.scene_pk, est_total_chars=len(encode(messages)), messages=messages)


def build_writer_sft(out_dir):
    store = load_composite_store()
    guard = WriterSourceGuard(store)
    scenes = {scene_record_id(s): s for s in load_scenes(ANON_DB_PATH, skip_empty=True)}
    selected = [r for r in store.fast_records if guard.sources[r.record_id] == ("train", False)]
    require(len(selected) == 1892, f"expected 1892 train sources, got {len(selected)}")
    rows = [writer_example(scenes[r.record_id], r, guard) for r in sorted(selected, key=lambda r: r.start_order)]
    summary = dict(by_season=Counter(r["season"] for r in rows),
                   est_total_chars=length_stats(r["est_total_chars"] for r in rows))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with _directory_lock(out_dir, exclusive=True):
        return publish(out_dir, "sft_writer_train_1892", rows, "sft_writer_summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    print(encode(build_writer_sft(parser.parse_args().out_dir)))
