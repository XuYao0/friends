"""Export the frozen 024/025 training inputs and portable Step 4b-1 runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

FRIENDS = Path(__file__).resolve().parents[2]
if str(FRIENDS) not in sys.path:
    sys.path.insert(0, str(FRIENDS))

from memory_engine.store import _directory_lock
from route2_grpo.models.recognizer import (
    convert_024_row_to_recognizer_messages, convert_writer_row_to_messages,
    export_composite_store_snapshot,
)
from route2_grpo.protocol.episode_manifest import ROOT, file_hash, load_train_targets, require, write_json
from route2_grpo.training.export_dialog_scorer_data import (
    DEFAULT_PROTOCOL_DIR, _verify_protocol_and_vault, iter_jsonl, write_jsonl_atomic,
)

DEFAULT_OUT = ROOT / "026_route2_两步识别器_3fold_sft/bundle"
DIALOG_DIR = ROOT / "025_route2_无记忆分类头_3fold_dialog"
RECOGNIZER = "sft_recognizer_2876.jsonl"
WRITER = "sft_writer_train_1892.jsonl"
VAULT = "train_gold_vault.json"
PROTOCOL = "protocol_manifest.json"
DIALOG = "train_all_dialog_9638.jsonl"
EVAL = "train_all_eval_9638.jsonl"
SNAPSHOT = "composite_memory_016_023.json"
# Byte digests of the frozen inputs, independent of the export being verified.
FROZEN_SHA256 = {
    PROTOCOL: "9310cd3c89ef73bb14e563534a9ad7576a937180984d91219a45b127155711da",
    VAULT: "5151eb65b47ca6990863623725f99cd2fc0431b874724eeb10fae20d08f6ead7",
    RECOGNIZER: "e8f4fdc47f6eb0a166e063fd72b9c80193d4284484c65d60c92803642d8954ff",
    WRITER: "5c60ae3df6a5c82cf3b2e12e88de24c00c4256c077d0cbe446a6ff6f4a170715",
    DIALOG: "d7536e9ec806e8a7dcf1d20a6a4a9641b3f1ed4b00a6d7cd8d134e038297d388",
}


def verify_frozen(path, name):
    actual = file_hash(Path(path))
    require(actual == FROZEN_SHA256[name], f"Frozen {name} SHA-256 mismatch: {actual}")
    return actual


def export_bundle(out_dir=DEFAULT_OUT, *, copy_sft=True):
    out = Path(out_dir).resolve()
    sources = {name: DEFAULT_PROTOCOL_DIR / name for name in (PROTOCOL, VAULT, RECOGNIZER)}
    sources.update({WRITER: DEFAULT_PROTOCOL_DIR / "writer_sft" / WRITER, DIALOG: DIALOG_DIR / DIALOG})
    require(all(not out.is_relative_to(p) for p in (DEFAULT_PROTOCOL_DIR, DIALOG_DIR, FRIENDS)),
            "Choose a separate experiment output directory")
    for name, path in sources.items():
        verify_frozen(path, name)
    manifest, vault, protocol_hash, _ = _verify_protocol_and_vault(sources[PROTOCOL], sources[VAULT])
    targets = load_train_targets(with_gold=False)
    rows = []
    for row, target in zip(iter_jsonl(sources[DIALOG]), targets, strict=True):
        sid = row["sample_id"]
        require(sid == target.sample_id and row["target"] == target.actor_input()
                and (row["season"], row["episode"]) == (target.season, target.episode)
                and row["fold"] == manifest["fold_of_sample"][sid]
                and row["gold_emotion"] == vault.get_gold(sid)
                and row["protocol_sha256"] == protocol_hash, f"025 row mismatch: {sid}")
        require(type(target.target_order) is int and type(target.scene_pk) is int, f"Missing coordinates: {sid}")
        rows.append({**row, "scene_pk": target.scene_pk, "target_order": target.target_order})
    counts = {EVAL: len(rows), VAULT: len(targets), PROTOCOL: 1}
    for name in (RECOGNIZER, WRITER):
        ids = set()
        writer_ids = set(manifest["writer_train_ids"])
        for row in iter_jsonl(sources[name]):
            if name == WRITER:
                sid = row["record_id"]
                require(sid in writer_ids and row["split"] == "train", f"Unexpected writer scene: {sid}")
                convert_writer_row_to_messages(row)
            else:
                sid = row["sample_id"]
                require(manifest["fold_of_sample"][sid] == row["fold"]
                        and row["gold_emotion"] == vault.get_gold(sid), f"024 row mismatch: {sid}")
                convert_024_row_to_recognizer_messages(row)
            require(sid not in ids, f"Duplicate SFT example: {sid}")
            ids.add(sid)
        counts[name] = len(ids)
    require((counts[EVAL], counts[RECOGNIZER], counts[WRITER]) == (9638, 2876, 1892), "Population mismatch")

    out.mkdir(parents=True, exist_ok=True)
    with _directory_lock(out, exclusive=True), TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        write_jsonl_atomic(stage / EVAL, rows)
        snapshot = export_composite_store_snapshot(stage / SNAPSHOT)
        instructions = DEFAULT_OUT.parent / "README.md"
        if instructions.is_file():
            shutil.copyfile(instructions, stage / instructions.name)
        for name in (VAULT, PROTOCOL, *((RECOGNIZER, WRITER) if copy_sft else ())):
            shutil.copyfile(sources[name], stage / name)
            verify_frozen(stage / name, name)
        with ZipFile(stage / "runtime.zip", "w", compression=ZIP_DEFLATED) as archive:
            for pkg in ("memory_engine", "route2_grpo"):
                for path in sorted((FRIENDS / pkg).rglob("*.py")):
                    rel = path.relative_to(FRIENDS)
                    if "tests" not in rel.parts or pkg == "route2_grpo":
                        archive.write(path, rel)
        staged = list(stage.iterdir())
        files = {p.name: {"sha256": file_hash(p), "bytes": p.stat().st_size} for p in staged}
        if not copy_sft:
            for name in (RECOGNIZER, WRITER):
                path = out / name
                if path.exists():
                    files[name] = {"sha256": verify_frozen(path, name), "bytes": path.stat().st_size}
        for name, n in counts.items():
            if name in files:
                files[name]["rows"] = n
        files[SNAPSHOT].update(snapshot)
        report = dict(protocol_sha256=protocol_hash, source_sha256=FROZEN_SHA256, files=files,
                      source_rows=counts, copy_sft=copy_sft)
        write_json(stage / "bundle_manifest.json", report)
        for path in staged:
            path.chmod(0o644)
            path.replace(out / path.name)
        (stage / "bundle_manifest.json").chmod(0o644)
        (stage / "bundle_manifest.json").replace(out / "bundle_manifest.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--copy-sft", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    print(json.dumps(export_bundle(args.out_dir, copy_sft=args.copy_sft), indent=2))
