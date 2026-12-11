"""Rebuild 058 from the screenplay and paired local/history votes."""

from __future__ import annotations

import argparse
import json
import re
import runpy
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory



INVENTORY = Path("Friends_history_051_057")
MATERIALS = Path("052_Friends长历史情绪配对标注/materials.py")
READER = Path("051_Friends长历史情绪筛选/screening_full/v6/codex/snapshot/scripts/read_script.py")
SCREENPLAY = Path("Friends_MELD/friends_episodes.json")
NAME_MAP = Path("MELD_Friends_DB_anon/name_map_main6_v1.json")
SPLITS = {"train": (1353, 181), "test": (339, 45)}

# Whole-word variants left in the English script after main6_v1. Apply the
# same substitutions to every scene, including those without any targets.
ALIASES = {
    "MNCA": "CLARA", "PHOE": "TESS", "Phoe": "Tess", "Joeys": "Lucas's",
    "Chander": "Nolan", "Chanlder": "Nolan", "Racel": "Nadia", "Phoene": "Tessa",
    "Phebes": "Tess", "Pheebes": "Tess", "Phoebes": "Tess",
    "Chan": "Nol", "Chann": "Nol", "Channie": "Noly",
    "Tribbiana": "Marino", "Tribbianni": "Marino", "Gellerrr": "Mercerrr",
    "Rosss": "Caleeb", "Rossss": "Caleeeb", "Rosssss": "Caleeeeb",
    "Monicas": "Claras", "Chandlers": "Nolan's",
}
ALIAS_PATTERN = re.compile(r"\b(?:" + "|".join(ALIASES) + r")\b")


def normalize_names(text: str) -> str:
    # A typo in the subject or speaker position, a missing apostrophe elsewhere.
    text = re.sub(r"\bChandlers(?=:| opens\b| stands\b)", "Nolan", text)
    return ALIAS_PATTERN.sub(lambda match: ALIASES[match[0]], text)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def local_primary(row, labels):
    """Sol's local competitor is optional. Never substitute a Gemini vote."""
    local = row.get("local") or {}
    vote = (local.get("sol") or {}).get("primary")
    if vote in (None, "abstain"):
        return None
    if vote not in labels:
        raise ValueError(f"Invalid Sol local primary for {row['id']}: {vote!r}")
    return vote


def read_votes(path: Path, labels: list[str]) -> dict[str, dict]:
    votes = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            uid, history = row["id"], row["history"]
            sol, gemini = history["sol"]["primary"], history["gemini"]["primary"]
            if uid in votes or sol not in labels or gemini not in [*labels, "abstain"]:
                raise ValueError(f"Duplicate ID or invalid primary vote in {path}: {uid}")
            votes[uid] = {"id": uid, "sol": sol, "gemini": None if gemini == "abstain" else gemini,
                          "sol_local": local_primary(row, labels)}
    return votes


def reconstruct(script: dict, target_ids: set[str], *, residual=None) -> tuple[list[dict], dict, Counter]:
    """Read events forward. At each target, copy the prefix before adding the target."""
    scenes, targets, counts = [], {}, Counter()
    last_line = {}
    last_utterance = {}
    for key, events in script.items():
        if not re.fullmatch(r"S\d{2}E\d{2}_sc\d{2}", key) or (scenes and key <= scenes[-1]["id"]):
            raise ValueError(f"Invalid or out-of-order scene: {key}")
        episode = key[:6]
        order = len(scenes)
        lines, dialogue_positions = [], []
        for event, raw in events:
            kind = event["type"]
            if kind not in {"action", "dialogue"}:
                continue
            text = normalize_names(raw)
            if not text.strip() or (residual is not None and residual.search(text)):
                raise ValueError(f"Empty line or residual main character name in {key}")
            if event["line_no"] <= last_line.get(episode, -1):
                raise ValueError(f"Source line out of order in {key}")
            last_line[episode] = event["line_no"]
            if kind == "dialogue":
                number = event["utterance_id"]
                uid = f"{key}_U{number}"
                if number <= last_utterance.get(episode, -1):
                    raise ValueError(f"Duplicate or out-of-order utterance: {uid}")
                last_utterance[episode] = number
                if uid in target_ids:
                    # Include actions after the 13th preceding utterance, as in 052.
                    start = dialogue_positions[-13] + 1 if len(dialogue_positions) >= 13 else 0
                    targets[uid] = {
                        "id": uid, "episode": episode, "order": order,
                        "target": text, "context": lines[start:],
                    }
                dialogue_positions.append(len(lines))
            lines.append(text)
            counts[kind] += 1
            counts["lines_with_additional_name_substitutions"] += text != raw
        if lines:
            scenes.append({"id": key, "episode": episode, "order": order, "lines": lines})
            counts["action_only_scenes"] += not dialogue_positions
        else:
            counts["skipped_empty_scenes"] += 1
    if targets.keys() != target_ids:
        raise ValueError(f"Unmatched screenplay targets: {sorted(target_ids - targets.keys())[:5]}")
    return scenes, targets, counts


def check_inputs(path: Path, rows: list[dict]) -> dict:
    """QA only. Compare the rebuilt target and context to the archived questions."""
    changes = []
    with path.open(encoding="utf-8") as source:
        for line, new in zip(source, rows, strict=True):
            old = json.loads(line)
            if old["id"] != new["id"]:
                raise ValueError(f"ID mismatch in {path}: {new['id']}")
            original = [old["input"]["target"], *old["input"]["preceding_lines"]]
            rebuilt = [new["target"], *new["context"]]
            if original != rebuilt:
                if [normalize_names(text) for text in original] != rebuilt:
                    raise ValueError(f"Unexpected target or context difference: {new['id']}")
                changes.append(new["id"])
    return {"exact": len(rows) - len(changes), "names_only": len(changes), "names_only_ids": changes}


def export(experiment: Path) -> dict:
    # The legacy full-script generator lives on the source workstation (Python 3.12).
    from memory_engine import anonymize
    base = experiment.resolve().parent
    inventory = base / INVENTORY
    summary = json.loads((inventory / "summary.json").read_bytes())
    materials = runpy.run_path(str(base / MATERIALS))
    labels = materials["LABELS"]
    if len(set(labels)) != 28 or labels != summary["labels"]:
        raise ValueError("Expected the frozen 052 label order")
    if json.loads((base / NAME_MAP).read_bytes())["replacements"] != anonymize.NAME_MAP:
        raise ValueError("main6_v1 pseudonym mapping changed")

    sources = [MATERIALS, READER, SCREENPLAY, NAME_MAP, INVENTORY / "summary.json"]
    qa_paths = {"train": "train/sft.jsonl", "test": "test/inputs.jsonl"}
    for relative in ["train/votes.jsonl", "test/votes.jsonl", *qa_paths.values()]:
        if digest(inventory / relative) != summary["output_sha256"][relative]:
            raise ValueError(f"Inventory checksum failed: {relative}")
        sources.append(INVENTORY / relative)
    votes = {s: read_votes(inventory / s / "votes.jsonl", labels) for s in SPLITS}
    episodes = {s: {uid[:6] for uid in votes[s]} for s in SPLITS}
    for split, expected in SPLITS.items():
        if (len(votes[split]), len(episodes[split])) != expected:
            raise ValueError(f"Unexpected size or episode count for {split}")
    if episodes["train"] & episodes["test"]:
        raise ValueError("Train and test must be episode-disjoint")

    # Use only the frozen English renderer and name replacement from 052.
    script = materials["scripts"](anonymize._text)
    scenes, targets, counts = reconstruct(script, votes["train"].keys() | votes["test"].keys(), residual=anonymize.RESIDUAL)
    manifest = {
        "scene_count": len(scenes),
        "script_episodes": len({row["episode"] for row in scenes}),
        "script_counts": counts,
        "order": "Zero-based across nonempty scenes. Only scene.order < target.order is eligible.",
        "context": "Up to 12 earlier same-scene utterances and intervening actions. No headings.",
        "annotations": "Sol history is the target. Sol local is for training rewards and test grouping only. Abstentions are null.",
        "test_reference_changes": sum(r["sol_local"] is not None and r["sol"] != r["sol_local"]
                                      for r in votes["test"].values()),
        "qa": "Archived inputs are read for parity checks only. Global alias rules follow main6_v1.",
        "splits": {},
        "source_sha256": {str(path): digest(base / path) for path in sources},
        "code_sha256": {
            "memory_engine/anonymize.py": digest(Path(anonymize.__file__)),
            "route2_grpo/history28/data.py": digest(Path(__file__)),
        },
    }
    outputs = {"scenes.jsonl": scenes}
    for split, ballot in votes.items():
        rows = [targets[uid] for uid in ballot]
        outputs[f"{split}.jsonl"] = rows
        outputs[f"{split}_labels.jsonl"] = list(ballot.values())
        manifest["splits"][split] = {
            "rows": len(rows),
            "episodes": len(episodes[split]),
            "gemini_abstentions": sum(row["gemini"] is None for row in ballot.values()),
            "sol_counts": Counter(row["sol"] for row in ballot.values()),
            "parity": check_inputs(inventory / qa_paths[split], rows),
        }

    # Finish every check and stage all files before replacing a previous export.
    destination = experiment / "data"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as work:
        staging = Path(work)
        materials["dump"](staging / "labels.json", labels)
        for name, rows in outputs.items():
            materials["jsonl"](staging / name, rows)
        manifest["output_sha256"] = {p.name: digest(p) for p in sorted(staging.iterdir())}
        materials["dump"](staging / "manifest.json", manifest)
        for name in [*manifest["output_sha256"], "manifest.json"]:
            (staging / name).replace(destination / name)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True, help="Path to the 058 experiment")
    manifest = export(parser.parse_args().experiment)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
