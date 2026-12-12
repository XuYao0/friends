"""The earlier-scene accounts supplied to the 052/055 emotion annotators."""
from __future__ import annotations

from bisect import bisect_left
from pathlib import Path
import re

from .data import INVENTORY
from .preflight import load, rows, sha


def load_references(data: Path, scenes: list[dict], train: list[dict], aux: list[dict]):
    """Return ordered reference cards for every question, and the source file hashes."""
    source_root = data.parent.parent
    pinned = load(data / "manifest.json")["source_sha256"]
    scene_ids = [r["id"] for r in scenes]
    if scene_ids != sorted(set(scene_ids)) or any(r["order"] != i for i, r in enumerate(scenes)):
        raise ValueError("Expected the original chronological 058 scene index")

    sources, cards_by_question = {}, {}

    def read(split, filename):
        relative = str(INVENTORY / split / filename)
        path = source_root / relative
        digest = sha(path)
        if digest != pinned[relative]:
            raise ValueError(f"Changed 051–057 source: {path}")
        sources[relative] = digest
        return rows(path)

    for split, filename, questions in (("train", "sft.jsonl", train), ("test", "inputs.jsonl", aux)):
        nominated = {r["id"]: r["sources"] for r in read(split, "votes.jsonl")}
        targets = {r["id"]: r for r in questions}
        if nominated.keys() != targets.keys():
            raise ValueError(f"Reference IDs do not match the 058 {split} questions")
        for record in read(split, filename):
            uid = record["id"]
            accounts = record["input"]["earlier_scenes"]
            ids = [a["scene"] for a in accounts]
            if (uid in cards_by_question or not ids or ids != nominated[uid]
                    or len(set(ids)) != len(ids)):
                raise ValueError(f"Invalid or misaligned reference scenes for {uid}")
            target_scene = uid.rsplit("_U", 1)[0]
            if scene_ids[targets[uid]["order"]] != target_scene:
                raise ValueError(f"Unknown target scene for {uid}")
            cards = []
            for account in accounts:
                sid, text = account["scene"], account["account"]
                if (not re.fullmatch(r"S\d{2}E\d{2}_sc\d{2}", sid) or sid >= target_scene
                        or not isinstance(text, str) or not text.strip()):
                    raise ValueError(f"Invalid earlier-scene account for {uid}: {sid}")
                # 058 omitted scenes without usable lines from its searchable bank.
                # A published account of such a scene still lies before the next
                # indexed scene; keep its original text and ID for Reader SFT.
                pos = bisect_left(scene_ids, sid)
                order = pos if scene_ids[pos] == sid else pos - 0.5
                cards.append(dict(id=sid, order=order, text=text))
            cards_by_question[uid] = cards
        if not targets.keys() <= cards_by_question.keys():
            raise ValueError(f"Missing reference account for a {split} question")
    return cards_by_question, sources
