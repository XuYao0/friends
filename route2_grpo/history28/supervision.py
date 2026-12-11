"""Verify the frozen 016/059 demonstrations and expose only their final actions."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from .retrieval import parse_query, parse_summary


ROLES = ("writer", "retriever")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _rows(path, fields, manifest, *, optional=frozenset()):
    raw = path.read_bytes()
    hashes = json.loads(manifest.read_bytes(), object_pairs_hook=_unique)["output_sha256"]
    if sha256(raw).hexdigest() != hashes.get(path.name):
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    rows = {}
    for n, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line, object_pairs_hook=_unique)
        if not isinstance(row, dict) or not fields <= row.keys() <= (fields | optional):
            raise ValueError(f"{path.name}:{n} expected only {sorted(fields)} and optional {sorted(optional)}")
        uid = row["id"]
        if not _text(uid) or uid in rows:
            raise ValueError(f"{path.name}:{n} duplicate or invalid ID")
        rows[uid] = row
    return rows


def load_teachers(data: Path, role: str) -> dict[str, dict]:
    """Keep the source order. Archived explanations never enter the training rows."""
    if role not in ROLES:
        raise ValueError(f"Unknown role {role}")
    train = _rows(data / "train.jsonl", {"id", "episode", "order", "context", "target"},
                  data / "manifest.json")
    teachers = _rows(data / f"{role}_sft.jsonl", {"id", "final"}, data / "teachers.json",
                     optional={"reason"})
    if not teachers or any(uid.partition("_")[0] != r["episode"] for uid, r in train.items()):
        raise ValueError("Empty teachers or inconsistent training episode")
    if role == "writer":
        inputs = _rows(data / "scenes.jsonl", {"id", "episode", "order", "lines"},
                       data / "manifest.json")
        episodes = {r["episode"] for r in train.values()}
        if any(uid not in inputs or uid.partition("_")[0] != inputs[uid]["episode"]
               or inputs[uid]["episode"] not in episodes for uid in teachers):
            raise ValueError("Writer teacher outside training scenes")
        parse = parse_summary
    else:
        if teachers.keys() != train.keys():
            raise ValueError("Retriever teachers must cover exactly the training IDs")
        inputs = train
        parse = parse_query

    actions = {}
    for uid, row in teachers.items():
        visible = inputs[uid]
        lines = visible["lines" if role == "writer" else "context"]
        if (not isinstance(lines, list) or not all(map(_text, lines))
                or (role == "writer" and not lines)
                or (role == "retriever" and not _text(visible["target"]))):
            raise ValueError(f"{uid}: expected dialogue and stage directions as text")
        try:
            parse(row["final"])
        except ValueError as exc:
            raise ValueError(f"{uid}: invalid {role} teacher: {exc}") from exc
        actions[uid] = {"id": uid, "final": row["final"]}
    return actions
