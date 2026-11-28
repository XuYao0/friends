"""Markdown stores, causal manifests and isolated counterfactual snapshots."""

from __future__ import annotations

import fcntl
import json
import os
from collections import ChainMap
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .schema import (
    COORDINATES, CharacterCard, FastMemoryRecord, parse_card_markdown,
    parse_fast_markdown, render_card_markdown, render_fast_markdown,
)

type Index = dict[str, dict[str, Any]]


def _component(value: str) -> str:
    if not value.strip() or value in {".", ".."} or any(c in value for c in "/\\\x00\r\n"):
        raise ValueError(f"invalid filename component: {value!r}")
    return value


def _fast_path(entry: Mapping[str, Any]) -> Path:
    return Path("fast", f"S{entry['season']:02d}", _component(entry["record_id"]) + ".md")


def _card_path(entry: Mapping[str, Any]) -> Path:
    return Path("slow", f"S{entry['season_end']:02d}_end", _component(entry["character"]) + ".md")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(text)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


@contextmanager
def _directory_lock(root: Path, exclusive: bool) -> Iterator[None]:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def _read_index(path: Path) -> Index:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _persist(root: Path, layer: str, key: str, entry: dict[str, Any], body: str | None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / f"{layer}_index.json"
    get_path = _fast_path if layer == "fast" else _card_path
    path = root / get_path(entry)
    with _directory_lock(root, exclusive=True):
        index = _read_index(index_path)
        old = index.get(key)
        old_path = root / get_path(old) if old else None
        if layer == "slow" and any(
            other != key and row["season_end"] == entry["season_end"]
            and row["character"].casefold() == entry["character"].casefold()
            for other, row in index.items()
        ):
            raise ValueError("duplicate character snapshot for this season")
        previous = path.read_text(encoding="utf-8") if body is not None and path.exists() else None
        if body is not None:
            _atomic_write(path, body)
        index[key] = entry
        try:
            _atomic_write(index_path, json.dumps(index, sort_keys=True, indent=2,
                                                 ensure_ascii=False) + "\n")
        except OSError:
            if body is not None:
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic_write(path, previous)
            raise
        if old_path and (old_path != path or body is None):
            old_path.unlink(missing_ok=True)


class MemoryStore:
    """Open an existing store, or start an empty store (in memory if root is None)."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else None
        self._fast: Mapping[str, FastMemoryRecord] = {}
        self._cards: Mapping[str, CharacterCard] = {}
        if self.root is not None and self.root.exists():
            self._load(self.root)

    def _load(self, root: Path) -> None:
        fast: dict[str, FastMemoryRecord] = {}
        cards: dict[str, CharacterCard] = {}
        with _directory_lock(root, exclusive=False):
            for key, entry in _read_index(root / "fast_index.json").items():
                if entry["skipped"]:
                    record = FastMemoryRecord(**entry)
                else:
                    body = (root / _fast_path(entry)).read_text(encoding="utf-8")
                    record = parse_fast_markdown(body, entry)
                if record.record_id != key or record.skipped != entry["skipped"]:
                    raise ValueError(f"inconsistent fast index entry {key!r}")
                fast[key] = record
            for key, entry in _read_index(root / "slow_index.json").items():
                card = parse_card_markdown((root / _card_path(entry)).read_text(encoding="utf-8"))
                if (card.card_id, card.character, card.season_end) != (
                    key, entry["character"], entry["season_end"]
                ):
                    raise ValueError(f"inconsistent slow index entry {key!r}")
                cards[key] = card
        self._fast, self._cards = fast, cards

    @property
    def fast_records(self) -> list[FastMemoryRecord]:
        return deepcopy(list(self._fast.values()))

    @property
    def character_cards(self) -> list[CharacterCard]:
        return deepcopy(list(self._cards.values()))

    def save_fast_record(self, record: FastMemoryRecord) -> None:
        record = replace(record)  # Validate and detach caller-owned lists.
        if self.root is not None:
            entry = {key: getattr(record, key) for key in COORDINATES}
            if record.max_keywords != 8:
                entry["max_keywords"] = record.max_keywords
            entry.update(present=record.present, skipped=record.skipped)
            _persist(self.root, "fast", record.record_id, asdict(record) if record.skipped else entry,
                     None if record.skipped else render_fast_markdown(record))
        self._fast = {**self._fast, record.record_id: record}

    def save_character_card(self, card: CharacterCard) -> None:
        card = replace(card)
        if any(c.card_id != card.card_id and c.season_end == card.season_end
               and c.character.casefold() == card.character.casefold() for c in self._cards.values()):
            raise ValueError("duplicate character snapshot for this season")
        if self.root is not None:
            _persist(self.root, "slow", card.card_id,
                     {"character": card.character, "season_end": card.season_end},
                     render_card_markdown(card))
        self._cards = {**self._cards, card.card_id: card}

    def with_replaced_fast_record(self, record_id: str, new_record: FastMemoryRecord) -> MemoryStore:
        if record_id not in self._fast:
            raise KeyError(record_id)
        if record_id != new_record.record_id:
            raise ValueError("a replacement must retain the record_id")
        overlay = MemoryStore()
        overlay._fast = ChainMap({record_id: replace(new_record)}, self._fast)
        overlay._cards = self._cards
        return overlay

    def visible_fast_records(self, target_order: int, current_scene_pk: int | None = None
                             ) -> Iterator[FastMemoryRecord]:
        for record in self._fast.values():
            if (not record.skipped and record.end_order < target_order
                    and record.end_scene_pk != current_scene_pk):
                yield replace(record)

    def visible_cards(self, target_season: int) -> list[CharacterCard]:
        latest: dict[str, CharacterCard] = {}
        for card in self._cards.values():
            key = card.character.casefold()
            if card.season_end < target_season and (
                key not in latest or latest[key].season_end < card.season_end
            ):
                latest[key] = card
        return [replace(latest[key]) for key in sorted(latest)]
