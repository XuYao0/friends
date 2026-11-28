"""Memory units and their human-editable Markdown representations."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


def unique_strings(values: Iterable[str]) -> list[str]:
    """Trim, drop blanks, and keep the first spelling and order."""
    if isinstance(values, (str, bytes)):
        raise ValueError("expected a list of strings")
    seen: set[str] = set()
    result = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("expected a string")
        value = value.strip()
        if "\n" in value or "\r" in value:
            raise ValueError("list items must fit on one line")
        if value and value.casefold() not in seen:
            seen.add(value.casefold())
            result.append(value)
    return result


@dataclass
class FastMemoryRecord:
    record_id: str
    season: int
    episode: int
    file_id: int
    start_scene_pk: int
    end_scene_pk: int
    start_scene_id: int
    end_scene_id: int
    start_order: int
    end_order: int
    present: list[str]
    mentioned: list[str]
    keywords: list[str]
    status: str
    what_happened: str
    emotion_relation: list[str]
    skipped: bool = False

    max_keywords: int = field(default=8, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        if (self.end_order < self.start_order or self.end_scene_id < self.start_scene_id
                or self.end_scene_pk < self.start_scene_pk):
            raise ValueError("scene or utterance range is reversed")
        self.present = unique_strings(self.present)
        self.mentioned = unique_strings(self.mentioned)
        if self.max_keywords < 0:
            raise ValueError("max_keywords must be nonnegative")
        self.keywords = unique_strings(self.keywords)[:self.max_keywords]
        self.status = self.status.strip().casefold()
        if self.status not in {"ongoing", "unresolved", "resolved", "secret"}:
            raise ValueError(f"invalid status {self.status!r}")
        self.what_happened = self.what_happened.strip()
        self.emotion_relation = unique_strings(self.emotion_relation)
        if not self.skipped and (not self.what_happened or not 1 <= len(self.emotion_relation) <= 3):
            raise ValueError("a scene needs a summary and 1–3 emotion/relation bullets")


@dataclass(kw_only=True)
class CharacterCard:
    character: str
    aliases: list[str] = field(default_factory=list)
    season_end: int
    traits_habits: list[str]
    relationships: list[str]
    recent_arcs: list[str]
    card_id: str

    def __post_init__(self) -> None:
        self.character = self.character.strip()
        if not self.character or self.season_end < 1:
            raise ValueError("a card needs a character and a completed season")
        self.aliases = unique_strings(self.aliases)
        self.traits_habits = unique_strings(self.traits_habits)
        self.relationships = unique_strings(self.relationships)
        self.recent_arcs = unique_strings(self.recent_arcs)


def _inline(values: list[str]) -> str:
    # CSV quoting preserves a single anchor or name containing a comma.
    return ", ".join('"' + v.replace('"', '""') + '"' if ',' in v or '"' in v else v
                     for v in values)


def _split_inline(text: str) -> list[str]:
    return unique_strings(next(csv.reader([text], skipinitialspace=True)))


_MENTION_PLACEHOLDERS = {"none", "none by name", "n/a", "na", "nobody", "no one",
                         "nil", "null", "-", "—", "–"}


def _keywords(text: str) -> list[str]:
    # Match whole fields before stripping punctuation. Within an ASCII CSV
    # field two double quotes encode one literal quote.
    fields = re.finditer(
        r"""(?:^|,)\s*(?:(?:"((?:[^"]|"")*)"|“(.*?)”|‘(.*?)’|'(.*?)')\s*;*\s*(?=,|$)|([^,]*))""",
        text,
    )
    items = []
    for match in fields:
        value = next(group for group in match.groups() if group is not None)
        if match.group(1) is not None:
            value = value.replace('""', '"')
        value = value.strip().rstrip(" ,;\t")
        if len(value) >= 2 and (value[0], value[-1]) in {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")}:
            value = value[1:-1].strip().rstrip(" ,;\t")
        items.append(value)
    return unique_strings(items)


def _bullets(values: list[str]) -> str:
    return "\n".join(f"- {value}" for value in values)


def render_fast_markdown(record: FastMemoryRecord) -> str:
    if record.skipped:
        return "SKIP\n"
    return (f"# {record.record_id}\n"
            f"- Present: {_inline(record.present)}\n"
            f"- Mentioned: {_inline(record.mentioned)}\n"
            f"- Keywords: {_inline(record.keywords)}\n"
            f"- Status: {record.status}\n\n"
            f"## What Happened\n{record.what_happened}\n\n"
            f"## Emotion & Relation\n{_bullets(record.emotion_relation)}\n")


def render_card_markdown(card: CharacterCard) -> str:
    return (f"# {card.card_id}\n"
            f"- Character: {card.character}\n"
            f"- Aliases: {_inline(card.aliases)}\n"
            f"- Season End: {card.season_end}\n\n"
            f"## Traits & Habits\n{_bullets(card.traits_habits)}\n\n"
            f"## Relationships\n{_bullets(card.relationships)}\n\n"
            f"## Recent Arcs\n{_bullets(card.recent_arcs)}\n")


def _unfence(text: str) -> str:
    text = text.strip().lstrip("\ufeff").strip()
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def _parts(text: str) -> tuple[str, dict[str, str], dict[str, list[str]]]:
    title, section = "", ""
    headers: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    for raw in _unfence(text).splitlines():
        line = raw.strip()
        if line.startswith("# "):
            title = line[2:].strip()
        elif re.match(r"^#{2,6}\s", line):
            section = line.lstrip("# ").strip().rstrip(":").casefold()
            sections.setdefault(section, [])
        elif section:
            sections[section].append(raw.rstrip())
        elif ":" in line:
            key, value = line.lstrip("-* ").replace("**", "").split(":", 1)
            headers[key.strip().casefold()] = value.strip()
    return title, headers, sections


def _items(lines: list[str]) -> list[str]:
    items: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        bullet = re.match(r"^(?:[-*•]|\d+[.)])\s+(.*)", line)
        if bullet:
            items.append(bullet[1])
        elif items:
            items[-1] += " " + line
        else:
            items.append(line)
    return items


COORDINATES = ("record_id", "season", "episode", "file_id", "start_scene_pk",
               "end_scene_pk", "start_scene_id", "end_scene_id", "start_order", "end_order")


def parse_fast_markdown(text: str, metadata: Mapping[str, Any] | None = None,
                        **program_fields: Any) -> FastMemoryRecord:
    """Supply coordinates and optionally authoritative present speakers as mapping/kwargs."""
    meta = {**(metadata or {}), **program_fields}
    text = _unfence(text)
    title, headers, sections = _parts(text)
    coords = {key: meta[key] for key in COORDINATES if key in meta}
    if "max_keywords" in meta:
        coords["max_keywords"] = meta["max_keywords"]
    if "record_id" not in coords and title:
        coords["record_id"] = title
    missing = set(COORDINATES) - coords.keys()
    if missing:
        raise ValueError(f"missing program metadata: {', '.join(sorted(missing))}")
    present = meta["present"] if "present" in meta else _split_inline(headers.get("present", ""))
    if text.casefold() == "skip":
        return FastMemoryRecord(**coords, present=present, mentioned=[], keywords=[],
                                status="ongoing", what_happened="", emotion_relation=[], skipped=True)
    return FastMemoryRecord(
        **coords, present=present, mentioned=[name for name in _split_inline(headers.get("mentioned", ""))
                                             if name.casefold() not in _MENTION_PLACEHOLDERS],
        keywords=_keywords(headers.get("keywords", "")), status=headers.get("status", ""),
        what_happened="\n".join(sections.get("what happened", [])).strip(),
        emotion_relation=_items(sections.get("emotion & relation", [])),
    )


def parse_card_markdown(text: str) -> CharacterCard:
    title, headers, sections = _parts(text)
    if not title or "character" not in headers or "season end" not in headers:
        raise ValueError("card needs a title, Character and Season End")
    return CharacterCard(
        card_id=title, character=headers["character"], season_end=int(headers["season end"]),
        aliases=_split_inline(headers.get("aliases", "")),
        traits_habits=_items(sections.get("traits & habits", [])),
        relationships=_items(sections.get("relationships", [])),
        recent_arcs=_items(sections.get("recent arcs", [])),
    )
