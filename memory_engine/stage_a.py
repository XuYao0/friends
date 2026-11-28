"""Stage A: independent scene writes, followed by season-ordered character updates."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._workflow import CallStats, JsonLines
from .db import SceneScript, load_scenes
from .llm import LLMClient, LLMMessage, capture_http_responses
from .prompts import build_fast_writer_messages, build_slow_card_messages, scene_record_id
from .schema import FastMemoryRecord, parse_card_markdown, parse_fast_markdown, unique_strings
from .store import MemoryStore


@dataclass
class StageAConfig:
    db_path: str | Path
    store_dir: str | Path
    seasons: list[int] | None = None
    episodes: list[int] | None = None
    max_workers: int = 4
    max_keywords: int = 8
    max_parse_retries: int = 2
    overwrite: bool = False
    characters: list[str] = field(default_factory=lambda: [
        "Ross", "Rachel", "Monica", "Chandler", "Joey", "Phoebe"])
    min_extra_character_scenes: int | None = None
    temperature: float | None = 0.0
    max_tokens: int = 800

    def __post_init__(self):
        if self.max_workers < 1 or self.max_keywords < 0 or self.max_parse_retries < 0:
            raise ValueError("invalid writer concurrency, keyword count or retry count")
        if self.min_extra_character_scenes is not None and self.min_extra_character_scenes < 1:
            raise ValueError("min_extra_character_scenes must be positive")


def _generate(client, config, trace, identity, messages, parse, save):
    stats = CallStats()
    status = "errors"
    for attempt in range(1 + config.max_parse_retries):
        started = time.monotonic()
        event = {**identity, "attempt": attempt + 1, "request_model": getattr(client, "model", None),
                 "response_model": None, "usage": {}, "raw": None, "skipped": False, "error": None}
        retry = False
        try:
            with capture_http_responses() as history:
                response = client.complete(messages, temperature=config.temperature,
                                           max_tokens=config.max_tokens)
            stats.add(response)
            event.update(response_model=response.model, usage=response.usage, raw=response.raw)
            try:
                record = parse(response.text)
            except ValueError as exc:
                if attempt < config.max_parse_retries:
                    retry = True
                    messages = [*messages, LLMMessage("assistant", response.text),
                                LLMMessage("user", f"Correct the Markdown and return it in full. {exc}")]
                raise
            save(record)
            event["skipped"] = isinstance(record, FastMemoryRecord) and record.skipped
            status = "skipped_by_model" if event["skipped"] else "written"
        except Exception as exc:
            event["error"] = f"{type(exc).__name__}: {exc}"
            if history and event["raw"] is None:
                event["raw"] = history[-1]["raw"]
        if len(history) > 1:
            event["prior_http_responses"] = history[:-1]
        event["latency_s"] = time.monotonic() - started
        trace.write(event)
        if not retry:
            break
    return status, stats


def _count(summary, totals, outcome):
    status, stats = outcome
    summary[status] += 1
    totals.usage.update(stats.usage)
    totals.response_models.update(stats.response_models)


def scene_metadata(scene: SceneScript, max_keywords: int) -> dict:
    return dict(record_id=scene_record_id(scene), season=scene.season, episode=scene.episode,
                file_id=scene.file_id, start_scene_pk=scene.scene_pk, end_scene_pk=scene.scene_pk,
                start_scene_id=scene.scene_id, end_scene_id=scene.scene_id,
                start_order=scene.start_order, end_order=scene.end_order,
                present=scene.present_speakers, max_keywords=max_keywords)


def build_fast_memory(client: LLMClient, config: StageAConfig) -> dict[str, Any]:
    scenes = load_scenes(config.db_path, seasons=config.seasons, episodes=config.episodes,
                         skip_empty=True)
    root = Path(config.store_dir)
    store = MemoryStore(root)
    existing = {r.record_id for r in store.fast_records}
    pending = [s for s in scenes if config.overwrite or scene_record_id(s) not in existing]
    summary = dict(total_scenes=len(scenes), written=0, skipped_by_model=0,
                   resumed_existing=len(scenes) - len(pending), errors=0)
    trace = JsonLines(root / "stage_a_fast_trace.jsonl")

    def write(scene: SceneScript):
        coords = scene_metadata(scene, config.max_keywords)
        return _generate(client, config, trace, {"record_id": coords["record_id"]},
                         build_fast_writer_messages(scene, config.max_keywords),
                         lambda text: parse_fast_markdown(text, coords), store.save_fast_record)

    totals = CallStats()
    with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
        for outcome in pool.map(write, pending):
            _count(summary, totals, outcome)
    return summary | totals.fields()


_GENERIC_STAGE_LABELS = frozenset({
    "all", "both", "everyone", "everybody", "the guys", "guys", "girls",
    "woman", "man", "guy", "girl", "nurse", "teacher", "waiter", "waitress",
    "doctor", "director", "the director", "interviewer", "the interviewer",
    "mom", "dad", "crowd", "voices", "voice",
})


def season_card_inputs(store, rows, season, config):
    snapshots = {c.character.casefold(): c for c in store.character_cards if c.season_end == season}
    previous_cards = {c.character.casefold(): c for c in store.visible_cards(season)}
    by_person = defaultdict(list)
    names = {}
    for r in sorted(rows, key=lambda r: (r.start_order, r.record_id)):
        if not r.skipped:
            for name in unique_strings([*r.present, *r.mentioned]):
                key = name.casefold()
                if key in previous_cards:
                    names[key] = previous_cards[key].character
                else:
                    names.setdefault(key, name)
                by_person[key].append(r)
    characters = list(config.characters)
    if config.min_extra_character_scenes is not None:
        characters.extend(names[k] for k in sorted(names)
                          if k not in _GENERIC_STAGE_LABELS
                          and len(by_person[k]) >= config.min_extra_character_scenes)
    for character in unique_strings(characters):
        key = character.casefold()
        existing = snapshots.get(key)
        card_id = existing.card_id if existing else f"S{season:02d}_end:{character}"
        messages = None
        if config.overwrite or existing is None:
            messages = build_slow_card_messages(character, season, previous_cards.get(key), by_person[key])
        yield dict(character=character, season=season, card_id=card_id), messages


def parse_season_card(text, *, character, season, card_id):
    card = parse_card_markdown(text)
    returned = card.character.casefold()
    requested = character.casefold()
    matches_name = returned == requested or returned.startswith(requested + " ")
    if not matches_name or card.season_end != season:
        raise ValueError("card character or season does not match the requested snapshot")
    for section in ("Traits & Habits", "Relationships", "Recent Arcs"):
        if not re.search(r"^##\s+" + re.escape(section) + r"\s*$", text, re.I | re.M):
            raise ValueError(f"missing card section {section}")
    if returned != requested:
        card.aliases = unique_strings([*card.aliases, card.character])
    card.character = character
    card.card_id = card_id
    return card


def build_slow_cards(client: LLMClient, config: StageAConfig) -> dict[str, Any]:
    root = Path(config.store_dir)
    store = MemoryStore(root)
    trace = JsonLines(root / "stage_a_slow_trace.jsonl")
    # Count SKIP as processed; an absent scene indicates an unfinished fast build.
    expected = defaultdict(set)
    for scene in load_scenes(config.db_path, seasons=config.seasons, episodes=config.episodes,
                             skip_empty=True):
        expected[scene.season].add(scene.scene_pk)
    by_season = defaultdict(list)
    for record in store.fast_records:
        if record.start_scene_pk in expected.get(record.season, ()):
            by_season[record.season].append(record)
    totals = CallStats()
    summary = dict(written=0, resumed_existing=0, errors=0, incomplete_seasons=[])
    for season in sorted(expected):
        rows = by_season[season]
        if expected[season] - {r.start_scene_pk for r in rows if r.start_scene_pk == r.end_scene_pk}:
            summary["incomplete_seasons"].append(season)
            continue
        for meta, messages in season_card_inputs(store, rows, season, config):
            if messages is None:
                summary["resumed_existing"] += 1
                continue
            outcome = _generate(client, config, trace, meta, messages,
                                lambda text: parse_season_card(text, **meta), store.save_character_card)
            _count(summary, totals, outcome)
    return summary | totals.fields()
