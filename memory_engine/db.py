"""Read-only projections of the Friends scripts and MELD alignment database."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

from .schema import unique_strings

type PathLike = str | Path
type Numbers = int | Iterable[int] | None
type ContextMode = Literal["meld_dialog", "same_scene", "script_window"]


def _connect(db_path: PathLike) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@dataclass(frozen=True)
class ScriptUtterance:
    order: int
    speaker: str
    text: str


@dataclass
class SceneScript:
    file_id: int
    filename: str
    season: int
    episode: int
    scene_pk: int
    scene_id: int
    description: str | None
    utterances: list[ScriptUtterance]
    start_order: int | None
    end_order: int | None
    present_speakers: list[str]
    shared_episode: bool = False


@dataclass(frozen=True)
class MeldTarget:
    sample_id: str
    split: str
    dialogue_id: int
    utterance_id: int
    season: int
    episode: int
    speaker: str
    text: str
    file_id: int | None
    scene_pk: int | None
    target_order: int | None
    start_char: int | None
    end_char: int | None
    evaluation_only: dict[str, str] = field(repr=False)

    def actor_input(self) -> dict[str, str]:
        return {"speaker": self.speaker, "text": self.text}


@dataclass(frozen=True)
class ContextUtterance:
    order: int
    speaker: str
    text: str
    start_char: int
    end_char: int
    is_same_turn_prefix: bool = False


def _filter(column: str, values: int | str | Iterable[int | str] | None,
            where: list[str], params: list[int | str]) -> None:
    if values is None:
        return
    items = [values] if isinstance(values, (str, int)) else list(values)
    if not items:
        where.append("0")
        return
    where.append(f"{column} IN ({','.join('?' for _ in items)})")
    params.extend(items)


def load_scenes(db_path: PathLike, seasons: Numbers = None, episodes: Numbers = None,
                skip_empty: bool = False) -> list[SceneScript]:
    where = ["1"]
    params: list[str | int] = []
    _filter("f.season", seasons, where, params)
    if episodes is not None:
        episode_filter: list[str] = []
        _filter("ec.episode", episodes, episode_filter, params)
        where.append("EXISTS (SELECT 1 FROM episode_coverage ec WHERE ec.file_id = f.id AND "
                     + episode_filter[0] + ")")
    sql = f"""
        SELECT f.id AS file_id, f.filename, f.season, f.episode, s.id AS scene_pk,
               s.scene_id, s.description, u.id AS ord, u.speaker, u.text
        FROM script_files f JOIN scenes s ON s.file_id = f.id
        LEFT JOIN script_utterances u ON u.scene_pk = s.id
        WHERE {' AND '.join(where)}
        ORDER BY f.id, s.scene_id, u.id
    """
    scenes: list[SceneScript] = []
    with closing(_connect(db_path)) as conn:
        # Check the full file catalogue so the ID stays stable across episode filters.
        shared = {tuple(key) for key in conn.execute(
            "SELECT season, episode FROM script_files GROUP BY season, episode HAVING count(*) > 1")}
        for row in conn.execute(sql, params):
            if skip_empty and row["ord"] is None:
                continue
            if not scenes or scenes[-1].scene_pk != row["scene_pk"]:
                scenes.append(SceneScript(
                    row["file_id"], row["filename"], row["season"], row["episode"],
                    row["scene_pk"], row["scene_id"], row["description"], [], None, None, [],
                    shared_episode=(row["season"], row["episode"]) in shared,
                ))
            scene = scenes[-1]
            if row["ord"] is not None:
                scene.utterances.append(ScriptUtterance(row["ord"], row["speaker"], row["text"]))
                if scene.start_order is None:
                    scene.start_order = row["ord"]
                scene.end_order = row["ord"]
    for scene in scenes:
        scene.present_speakers = unique_strings(
            speaker for u in scene.utterances
            for speaker in re.split(r",\s*(?:and\s+)?|\s+(?:and|&)\s+", u.speaker,
                                    flags=re.IGNORECASE)
        )
    return scenes


def load_meld_targets(db_path: PathLike, splits: str | Iterable[str] | None = None,
                      seasons: Numbers = None, only_aligned: bool = True) -> list[MeldTarget]:
    where = ["script_utterance_id IS NOT NULL" if only_aligned else "1"]
    params: list[str | int] = []
    _filter("split", splits, where, params)
    _filter("season", seasons, where, params)
    sql = f"""
        SELECT sample_id, split, dialogue_id, utterance_id, season, episode,
               canonical_speaker AS speaker, text, file_id, scene_pk,
               script_utterance_id AS target_order, start_char, end_char, emotion
        FROM meld_with_script WHERE {' AND '.join(where)}
        ORDER BY script_utterance_id IS NULL, script_utterance_id, start_char,
                 split, dialogue_id, utterance_id
    """
    targets = []
    with closing(_connect(db_path)) as conn:
        for row in conn.execute(sql, params):
            values = dict(row)
            evaluation = {"gold_emotion": values.pop("emotion")}
            targets.append(MeldTarget(**values, evaluation_only=evaluation))
    return targets


def get_local_context(db_path: PathLike, target: MeldTarget, mode: ContextMode = "meld_dialog",
                      window: int | None = 12) -> list[ContextUtterance]:
    """Return source-backed spans in chronological order. A same-turn prefix uses one slot."""
    if mode not in {"meld_dialog", "same_scene", "script_window"}:
        raise ValueError(f"unknown context mode {mode!r}")
    if window is None and mode == "script_window":
        raise ValueError("script_window requires an explicit window")
    if window is not None and window < 0:
        raise ValueError("window must be nonnegative")
    if target.target_order is None or target.start_char is None or target.end_char is None:
        raise ValueError(f"{target.sample_id} has no accepted script alignment")
    if window == 0:
        return []
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT speaker, text FROM script_utterances WHERE id=?",
                           (target.target_order,)).fetchone()
        if row is None or not 0 <= target.start_char < target.end_char <= len(row["text"]):
            raise ValueError("invalid target span")
        prefix = row["text"][:target.start_char]
        tail = ([ContextUtterance(target.target_order, row["speaker"], prefix,
                                  0, target.start_char, True)] if target.start_char else [])
        limit = -1 if window is None else window - len(tail)
        if not limit:
            return tail
        if mode == "meld_dialog":
            # Require BOTH orders: MELD contains some locally reordered lines.
            # Earlier MELD spans from this same source turn are already in the prefix.
            sql = """
                SELECT u.id, m.canonical_speaker,
                       substr(u.text, a.start_char+1, a.end_char-a.start_char),
                       a.start_char, a.end_char
                FROM meld_utterances m JOIN alignments a USING(sample_id)
                JOIN script_utterances u ON u.id = a.script_utterance_id
                WHERE m.split=? AND m.dialogue_id=? AND m.utterance_id<?
                  AND u.id<? AND a.end_char>a.start_char
                ORDER BY u.id DESC, a.start_char DESC, m.utterance_id DESC LIMIT ?
            """
            params = (target.split, target.dialogue_id, target.utterance_id, target.target_order, limit)
        else:
            where = "id<? AND trim(text) <> ''"
            params = (target.target_order,)
            if mode == "same_scene":
                where += " AND scene_pk=? AND file_id=?"
                params += (target.scene_pk, target.file_id)
            sql = f"""SELECT id, speaker, text, 0, length(text) FROM script_utterances
                      WHERE {where} ORDER BY id DESC LIMIT ?"""
            params += (limit,)
        history = [ContextUtterance(*item) for item in conn.execute(sql, params)]
    return history[::-1] + tail


class Exp014Flag(TypedDict):
    needs_long_history: bool
    type: str | None
    reason: str


def load_exp014_flags(exp014_dir: PathLike) -> dict[str, Exp014Flag]:
    """Read the accepted per-utterance decisions, excluding annotation prompts and synopses."""
    root = Path(exp014_dir)
    if not root.is_dir():
        raise FileNotFoundError(root)
    flags: dict[str, Exp014Flag] = {}
    for path in sorted(root.glob("*/results/dia*.json")):
        case = f"MELD:{path.parents[1].name}:{path.stem}"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["source"]["id"] != case:
            raise ValueError(f"mismatched dialogue ID in {path}")
        for item in data["answer"]["utterance_reviews"]:
            key = f"{case}:utt{item['utterance_id']}"
            flag = Exp014Flag(needs_long_history=item["needs_long_history"],
                              type=item["type"], reason=item["reason"])
            if (key in flags or type(flag["needs_long_history"]) is not bool
                    or not isinstance(flag["reason"], str)
                    or not isinstance(flag["type"], (str, type(None)))):
                raise ValueError(f"invalid or duplicate 014 decision: {key}")
            flags[key] = flag
    return flags
