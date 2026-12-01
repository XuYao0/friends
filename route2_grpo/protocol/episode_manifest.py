"""Frozen Scheme A training population, out-of-fold labels and writer boundaries."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from types import MappingProxyType
from typing import Any

from memory_engine.db import MeldTarget, _connect, load_exp014_flags
from memory_engine.prompts import EMOTIONS
from memory_engine.retriever import parse_search_query
from memory_engine.schema import FastMemoryRecord, parse_fast_markdown, render_card_markdown
from memory_engine.store import MemoryStore, _atomic_write, _directory_lock, _fast_path

ROOT = Path("/home/xuyao/gp/experiment")
ANON_DB_PATH = ROOT / "MELD_Friends_DB_anon/meld_friends_anon.sqlite3"
SCHEME_A_PATH = ROOT / "MELD_Friends_splits/scheme_a_v1_anon.json"
FAST_016_DIR = ROOT / "016_astra_全剧记忆库_S01-S09/memory_anon"
SLOW_023_DIR = ROOT / "023_astra_精简慢层人物卡_S01-S08_codex/memory_anon"
EXP018_TRAIN_PREDS = ROOT / "018_astra_阶段B识别轨迹_5p2_anon/train_balanced_1to1/predictions.jsonl"
EXP014_DIR = ROOT / "014_MELD_long_history"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def jsonl_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_json(path, value):
    _atomic_write(Path(path), json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _FrozenStore(MemoryStore):
    # The engine's save methods assign a new dictionary even on an in-memory store.
    def save_fast_record(self, record):
        raise TypeError("read-only composite store")

    def save_character_card(self, card):
        raise TypeError("read-only composite store")


def load_composite_store(fast_root=FAST_016_DIR, slow_root=SLOW_023_DIR) -> MemoryStore:
    # Open only the 016 fast layer: its original slow cards are outside this protocol.
    fast_root = Path(fast_root)
    fast = {}
    with _directory_lock(fast_root, exclusive=False):
        for key, entry in read_json(fast_root / "fast_index.json").items():
            if entry["skipped"]:
                record = FastMemoryRecord(**entry)
            else:
                text = (fast_root / _fast_path(entry)).read_text(encoding="utf-8")
                record = parse_fast_markdown(text, entry)
            require((record.record_id, record.skipped) == (key, entry["skipped"]), "invalid fast index")
            fast[key] = record
    cards = MemoryStore(slow_root)._cards
    require(len(fast) == 3552 and sum(r.skipped for r in fast.values()) == 307,
            "016 fast population changed")
    require(len(cards) == 199 and max(len(render_card_markdown(c)) for c in cards.values()) <= 1600,
            "023 card population or length changed")
    store = _FrozenStore(root=None)
    store._fast = MappingProxyType(fast)
    store._cards = MappingProxyType(dict(cards))
    return store


def load_episode_split_map(scheme_a_path=SCHEME_A_PATH) -> dict[tuple[int, int], str]:
    result = {}
    for season, groups in read_json(scheme_a_path)["episode_table"].items():
        for split, episodes in groups.items():
            require(split in {"train", "dev", "test"}, "unknown episode split")
            for episode in episodes:
                key = (int(season), episode)
                require(key not in result, f"episode assigned twice: {key}")
                result[key] = split
    return result


def train_ids():
    subsets = read_json(SCHEME_A_PATH)["subsets"]
    ids = set(subsets["train_all"])
    require(len(subsets["train_all"]) == len(ids) == 9638 and
            ids.isdisjoint(subsets["dev_all"]) and ids.isdisjoint(subsets["test_all"]),
            "invalid Scheme A train population")
    return ids


def load_train_targets(*, with_gold=False):
    ids = train_ids()
    # Apply the Scheme A whitelist in SQLite, before projecting any gold labels.
    sql = """
        SELECT sample_id, split, dialogue_id, utterance_id, season, episode,
               canonical_speaker AS speaker, text, file_id, scene_pk,
               script_utterance_id AS target_order, start_char, end_char
    """ + (", emotion" if with_gold else "") + """
        FROM meld_with_script WHERE sample_id IN (SELECT value FROM json_each(?))
        AND script_utterance_id IS NOT NULL
        ORDER BY script_utterance_id, start_char, sample_id
    """
    targets = []
    with closing(_connect(ANON_DB_PATH)) as conn:
        for row in conn.execute(sql, (json.dumps(sorted(ids)),)):
            values = dict(row)
            evaluation = {"gold_emotion": values.pop("emotion")} if with_gold else {}
            targets.append(MeldTarget(**values, evaluation_only=evaluation))
    require(len(targets) == len(ids) and {t.sample_id for t in targets} == ids,
            "missing or duplicate train alignments")
    return targets


def episode_group(season, episode):
    """Scheme A names both halves of script 134 separately."""
    if (season, episode) == (6, 16):
        episode = 15
    return f"S{season:02d}E{episode:02d}"


def build_balanced_episode_folds(train_targets, exp014_flags, num_folds=3, seed=42) -> dict[str, Any]:
    targets = list(train_targets)
    seasons = sorted({t.season for t in targets})
    groups = defaultdict(list)
    for t in targets:
        groups[episode_group(t.season, t.episode)].append(t)
    require(1 < num_folds <= len(groups), "invalid number of folds")
    # Feature vector: utterances, positives, seven emotion counts, episodes per season.
    vectors = {}
    for episode, group in groups.items():
        emotions = Counter(t.evaluation_only["gold_emotion"] for t in group)
        require(set(emotions) <= set(EMOTIONS), "unknown gold emotion")
        positives = sum(exp014_flags[t.sample_id]["needs_long_history"] for t in group)
        vectors[episode] = (len(group), positives, *(emotions[e] for e in EMOTIONS),
                            *(int(s == group[0].season) for s in seasons))
    means = [sum(col) / num_folds for col in zip(*vectors.values())]
    weights = [1 / max(1, m)**2 for m in means]
    loads = [[0] * len(means) for _ in range(num_folds)]
    assignment = {}
    sizes = [0] * num_folds
    order = sorted(groups)
    random.Random(seed).shuffle(order)

    def cost(load):
        return sum(w * (a - m)**2 for a, m, w in zip(load, means, weights))

    for ep in sorted(order, key=lambda e: -vectors[e][0]):
        v = vectors[ep]
        # Keep total episode counts within one, then minimize normalized imbalance.
        fold = min(range(num_folds), key=lambda f: (
            sizes[f], cost([a + b for a, b in zip(loads[f], v)]) - cost(loads[f]), f))
        assignment[ep] = fold
        sizes[fold] += 1
        loads[fold] = [a + b for a, b in zip(loads[fold], v)]

    # Best improving pair exchange. For squared error the two-fold delta is
    # 2 * sum(weight * d * (load_left - load_right + d)), d = right - left.
    pairs = []
    for i, left in enumerate(order):
        for right in order[i + 1:]:
            delta = [b - a for a, b in zip(vectors[left], vectors[right])]
            terms = [(k, 2 * weights[k] * d) for k, d in enumerate(delta) if d]
            constant = sum(wd * delta[k] for k, wd in terms)
            pairs.append((left, right, delta, terms, constant))
    while True:
        best, change = None, -1e-12
        for left, right, delta, terms, constant in pairs:
            a, b = assignment[left], assignment[right]
            if a == b:
                continue
            diff = constant + sum(wd * (loads[a][k] - loads[b][k]) for k, wd in terms)
            if diff < change:
                best, change = (left, right, delta, a, b), diff
        if best is None:
            break
        left, right, delta, a, b = best
        assignment[left], assignment[right] = b, a
        for k, d in enumerate(delta):
            loads[a][k] += d
            loads[b][k] -= d

    sample_folds = {t.sample_id: assignment[ep] for ep, group in groups.items() for t in group}
    require(len(sample_folds) == len(targets), "duplicate fold sample")
    summary = [{"fold": f, "episodes": sizes[f], "samples": v[0], "exp014_positive": v[1],
                "emotions": dict(zip(EMOTIONS, v[2:9], strict=True)),
                "season_episodes": dict(zip(map(str, seasons), v[9:], strict=True))}
               for f, v in enumerate(loads)]
    episode_folds = {f"S{t.season:02d}E{t.episode:02d}": sample_folds[t.sample_id] for t in targets}
    return dict(fold_of_episode=episode_folds, fold_of_sample=sample_folds, fold_summary=summary)


class GoldLabelVault:
    def __init__(self, rows):
        allowed = train_ids()
        require(set(rows) == allowed, "vault must contain exactly Scheme A train_all")
        for entry in rows.values():
            require(set(entry) == {"gold_emotion", "fold"} and entry["gold_emotion"] in EMOTIONS
                    and type(entry["fold"]) is int and entry["fold"] in range(3), "invalid vault row")
        self._rows = {s: dict(r) for s, r in rows.items()}

    def get_gold(self, sample_id, *, exclude_fold: int | None = None):
        row = self._rows.get(sample_id)
        if row is None or row["fold"] == exclude_fold:
            raise PermissionError(f"label unavailable: {sample_id}")
        return row["gold_emotion"]

    def save(self, path):
        write_json(path, self._rows)

    @classmethod
    def load(cls, path):
        return cls(read_json(path))


class WriterSourceGuard:
    def __init__(self, store=None, episode_split_map=None):
        if store is None:
            store = load_composite_store()
        if episode_split_map is None:
            episode_split_map = load_episode_split_map()
        self.sources = MappingProxyType({
            r.record_id: (episode_split_map.get((r.season, r.episode), "unmapped"), r.skipped)
            for r in store.fast_records})

    def _check(self, record_id, split, allow_skipped):
        source, skipped = self.sources.get(record_id, ("unknown", False))
        if source != split or (skipped and not allow_skipped):
            raise PermissionError(f"{record_id}: {source}, skipped={skipped}")

    def assert_train_writer_source(self, record_id, *, allow_skipped=False):
        self._check(record_id, "train", allow_skipped)

    def assert_unseen_test_source(self, record_id, *, allow_skipped=False):
        self._check(record_id, "test", allow_skipped)


def validate_query(query):
    require(isinstance(query, dict) and set(query) == {"people", "keywords"},
            "expected people and keywords")
    cleaned = asdict(parse_search_query(query))
    require(any(cleaned.values()), "empty search")
    return cleaned


def audit_exp018_queries(exp018_path=EXP018_TRAIN_PREDS, train_all_ids=None) -> dict[str, Any]:
    allowed = train_ids() if train_all_ids is None else set(train_all_ids)
    searched, skipped, seen = {}, set(), set()
    for row in jsonl_rows(exp018_path):
        sid = row["sample_id"]
        require(sid in allowed and sid not in seen and row["status"] == "success",
                f"invalid 018 member: {sid}")
        seen.add(sid)
        calls = row["search_calls"]
        if row["searched"] is True:
            require(isinstance(calls, list) and len(calls) == 1 and calls[0]["name"] == "search_memory",
                    f"invalid 018 search: {sid}")
            searched[sid] = validate_query(calls[0]["arguments"])
        else:
            require(row["searched"] is False and calls == [], f"invalid 018 skip: {sid}")
            skipped.add(sid)
    missing = allowed - seen
    pending = skipped | missing
    counts = dict(total=len(seen), reused=len(searched), v1_skipped=len(skipped),
                  missing=len(missing), pending=len(pending))
    require(tuple(counts.values()) == (2876, 2238, 638, 6762, 7400), f"018 counts changed: {counts}")
    require(seen == set(read_json(SCHEME_A_PATH)["subsets"]["train_balanced_1to1"]),
            "018 subset differs from frozen train_balanced_1to1")
    return dict(counts=counts, reused_queries=searched, v1_skipped_ids=sorted(skipped),
                missing_ids=sorted(missing), pending_ids=sorted(pending))


def _audit_coordinates(store, targets):
    with closing(_connect(ANON_DB_PATH)) as db:
        spans = {row["scene_pk"]: tuple(row)[1:] for row in db.execute(
            "SELECT scene_pk,file_id,min(id),max(id) FROM script_utterances GROUP BY scene_pk,file_id")}
    for r in store.fast_records:
        first, last = spans[r.start_scene_pk], spans[r.end_scene_pk]
        require(first[0] == last[0] == r.file_id and first[1] == r.start_order and last[2] == r.end_order,
                f"016 source span mismatch: {r.record_id}")
    for t in targets:
        file_id, start, end = spans[t.scene_pk]
        require(t.file_id == file_id and start <= t.target_order <= end, f"invalid target: {t.sample_id}")
    cards_by_season = {}
    for season in sorted({t.season for t in targets}):
        cards = store.visible_cards(season)
        require(all(c.season_end < season for c in cards), "future slow card")
        cards_by_season[str(season)] = len(cards)
    return dict(verified_fast_spans=len(store._fast), verified_train_spans=len(targets),
                max_card_chars=max(len(render_card_markdown(c)) for c in store.character_cards),
                visible_cards_by_season=cards_by_season)


def build_and_save_protocol_manifest(out_dir: Path) -> dict[str, Any]:
    targets = load_train_targets(with_gold=True)
    splits = load_episode_split_map()
    require(all(splits.get((t.season, t.episode)) == "train" for t in targets), "non-train episode")
    flags = load_exp014_flags(EXP014_DIR)
    folds = build_balanced_episode_folds(targets, flags)
    require(len({t.file_id for t in targets}) == 129 and len(folds["fold_of_episode"]) == 130,
            "train episode count changed")
    file_groups = {(t.file_id, episode_group(t.season, t.episode)) for t in targets}
    require(len(file_groups) == len({group for _, group in file_groups}) == 129, "script groups changed")
    store = load_composite_store()
    guard = WriterSourceGuard(store, splits)
    audit = audit_exp018_queries(train_all_ids=folds["fold_of_sample"])
    files = [ANON_DB_PATH, SCHEME_A_PATH, EXP018_TRAIN_PREDS, FAST_016_DIR/"fast_index.json",
             SLOW_023_DIR/"slow_index.json", *(FAST_016_DIR/"fast").rglob("*.md"),
             *(SLOW_023_DIR/"slow").rglob("*.md"), *EXP014_DIR.glob("*/results/dia*.json")]
    manifest = dict(version="v2", seed=42, episode_group_aliases={"S06E16": "S06E15"}, **folds, input_sha256={str(p): file_hash(p) for p in files},
                    writer_sources={sid: dict(split=split, skipped=skip)
                                    for sid, (split, skip) in guard.sources.items()},
                    writer_train_ids=sorted(s for s, v in guard.sources.items() if v == ("train", False)),
                    writer_test_ids=sorted(s for s, v in guard.sources.items() if v == ("test", False)),
                    exp018_audit=audit["counts"], causal_audit=_audit_coordinates(store, targets))
    vault = GoldLabelVault({t.sample_id: dict(gold_emotion=t.evaluation_only["gold_emotion"],
                                              fold=folds["fold_of_sample"][t.sample_id]) for t in targets})
    out_dir.mkdir(parents=True, exist_ok=True)
    with _directory_lock(out_dir, exclusive=True):
        vault.save(out_dir / "train_gold_vault.json")
        manifest["train_gold_vault_sha256"] = file_hash(out_dir / "train_gold_vault.json")
        manifest["protocol_sha256"] = digest(manifest)
        write_json(out_dir / "protocol_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    result = build_and_save_protocol_manifest(parser.parse_args().out_dir)
    print(result["protocol_sha256"])
