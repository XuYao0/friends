"""Causal field-weighted BM25 and character-specific recent updates."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from .schema import CharacterCard, FastMemoryRecord, unique_strings
from .store import MemoryStore


@dataclass
class SearchQuery:
    people: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.people = unique_strings(self.people)
        self.keywords = unique_strings(self.keywords)


type QueryInput = SearchQuery | Mapping[str, object] | str | None


def parse_search_query(obj_or_json: QueryInput = None) -> SearchQuery:
    obj = obj_or_json
    if isinstance(obj, str):
        if obj.strip().casefold() in {"", "no_search", "no search", "none"}:
            return SearchQuery()
        obj = json.loads(obj)
    if obj is None:
        return SearchQuery()
    if isinstance(obj, SearchQuery):
        return SearchQuery(obj.people, obj.keywords)
    if not isinstance(obj, Mapping):
        raise ValueError("a search query must be a JSON object or null")
    values = []
    for key in ("people", "keywords"):
        value = obj.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"{key} must be a list of strings")
        values.append(unique_strings(value))
    return SearchQuery(*values)


@dataclass
class RetrievedFastRecord:
    record: FastMemoryRecord
    slot_source: Literal["bm25", "recent_update"]
    score: float
    matched_keywords: list[str]
    matched_people: list[str]


@dataclass
class RetrievalResult:
    query: SearchQuery
    character_cards: list[CharacterCard]
    fast_records: list[RetrievedFastRecord]

    def ablate_fast_records(self) -> Iterator[tuple[str, list[RetrievedFastRecord]]]:
        for i, hit in enumerate(self.fast_records):
            yield hit.record.record_id, self.fast_records[:i] + self.fast_records[i + 1:]


@lru_cache(maxsize=16384)
def _stem(word: str) -> str:
    if word in {"jealous", "jealousy", "jealousies"}:
        return "jealous"
    if len(word) > 4 and word.endswith(("ies", "ied")):
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes", "oes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    else:
        # Silent e makes move/moved/moving and reconcile/reconciled converge.
        return word[:-1] if len(word) > 3 and word.endswith("e") and not word.endswith("ee") else word
    if len(word) > 2 and word[-1] == word[-2] and word[-1] in "bdgmnprt":
        word = word[:-1]
    return word


type Tokens = tuple[str, ...]
type TokenField = tuple[Tokens, ...]


@lru_cache(maxsize=32768)
def _tokens(text: str) -> Tokens:
    return tuple(_stem(w) for w in re.findall(r"[a-z0-9]+", text.casefold()))


def _frequency(phrase: Tokens, segments: TokenField) -> int:
    if len(phrase) == 1:
        return sum(tokens.count(phrase[0]) for tokens in segments)
    size = len(phrase)
    return sum(tokens[i:i + size] == phrase
               for tokens in segments for i in range(len(tokens) - size + 1))


def _bm25(freq: int, length: int, avg: float, idf: float) -> float:
    if not freq:
        return 0.0
    return idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * length / avg))


@dataclass
class _Document:
    record: FastMemoryRecord
    lengths: tuple[int, ...]
    frequencies: dict[Tokens, tuple[int, ...]]
    matched_people: list[str]
    people_length: int


def retrieve(store: MemoryStore, query: QueryInput, *, target_order: int, target_season: int,
             current_scene_pk: int | None = None, always_include_people: list[str] | None = None,
             top_k: int = 4, recency_slots: int = 1, enable_recency_slot: bool = True,
             recency_weight: float = 0.6, require_keyword_hit_for_update: bool = True,
             people_weight: float = 2.5, prefer_people_match: bool = True,
             people_coverage_weight: float = 0.75
             ) -> RetrievalResult:
    """Score each phrase once per document for IDF, and separately in each field for TF."""
    if top_k < 0 or recency_slots < 0:
        raise ValueError("slot counts must be nonnegative")
    for weight in (recency_weight, people_weight, people_coverage_weight):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("retrieval weights must be finite and nonnegative")
    query = parse_search_query(query)
    names = {p.casefold() for p in query.people + unique_strings(always_include_people or [])}
    cards = [c for c in store.visible_cards(target_season)
             if names.intersection(p.casefold() for p in [c.character, *c.aliases])]
    result = RetrievalResult(query, cards, [])
    # Deduplicate equivalent stems, retaining the first query spelling for explanations.
    phrases: dict[Tokens, str] = {}
    for keyword in query.keywords:
        if tokens := _tokens(keyword):
            phrases.setdefault(tokens, keyword)
    if not phrases or not top_k:
        return result

    docs: list[_Document] = []
    phrase_df: Counter[Tokens] = Counter()
    people_df: Counter[str] = Counter()
    for record in store.visible_fast_records(target_order, current_scene_pk):
        fields = (tuple(map(_tokens, record.keywords)), (_tokens(record.what_happened),),
                  tuple(map(_tokens, record.emotion_relation)))
        freqs = {}
        for phrase in phrases:
            counts = tuple(_frequency(phrase, segments) for segments in fields)
            if any(counts):
                freqs[phrase] = counts
                phrase_df[phrase] += 1
        people = {p.casefold() for p in record.present + record.mentioned}
        matched = [p for p in query.people if p.casefold() in people]
        people_df.update(matched)
        lengths = tuple(sum(map(len, segments)) for segments in fields)
        docs.append(_Document(record, lengths, freqs, matched, len(people)))

    if not docs:
        return result
    n = len(docs)
    averages = [sum(doc.lengths[i] for doc in docs) / n for i in range(3)]
    avg_people = sum(doc.people_length for doc in docs) / n
    earliest = min(d.record.end_order for d in docs)
    latest = max(d.record.end_order for d in docs)

    def idf(df: int) -> float:
        return math.log1p((n - df + 0.5) / (df + 0.5))

    phrase_idf = {phrase: idf(df) for phrase, df in phrase_df.items()}
    people_idf = {person: idf(df) for person, df in people_df.items()}
    denom_people = sum(people_idf[p] for p in query.people if p in people_idf)
    hits = []
    for doc in docs:
        if not doc.frequencies:
            continue
        score = sum(weight * _bm25(count, length, avg, phrase_idf[phrase])
                    for phrase, counts in doc.frequencies.items()
                    for weight, count, length, avg in zip((3, 1, 1), counts, doc.lengths, averages))
        score += people_weight * sum(_bm25(1, doc.people_length, avg_people, people_idf[p])
                                     for p in doc.matched_people)
        if people_coverage_weight and denom_people > 0 and doc.matched_people:
            coverage = sum(people_idf[p] for p in doc.matched_people) / denom_people
            score *= 1.0 + people_coverage_weight * coverage
        recency = (doc.record.end_order - earliest) / max(1, latest - earliest)
        score *= 1.0 + recency_weight * recency
        hits.append(RetrievedFastRecord(doc.record, "bm25", score,
                                        [phrases[p] for p in doc.frequencies], doc.matched_people))
    hits.sort(key=lambda h: (prefer_people_match and bool(query.people) and not h.matched_people,
                             -h.score, -h.record.end_order, h.record.record_id))
    reserved = min(recency_slots, top_k) if enable_recency_slot else 0
    result.fast_records = hits[:top_k - reserved]
    if not reserved or not query.people or (require_keyword_hit_for_update and not hits):
        return result
    selected = {h.record.record_id for h in result.fast_records}
    updates = [d for d in docs if d.matched_people and d.record.record_id not in selected]
    if updates:
        most_people = max(len(d.matched_people) for d in updates)
        updates = [d for d in updates if len(d.matched_people) == most_people]
        updates.sort(key=lambda d: (d.record.status not in {"resolved", "ongoing"},
                                    -d.record.end_order, d.record.record_id))
        for doc in updates[:reserved]:
            result.fast_records.append(RetrievedFastRecord(
                doc.record, "recent_update", 0.0,
                [phrases[p] for p in doc.frequencies], doc.matched_people,
            ))
    return result
