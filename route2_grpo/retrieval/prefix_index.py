"""Exact single-record replay within a frozen causal prefix, with two scan oracles."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from heapq import nsmallest
import math
from time import perf_counter
from typing import Any, Literal

from memory_engine.prompts import format_retrieval_tool_output
from memory_engine.retriever import (
    RetrievalResult, RetrievedFastRecord, SearchQuery, Tokens, _bm25, _frequency, _tokens,
    parse_search_query, retrieve,
)
from memory_engine.schema import COORDINATES, CharacterCard, FastMemoryRecord
from memory_engine.store import MemoryStore
from route2_grpo.data.blind_queries import RETRIEVAL
from route2_grpo.models.scorer import render_scorer_input


@dataclass(frozen=True)
class QuerySpec:
    sample_id: str
    fold: int
    season: int
    episode: int
    episode_group: str
    scene_pk: int
    target_order: int
    local_dialogue: list[dict[str, str]]
    target: dict[str, str]
    searched: bool
    query: dict[str, list[str]] | None
    gold_emotion: str | None = None
    exp014_needs_long_history: bool | None = None
    baseline_log_prob: float | None = None
    baseline_input_sha256: str | None = None
    baseline_tool_output: str | None = None


type ChangeKind = Literal["still_hit", "drop", "new", "ripple_only"]


@dataclass(frozen=True)
class ChangedQueryItem:
    sample_id: str
    new_input_sha256: str
    change_kind: ChangeKind
    new_tool_output: str
    baseline_fast_ids: tuple[str, ...]
    new_fast_ids: tuple[str, ...]


@dataclass(frozen=True)
class CounterfactualDiff:
    scene_id: str
    candidate_record_id: str
    upper_bound_checked: int
    changed_items: list[ChangedQueryItem]
    counts_by_kind: dict[str, int]
    elapsed_ms: float


@dataclass(slots=True, eq=False)
class _Doc:
    record: FastMemoryRecord
    segments: tuple[tuple[Tokens, ...], ...]
    lengths: tuple[int, ...]
    people: frozenset[str]
    freqs: dict[Tokens, tuple[int, ...]]
    stems: set[str]

    @classmethod
    def make(cls, record, vocabulary):
        segments = (tuple(map(_tokens, record.keywords)), (_tokens(record.what_happened),),
                    tuple(map(_tokens, record.emotion_relation)))
        stems = {s for field in segments for phrase in field for s in phrase}
        freqs = {}
        for stem in stems:
            for phrase in vocabulary.get(stem, ()):
                counts = tuple(_frequency(phrase, field) for field in segments)
                if any(counts):
                    freqs[phrase] = counts
        return cls(record, segments, tuple(sum(map(len, field)) for field in segments),
                   frozenset(p.casefold() for p in record.present + record.mentioned), freqs, stems)


@dataclass
class _Prefix:
    query: SearchQuery
    phrases: dict[Tokens, str]
    cards: list[CharacterCard]
    prefer_people: bool
    n: int
    averages: tuple[float, ...]
    avg_people: float
    earliest: int
    latest: int
    phrase_idf: dict[Tokens, float]
    people_idf: dict[str, float]
    denom_people: float
    bm25_pool: list[RetrievedFastRecord]
    update_pools_by_people_count: dict[int, list[RetrievedFastRecord]]
    baseline_fast_ids: tuple[str, ...] = ()
    baseline_slot_sig: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = ()

    def bm_key(self, hit):
        return (self.prefer_people and not hit.matched_people, -hit.score,
                -hit.record.end_order, hit.record.record_id)


def _phrases(query):
    result = {}
    for keyword in query.keywords:
        if phrase := _tokens(keyword):
            result.setdefault(phrase, keyword)
    return result


def _update_key(hit):
    r = hit.record
    return (r.status not in {"resolved", "ongoing"}, -r.end_order, r.record_id)


def _visible(record, q):
    return record.end_order < q.target_order and record.end_scene_pk != q.scene_pk


def _select_updates(pools, selected, slots):
    for count in sorted(pools, reverse=True):
        available = [h for h in pools[count] if h.record.record_id not in selected]
        if available:
            return available[:slots]
    return []


class FrozenPrefixIndex:
    """Background statistics are fixed until refresh. Query order is caller order."""

    @classmethod
    def build(cls, store: MemoryStore, queries: Sequence[QuerySpec | Mapping[str, Any]], *,
              retrieval_params=None, tokenizer=None, token_counter: Callable | None = None,
              max_seq_len=4608) -> FrozenPrefixIndex:
        self = cls()
        self.params = {**RETRIEVAL, **(retrieval_params or {})}
        bm = self.params["bm25_slots"]
        rec = self.params["recency_slots"]
        if any(type(v) is not int or v < 0 for v in (bm, rec)):
            raise ValueError("slot counts must be nonnegative integers")
        self.dynamic_params = self.params.copy()
        self.dynamic_params["top_k"] = self.dynamic_params.pop("bm25_slots") + rec
        self.rec = rec if self.params.get("enable_recency_slot", True) else 0
        self.bm = bm + rec - self.rec
        for k in ("people_weight", "recency_weight", "people_coverage_weight"):
            if self.params[k] < 0 or not math.isfinite(self.params[k]):
                raise ValueError(f"invalid {k}")
        self.render_options = dict(tokenizer=tokenizer, token_counter=token_counter,
                                   max_seq_len=max_seq_len, view="with_memory")
        self.store = MemoryStore()
        self.records = {r.record_id: r for r in store.fast_records}
        # A detached in-memory snapshot also keeps later caller writes out of both oracles.
        self.store._fast = self.records
        self.store._cards = {c.card_id: c for c in store.character_cards}
        keys = {f.name for f in fields(QuerySpec)}
        self.queries = [deepcopy(q if isinstance(q, QuerySpec) else
                                 QuerySpec(**{k: q[k] for k in keys if k in q})) for q in queries]
        if len({q.sample_id for q in self.queries}) != len(self.queries):
            raise ValueError("duplicate sample_id")
        self.scene_to_old_hit_queries = defaultdict(list)
        self.phrase_first_stem_to_queries = defaultdict(list)
        self.person_to_queries = defaultdict(list)
        self._gate_queries = defaultdict(list)
        self._vocabulary = defaultdict(set)
        parsed = []
        for i, q in enumerate(self.queries):
            search = parse_search_query(q.query if q.searched else None)
            phrases = _phrases(search)
            parsed.append((search, phrases))
            if phrases and self.bm + self.rec:
                for phrase in phrases:
                    self._vocabulary[phrase[0]].add(phrase)
                    self.phrase_first_stem_to_queries[phrase[0]].append((i, phrase))
                for person in search.people:
                    self.person_to_queries[person.casefold()].append(i)

        self._docs = [_Doc.make(r, self._vocabulary) for r in
                      sorted(self.records.values(), key=lambda r: r.end_order) if not r.skipped]
        self.prefixes: list[_Prefix | None] = [None] * len(queries)
        by_phrase, by_person, by_scene = defaultdict(list), defaultdict(list), defaultdict(list)
        totals = [0, 0, 0, 0]
        cursor = 0
        card_cache = {}
        for i in sorted(range(len(queries)), key=lambda i: self.queries[i].target_order):
            q = self.queries[i]
            while cursor < len(self._docs) and self._docs[cursor].record.end_order < q.target_order:
                doc = self._docs[cursor]
                for field, length in enumerate((*doc.lengths, len(doc.people))):
                    totals[field] += length
                for phrase in doc.freqs:
                    by_phrase[phrase].append(doc)
                for p in doc.people:
                    by_person[p].append(doc)
                by_scene[doc.record.end_scene_pk].append(doc)
                cursor += 1
            search, phrases = parsed[i]
            if q.season not in card_cache:
                card_cache[q.season] = self.store.visible_cards(q.season)
            names = {p.casefold() for p in search.people}
            cards = [c for c in card_cache[q.season]
                     if any(p.casefold() in names for p in [c.character, *c.aliases])]
            excluded = by_scene.get(q.scene_pk, ())
            n = cursor - len(excluded)
            sums = totals.copy()
            for doc in excluded:
                for field, length in enumerate((*doc.lengths, len(doc.people))):
                    sums[field] -= length
            earliest = latest = q.target_order - 1
            if n:
                earliest = next(d.record.end_order for d in self._docs if d.record.end_scene_pk != q.scene_pk)
                latest = next(self._docs[j].record.end_order for j in range(cursor - 1, -1, -1)
                              if self._docs[j].record.end_scene_pk != q.scene_pk)

            def idf(df):
                return math.log1p((n - df + 0.5) / (df + 0.5))

            phrase_idf = {p: idf(len(by_phrase[p]) - sum(p in d.freqs for d in excluded)) for p in phrases}
            person_df = {p: len(by_person[p.casefold()]) - sum(p.casefold() in d.people for d in excluded)
                         for p in search.people}
            people_idf = {p: idf(df) for p, df in person_df.items()}
            prefix = _Prefix(search, phrases, cards, self.params["prefer_people_match"] and bool(names),
                             n, tuple(v / max(n, 1) for v in sums[:3]),
                             sums[3] / max(n, 1), earliest, latest, phrase_idf, people_idf,
                             sum(people_idf[p] for p, df in person_df.items() if df), [], {})
            self.prefixes[i] = prefix
            if phrases and self.bm + self.rec:
                docs = {d for p in phrases for d in by_phrase[p] if d.record.end_scene_pk != q.scene_pk}
                hits = [self._hit(prefix, d) for d in docs]
                prefix.bm25_pool = nsmallest(self.bm + 2, hits, key=prefix.bm_key)
                if self.rec:
                    layers = defaultdict(list)
                    for d in {d for p in names for d in by_person[p] if d.record.end_scene_pk != q.scene_pk}:
                        h = self._update(prefix, d)
                        layers[len(h.matched_people)].append(h)
                    prefix.update_pools_by_people_count = {
                        m: nsmallest(self.bm + self.rec + 2, layer, key=_update_key)
                        for m, layer in layers.items()}
                # With zero BM25 slots a sole keyword hit can gate other records' updates.
                if not self.bm and self.params["require_keyword_hit_for_update"] and len(hits) == 1:
                    self._gate_queries[hits[0].record.record_id].append(i)
            hits = self._replay(prefix, None, None)
            prefix.baseline_fast_ids = tuple(h.record.record_id for h in hits)
            prefix.baseline_slot_sig = tuple(
                (h.record.record_id, h.slot_source, tuple(h.matched_keywords), tuple(h.matched_people))
                for h in hits
            )
            for rid in prefix.baseline_fast_ids:
                self.scene_to_old_hit_queries[rid].append(i)
            output, sha = self._render(q, RetrievalResult(prefix.query, prefix.cards, hits))
            if ((q.baseline_input_sha256 is not None and q.baseline_input_sha256 != sha)
                    or (q.baseline_tool_output is not None and q.baseline_tool_output != output)):
                raise ValueError(f"stale baseline cache for {q.sample_id}")
            self.queries[i] = replace(q, baseline_input_sha256=sha, baseline_tool_output=output)
        return self

    @staticmethod
    def _update(prefix, doc):
        return RetrievedFastRecord(doc.record, "recent_update", 0.,
                                   [v for p, v in prefix.phrases.items() if p in doc.freqs],
                                   [p for p in prefix.query.people if p.casefold() in doc.people])

    def _hit(self, prefix, doc):
        hit = self._update(prefix, doc)
        if not hit.matched_keywords:
            return None
        # For a newly introduced term use frozen df=0. An entirely empty field
        # has no measured avgdl; one token is the normalization unit in that case.
        score = sum(w * _bm25(f, length, avg or 1., prefix.phrase_idf[p])
                    for p in prefix.phrases if p in doc.freqs
                    for w, f, length, avg in zip((3, 1, 1), doc.freqs[p], doc.lengths, prefix.averages))
        score += self.params["people_weight"] * sum(
            _bm25(1, len(doc.people), prefix.avg_people or 1., prefix.people_idf[p])
            for p in hit.matched_people)
        if prefix.denom_people and hit.matched_people:
            coverage = sum(prefix.people_idf[p] for p in hit.matched_people) / prefix.denom_people
            score *= 1. + self.params["people_coverage_weight"] * coverage
        recency = ((doc.record.end_order - prefix.earliest) / max(1, prefix.latest - prefix.earliest)
                   if prefix.n else 0.)
        score *= 1. + self.params["recency_weight"] * recency
        return RetrievedFastRecord(doc.record, "bm25", score, hit.matched_keywords, hit.matched_people)

    def _replay(self, prefix, scene_id, doc):
        hits = [h for h in prefix.bm25_pool if h.record.record_id != scene_id]
        if doc and (h := self._hit(prefix, doc)):
            hits.append(h)
            hits.sort(key=prefix.bm_key)
        selected = hits[:self.bm]
        if not self.rec or (self.params["require_keyword_hit_for_update"] and not hits):
            return selected
        pools = {m: [h for h in layer if h.record.record_id != scene_id]
                 for m, layer in prefix.update_pools_by_people_count.items()}
        if doc:
            update = self._update(prefix, doc)
            if count := len(update.matched_people):
                pool = pools.setdefault(count, [])
                pool.append(update)
                pool.sort(key=_update_key)
        return selected + _select_updates(pools, {h.record.record_id for h in selected}, self.rec)

    def _scan(self, q, prefix, scene_id, candidate_doc):
        """Exhaustively score visible documents; no postings, pools or replay selection."""
        if not prefix.phrases or not self.bm + self.rec:
            return []
        hits, updates = [], []
        def consider(doc):
            if hit := self._hit(prefix, doc):
                hits.append(hit)
            if self.rec and doc.people and any(p.casefold() in doc.people for p in prefix.query.people):
                updates.append(self._update(prefix, doc))
        for doc in self._docs:
            if doc.record.end_order >= q.target_order:
                break
            if doc.record.end_scene_pk != q.scene_pk and doc.record.record_id != scene_id:
                consider(doc)
        if candidate_doc:
            # Cross-check candidate phrase matching independently of the first-stem index.
            counts = {p: tuple(_frequency(p, field) for field in candidate_doc.segments)
                      for p in prefix.phrases}
            consider(replace(candidate_doc, freqs={p: fs for p, fs in counts.items() if any(fs)}))
        hits.sort(key=prefix.bm_key)
        selected = hits[:self.bm]
        if self.rec and (hits or not self.params["require_keyword_hit_for_update"]):
            ids = {h.record.record_id for h in selected}
            remaining = [h for h in updates if h.record.record_id not in ids]
            if remaining:
                count = max(len(h.matched_people) for h in remaining)
                layer = sorted((h for h in remaining if len(h.matched_people) == count), key=_update_key)
                selected.extend(layer[:self.rec])
        return selected

    def _render(self, q, result):
        output = format_retrieval_tool_output(
            result, current_season=q.season,
            current_episode=q.episode) if q.searched else None
        return output, render_scorer_input(q.local_dialogue, q.target, tool_output=output,
                                           **self.render_options).input_sha256

    def _validate(self, scene_id, candidate):
        original = self.records[scene_id]
        if any(getattr(original, k) != getattr(candidate, k) for k in COORDINATES):
            raise AssertionError(f"replacement changed identity or causal coordinates of {scene_id}")

    def _diff(self, scene_id, candidate, mode):
        start = perf_counter()
        self._validate(scene_id, candidate)
        doc = None if candidate.skipped else _Doc.make(candidate, self._vocabulary)
        if mode == "incremental":
            upper = set(self.scene_to_old_hit_queries.get(scene_id, ()))
            upper.update(self._gate_queries.get(scene_id, ()))
            if doc:
                for stem in doc.stems:
                    upper.update(i for i, phrase in self.phrase_first_stem_to_queries.get(stem, ()))
                for p in doc.people:
                    upper.update(self.person_to_queries.get(p, ()))
            indices = sorted(upper)
        else:
            indices = range(len(self.queries))
        store = self.store.with_replaced_fast_record(scene_id, candidate) if mode == "dynamic" else None
        changed = []
        checked = 0
        for i in indices:
            q, prefix = self.queries[i], self.prefixes[i]
            if not _visible(candidate, q):
                continue
            checked += 1
            if store is not None and q.searched:
                result = retrieve(store, prefix.query, target_order=q.target_order,
                                  target_season=q.season, current_scene_pk=q.scene_pk, **self.dynamic_params)
            else:
                if mode == "incremental":
                    hits = self._replay(prefix, scene_id, doc)
                    # Exact no-op fast path: if scene_id is absent from both old and new slots
                    # and every retained slot's record/source/matched fields are identical,
                    # the serialized tool output and input SHA-256 are mathematically unchanged.
                    if scene_id not in prefix.baseline_fast_ids and (
                        tuple(
                            (h.record.record_id, h.slot_source, tuple(h.matched_keywords), tuple(h.matched_people))
                            for h in hits
                        ) == prefix.baseline_slot_sig
                    ):
                        continue
                else:
                    hits = self._scan(q, prefix, scene_id, doc)
                result = RetrievalResult(prefix.query, prefix.cards, hits)
            output, sha = self._render(q, result)
            if sha != q.baseline_input_sha256:
                ids = tuple(h.record.record_id for h in result.fast_records)
                old, new = scene_id in prefix.baseline_fast_ids, scene_id in ids
                kind = ("still_hit" if new else "drop") if old else ("new" if new else "ripple_only")
                changed.append(ChangedQueryItem(q.sample_id, sha, kind, output, prefix.baseline_fast_ids, ids))
        return CounterfactualDiff(scene_id, candidate.record_id, checked, changed,
                                  dict(Counter(x.change_kind for x in changed)), (perf_counter()-start)*1000)

    def query_counterfactual_diff(self, scene_id: str, candidate: FastMemoryRecord) -> CounterfactualDiff:
        return self._diff(scene_id, candidate, "incremental")

    def frozen_full_scan_diff(self, scene_id: str, candidate: FastMemoryRecord) -> CounterfactualDiff:
        return self._diff(scene_id, candidate, "frozen")

    def dynamic_full_scan_diff(self, scene_id: str, candidate: FastMemoryRecord) -> CounterfactualDiff:
        return self._diff(scene_id, candidate, "dynamic")

    def update_baseline_log_probs(self, log_probs: Mapping[str, float]) -> None:
        unknown = set(log_probs).difference(q.sample_id for q in self.queries)
        if unknown or not all(math.isfinite(v) for v in log_probs.values()):
            raise ValueError("unknown sample_id or nonfinite baseline")
        self.queries = [replace(q, baseline_log_prob=log_probs.get(q.sample_id, q.baseline_log_prob))
                        for q in self.queries]

    def with_refreshed_bank(self, new_fast_records: Mapping[str, FastMemoryRecord], *,
                            baseline_log_probs: Mapping[str, float] | None = None) -> FrozenPrefixIndex:
        for rid, record in new_fast_records.items():
            self._validate(rid, record)
        bank = MemoryStore()
        bank._fast = {**self.records, **new_fast_records}
        bank._cards = self.store._cards
        queries = [replace(q, baseline_input_sha256=None, baseline_tool_output=None,
                           baseline_log_prob=None) for q in self.queries]
        options = {k: v for k, v in self.render_options.items() if k != "view"}
        fresh = self.build(bank, queries, retrieval_params=self.params, **options)
        fresh.update_baseline_log_probs(baseline_log_probs or {})
        return fresh
