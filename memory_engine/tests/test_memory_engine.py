import json
import math
import sqlite3
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

# unittest discovery also works when launched from outside the repository.
PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))
from memory_engine import (
    CharacterCard, FastMemoryRecord, MemoryStore, RetrievalResult, RetrievedFastRecord, SearchQuery,
    StageBConfig, format_retrieval_tool_output, get_local_context,
    load_meld_targets, load_scenes, parse_card_markdown, parse_fast_markdown,
    parse_search_query, render_card_markdown, render_fast_markdown, retrieve,
)
from memory_engine.db import _connect

DB = PACKAGE.parents[1] / "experiment/MELD_Friends_DB/meld_friends.sqlite3"


def scene(n=1, **overrides):
    values = dict(
        record_id=f"S01E01_sc{n:02}", season=1, episode=1, file_id=1,
        start_scene_pk=n, end_scene_pk=n, start_scene_id=n, end_scene_id=n,
        start_order=10*n, end_order=10*n+3, present=["Ross"], mentioned=[],
        keywords=["fight"], status="unresolved", what_happened="They talk. Ross leaves.",
        emotion_relation=["Ross feels hurt."],
    )
    return FastMemoryRecord(**(values | overrides))


def card(name="Ross", season=1, **fields):
    return CharacterCard(**(dict(
        character=name, card_id=f"S{season:02}_end:{name}", season_end=season,
        aliases=[], traits_habits=["Enjoys museums."], relationships=["Knows Rachel."],
        recent_arcs=["Starts a new job."],
    ) | fields))


def make_store(*records):
    store = MemoryStore()
    for record in records:
        store.save_fast_record(record)
    return store


def search(store, keywords=("fight",), people=("Ross",), **options):
    args = {"target_order": 2000, "target_season": 2} | options
    return retrieve(store, SearchQuery(list(people), list(keywords)), **args)


def ids(result):
    return [hit.record.record_id for hit in result.fast_records]


class MarkdownTests(unittest.TestCase):
    def test_fast_round_trip_with_chunk_coordinates_and_csv(self):
        original = scene(record_id="S01E01_sc01-03", end_order=33, end_scene_id=3, end_scene_pk=3,
                         present=["Ross", "Rachel"], mentioned=['Amy, Jr.', 'Mr. "X"'],
                         keywords=["on a break", "Copy Place", "copy place", " "],
                         what_happened="She asks.\n\nHe tells her what happened.",
                         emotion_relation=["Ross feels guilty.", "Rachel leaves."])
        text = render_fast_markdown(original)
        self.assertIn("- Keywords: on a break, Copy Place", text)
        metadata = {k: v for k, v in asdict(original).items()
                    if k.startswith(("start_", "end_")) or k in {"season", "episode", "file_id"}}
        self.assertEqual(parse_fast_markdown(text, metadata), original)
        model = text.replace(original.record_id, "guessed").replace("Ross, Rachel", "Chloe")
        model = model.replace("- Status:", "- **Status:**").replace("## What Happened", "## WHAT HAPPENED")
        self.assertEqual(parse_fast_markdown("```markdown\n" + model + "```",
                                             metadata, present=original.present,
                                             record_id=original.record_id), original)

    def test_skip_and_validation(self):
        record = scene()
        skip = parse_fast_markdown(" ```\n skip \n``` ", asdict(record))
        self.assertTrue(skip.skipped)
        self.assertEqual(skip.present, ["Ross"])
        self.assertEqual(render_fast_markdown(skip).strip(), "SKIP")
        source = [" Copy Place ", "copy place", ""] + [str(n) for n in range(10)]
        self.assertEqual(scene(keywords=source).keywords, ["Copy Place", *map(str, range(7))])
        parsed = parse_fast_markdown(render_fast_markdown(record).replace("Keywords: fight",
                                     "Keywords: " + ", ".join(source)), asdict(record))
        self.assertEqual(parsed.keywords, scene(keywords=source).keywords)
        for status in ["ongoing", "resolved", "secret", "unresolved"]:
            self.assertEqual(scene(status=status.upper()).status, status)
        with self.assertRaisesRegex(ValueError, "status"):
            scene(status="sad")
        with self.assertRaises(ValueError):
            parse_fast_markdown("SKIP")
        with self.assertRaises(ValueError):
            scene(end_order=1)
        with self.assertRaises(ValueError):
            scene(emotion_relation=["a", "b", "c", "d"])

    def test_card_round_trip(self):
        original = card(aliases=["Dr. Geller", "Geller, Ross"], recent_arcs=[])
        self.assertEqual(parse_card_markdown(render_card_markdown(original)), original)


class StoreTests(unittest.TestCase):
    def test_disk_round_trip_and_skip_transitions(self):
        with TemporaryDirectory(dir=PACKAGE) as root:
            store = MemoryStore(root)
            record = scene(record_id="S01E01_sc01-02", end_scene_id=2, end_scene_pk=2, end_order=27)
            store.save_fast_record(record)
            for season in (1, 2):
                store.save_character_card(card(season=season))
            root = Path(root)
            self.assertTrue((root / "slow/S01_end/Ross.md").exists())
            path = root / "fast/S01/S01E01_sc01-02.md"
            self.assertEqual(path.read_text(), render_fast_markdown(record))
            self.assertEqual(MemoryStore(root).fast_records, [record])
            for skipped in [True, False]:
                new = replace(record, skipped=skipped)
                store.save_fast_record(new)
                self.assertEqual(path.exists(), not skipped)
                entry = json.loads((root / "fast_index.json").read_text())[record.record_id]
                for key in ["season", "episode", "file_id", "start_scene_pk", "end_scene_pk",
                            "start_scene_id", "end_scene_id", "start_order", "end_order", "skipped"]:
                    self.assertEqual(entry[key], getattr(new, key))
                loaded = MemoryStore(root)
                self.assertEqual(loaded.fast_records, [new])
                self.assertEqual(loaded.visible_cards(3), [card(season=2)])

    def test_overlay_isolated_and_repeatable_including_skip_and_unskip(self):
        with TemporaryDirectory(dir=PACKAGE) as root:
            store = MemoryStore(root)
            a, b = scene(), scene(2, keywords=["picnic"], skipped=True)
            store.save_fast_record(a)
            store.save_fast_record(b)
            store.save_character_card(card())
            def snapshot():
                return {p: (p.read_bytes(), p.stat().st_mtime_ns)
                        for p in Path(root).rglob("*") if p.is_file()}
            before = snapshot()
            changed = store.with_replaced_fast_record(a.record_id, replace(a, keywords=["picnic"]))
            hidden = store.with_replaced_fast_record(a.record_id, replace(a, skipped=True))
            unhidden = hidden.with_replaced_fast_record(b.record_id, replace(b, skipped=False))
            self.assertEqual(ids(search(changed, ["picnic"], [])), [a.record_id])
            self.assertEqual(ids(search(store, ["picnic"], [])), [])
            self.assertEqual(ids(search(hidden)), [])
            self.assertEqual(ids(search(unhidden, ["picnic"], [])), [b.record_id])
            self.assertEqual(unhidden.visible_cards(2), [card()])
            self.assertEqual(ids(search(MemoryStore(root))), [a.record_id])
            unhidden.save_character_card(card("Monica"))
            unhidden.fast_records[0].keywords.clear()
            self.assertEqual(snapshot(), before)
            store.save_fast_record(replace(a, skipped=True))
            self.assertEqual(ids(search(changed, ["picnic"], [])), [a.record_id])
            with self.assertRaises(KeyError):
                store.with_replaced_fast_record("missing", a)
            with self.assertRaises(ValueError):
                store.with_replaced_fast_record(a.record_id, b)

    def test_index_preserves_independent_writers_and_rejects_unsafe_paths(self):
        with TemporaryDirectory(dir=PACKAGE) as root:
            def save(i):
                MemoryStore(root).save_fast_record(scene(i))
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(save, range(1, 9)))
            store = MemoryStore(root)
            self.assertEqual(len(store.fast_records), 8)
            with self.assertRaises(ValueError):
                store.save_fast_record(scene(record_id="../../outside"))
            with self.assertRaises(ValueError):
                store.save_character_card(card("../outside"))


class RetrievalTests(unittest.TestCase):
    def test_query_and_people_only_cards(self):
        for empty in [None, "null", "NO_SEARCH", "", {}, "{}", SearchQuery()]:
            self.assertEqual(parse_search_query(empty), SearchQuery())
        with self.assertRaises(ValueError):
            parse_search_query({"keywords": "breakup"})
        self.assertEqual(parse_search_query('{"people":[" Ross ", "ross"], "keywords":[" "]}'),
                         SearchQuery(["Ross"]))
        store = make_store(scene())
        for c in [card(aliases=["old alias"]), card(season=2, aliases=["Doctor G"]),
                  card(season=3, aliases=["future alias"]), card("Rachel")]:
            store.save_character_card(c)
        for season, count in [(1, 0), (2, 1), (3, 1)]:
            r = search(store, ["  "], ["ross"], target_season=season)
            self.assertEqual(r.fast_records, [])
            self.assertEqual([c.season_end for c in r.character_cards], [season-1]*count)
        r = search(store, [], ["doctor g"], target_season=3, always_include_people=["Rachel"])
        self.assertEqual([(c.character, c.season_end) for c in r.character_cards],
                         [("Rachel", 1), ("Ross", 2)])
        self.assertEqual(search(store, [], ["future alias", "old alias"], target_season=3).character_cards, [])
        self.assertEqual(search(store, [], []).character_cards, [])

    def test_causal_idf_and_bonus_ignore_every_invisible_record(self):
        a, b = scene(), scene(2, keywords=["pasta"])
        store = make_store(a, b)
        opts = dict(target_order=50, current_scene_pk=4, enable_recency_slot=False)
        initial = search(store, **opts)
        self.assertEqual(ids(initial), [a.record_id])
        for r in [scene(3, skipped=True), scene(4), scene(5, start_order=44, end_order=50),
                  scene(6), scene(7, record_id="chunk", start_order=12, end_order=95,
                                  start_scene_pk=2, end_scene_pk=9, end_scene_id=9)]:
            store.save_fast_record(r)
        self.assertEqual(search(store, **opts), initial)

    def test_people_alone_never_pass_bm25_gate(self):
        store = make_store(*(scene(i, keywords=["museum"], mentioned=["Rachel"])
                             for i in range(1, 101)))
        self.assertEqual(search(store, [], ["Ross"]).fast_records, [])
        body_hits = search(store, ["Ross"], ["Ross"], enable_recency_slot=False).fast_records
        self.assertEqual(len(body_hits), 4)  # The body explicitly says "Ross leaves."
        self.assertTrue(all(h.matched_keywords == ["Ross"] for h in body_hits))
        self.assertEqual(search(store, ["breakup"], ["Ross"], enable_recency_slot=False).fast_records, [])
        self.assertEqual(search(store, ["Rachel"], ["Rachel"], enable_recency_slot=False).fast_records, [])
        self.assertEqual(search(store, ["breakup"], ["Ross"]).fast_records, [])
        update, = search(store, ["breakup"], ["Ross"], require_keyword_hit_for_update=False).fast_records
        self.assertEqual((update.record.end_scene_id, update.slot_source), (100, "recent_update"))

    def test_body_fields_phrases_boundaries_and_suffixes(self):
        a = scene(keywords=["on a break", "copy", "place", "parties", "boxes"],
                  what_happened="She is jealous. They chatted and forgave him.",
                  emotion_relation=["Ross loves working and reconciled."])
        store = make_store(a)
        query = ["on a break", "copy place", "party", "box", "jealousy", "chat", "love", "work",
                 "reconcile", "on break", "art"]
        h, = search(store, query, []).fast_records
        self.assertEqual(h.matched_keywords, ["on a break", "party", "box", "jealousy", "chat",
                                              "love", "work", "reconcile"])
        h, = search(make_store(scene(keywords=["copy places"])), ["COPY PLACE"], []).fast_records
        self.assertEqual(h.matched_keywords, ["COPY PLACE"])

    def test_field_weights_and_people_bonus(self):
        # Identical lengths in every document isolate the exact 3:1:1 weights.
        base = dict(keywords=["book"], what_happened="book", emotion_relation=["book"])
        records = [scene(i, **(base | delta)) for i, delta in enumerate(
            [dict(keywords=["fight"]), dict(what_happened="fight"), dict(emotion_relation=["fight"])], 1)]
        hits = search(make_store(*records), people=[], recency_weight=0).fast_records
        self.assertEqual([h.record.record_id for h in hits], [r.record_id for r in (records[0],records[2],records[1])])
        self.assertAlmostEqual(hits[1].score, math.log1p(0.5/3.5))
        self.assertAlmostEqual(hits[0].score, 3*hits[1].score)
        self.assertEqual(hits[1].score, hits[2].score)
        a, b = scene(present=[], mentioned=["Ross"]), scene(2, present=["Monica"])
        hits = search(make_store(a,b), recency_weight=0, enable_recency_slot=False,
                      people_coverage_weight=0).fast_records
        self.assertEqual(hits[0].record, a)
        self.assertEqual(hits[0].matched_people, ["Ross"])
        self.assertAlmostEqual(hits[0].score-hits[1].score, 2.5*math.log(2))

    def test_idf_weighted_people_coverage(self):
        # Three common-name hits, two rare-name hits, and one keyword-only hit.
        records = [scene(i, present=people) for i, people in enumerate(
            (["Ross"], ["Ross"], ["Jill"], ["Ross", "Jill"], ["Monica"]), 1)]
        store = make_store(*records)
        options = dict(people=["Ross", "Jill", "Absent"], enable_recency_slot=False, top_k=5)
        original = search(store, **options, people_coverage_weight=0).fast_records
        weighted = search(store, **options).fast_records
        common, rare = math.log1p(2.5 / 3.5), math.log1p(3.5 / 2.5)
        weights = {"Ross": common, "Jill": rare}
        baselines = {h.record.record_id: h.score for h in original}
        for hit in weighted:
            fraction = sum(weights[p] for p in hit.matched_people) / (common + rare)
            self.assertAlmostEqual(hit.score, baselines[hit.record.record_id] * (1 + 0.75 * fraction))
        self.assertEqual(weighted[0].matched_people, ["Ross", "Jill"])
        for value in (-1, math.inf, -math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    search(store, people_coverage_weight=value)
                with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    StageBConfig("db", "store", "output", people_coverage_weight=value)

    def test_temporal_tool_headers_and_legacy_format(self):
        result = RetrievalResult(SearchQuery(), [], [])
        position = dict(current_season=3, current_episode=16)
        self.assertEqual(format_retrieval_tool_output(result, **position),
                         "Current position: S03E16\n\nNo matching prior memory.")
        for partial in ({}, {"current_season": 3}, {"current_episode": 16}):
            self.assertEqual(format_retrieval_tool_output(result, **partial), "No matching prior memory.")
        result.character_cards = [card(season=i) for i in (1, 2, 3)]
        labels = ("earlier in current episode", "1 episode earlier", "3 episodes earlier",
                  "1 season earlier", "2 seasons earlier", "earlier", "earlier")
        for i, (season, ep) in enumerate(((3,16), (3,15), (3,13), (2,20), (1,2), (3,17), (4,1)), 1):
            record = scene(i, season=season, episode=ep, record_id=f"S{season:02d}E{ep:02d}_sc{i:02d}")
            slot = "bm25" if i < 6 else "recent_update"
            result.fast_records.append(RetrievedFastRecord(record, slot, 0, [], []))
        formatted = format_retrieval_tool_output(result, **position)
        legacy = format_retrieval_tool_output(result)
        for i, (hit, label) in enumerate(zip(result.fast_records, labels), 1):
            slot = f"BM25 #{i}" if i < 6 else f"Recent Update #{i-5}"
            self.assertIn(f"[{slot} | {label}]\n# {hit.record.record_id}", formatted)
            self.assertIn(f"[{slot}]\n# {hit.record.record_id}", legacy)
        for c, rel in zip(result.character_cards, ("2 seasons earlier", "previous season", "prior")):
            self.assertIn(f"[Character Card | end of S{c.season_end:02d}, {rel}]\n# {c.card_id}", formatted)
            self.assertIn(f"[Character Card]\n# {c.card_id}", legacy)

    def test_recency_bonus_and_deterministic_ties(self):
        a, b = scene(), scene(2)
        c = replace(b, record_id="alphabetically-first")
        hits = search(make_store(c,a,b), people=[]).fast_records
        self.assertEqual([h.record for h in hits], [b,c,a])
        self.assertAlmostEqual(hits[0].score, 1.6 * hits[-1].score)
        self.assertEqual(ids(search(make_store(a,b), people=[], recency_weight=0)), [b.record_id,a.record_id])

    def test_rare_event_anchor_outweighs_recency(self):
        early = scene(keywords=["museum", "stolen fossil"])
        recent = [scene(i, keywords=["museum", "work"]) for i in range(2, 22)]
        hits = search(make_store(early, *recent), ["museum", "stolen fossil"], []).fast_records
        self.assertEqual([h.record for h in hits], [early, recent[-1], recent[-2]])

    def test_joanna_call_waiting_precedes_ten_unrelated_hits(self):
        older = [scene(i, season=1 if i <= 5 else 2, present=[], keywords=["call", "waiting"])
                 for i in range(1, 11)]
        joanna = scene(11, record_id="S03E20_sc04", season=3, episode=20, present=["Joanna"],
                       keywords=[], what_happened="They call her.")
        store = make_store(*older, joanna)
        opts = dict(keywords=["call", "waiting"], people=["Joanna"], top_k=10,
                    enable_recency_slot=False)
        ranked = search(store, **opts).fast_records
        self.assertEqual(ranked[0].record, joanna)
        self.assertEqual(ranked[0].matched_keywords, ["call"])
        self.assertEqual(len(ranked), 10)
        self.assertTrue(all(not hit.matched_people for hit in ranked[1:]))
        # Isolate the tier from the numerical people bonus.
        self.assertEqual(search(store, **opts, people_weight=0).fast_records[0].record, joanna)
        self.assertNotIn(joanna.record_id, ids(search(store, **opts, people_weight=0,
                                                      prefer_people_match=False)))
        store.save_character_card(card("Joanna"))
        store.save_character_card(card("Rachel"))
        only_people = search(store, [], ["Joanna"], require_keyword_hit_for_update=False)
        self.assertEqual(only_people.fast_records, [])
        self.assertEqual([c.character for c in only_people.character_cards], ["Joanna"])

    def test_move_on_ablation_and_slot_controls(self):
        people = ["Ross", "Rachel"]
        fights = [scene(i, present=people) for i in range(1, 5)]
        update = scene(5, present=["Ross"], mentioned=["Rachel"], keywords=["reconciliation"],
                       what_happened="They meet. They reconcile.", status="resolved")
        newer = scene(6, present=people, keywords=["errand"], status="secret")
        store = make_store(*fights, update, newer)
        result = search(store, people=people)
        self.assertEqual(ids(result), [r.record_id for r in [*reversed(fights[1:]), update]])
        self.assertEqual([h.slot_source for h in result.fast_records], ["bm25"]*3+["recent_update"])
        self.assertEqual(result.fast_records[-1].matched_keywords, [])
        self.assertEqual(result.fast_records[-1].matched_people, people)
        ablations = list(result.ablate_fast_records())
        self.assertEqual(len(ablations), 4)
        for i, (omitted, remaining) in enumerate(ablations):
            self.assertEqual(omitted, ids(result)[i])
            self.assertEqual(remaining, result.fast_records[:i] + result.fast_records[i+1:])
        self.assertEqual(ids(search(store, people=people, enable_recency_slot=False)),
                         [r.record_id for r in reversed(fights)])
        self.assertEqual(len(search(store, people=[], always_include_people=people).fast_records), 3)
        self.assertEqual(search(store, top_k=0).fast_records, [])
        self.assertEqual(len(search(store, top_k=2, recency_slots=0).fast_records), 2)

    def test_update_coverage_fallback_precedes_status_then_recency(self):
        anchor = scene(1, present=["Ross", "Rachel", "Monica"])
        pool = [scene(i, keywords=["errand"], present=names, status=status) for i,names,status in [
            (2, ["Ross", "Monica"], "resolved"), (3, ["Ross","Rachel"], "ongoing"),
            (4, ["Ross","Rachel"], "secret"), (5, ["Ross"], "resolved")]]
        result = search(make_store(anchor, *pool), people=anchor.present, recency_slots=2)
        self.assertEqual(ids(result), [r.record_id for r in [anchor, pool[1], pool[0]]])
        all_match = scene(6, keywords=["errand"], present=anchor.present, status="secret")
        result = search(make_store(anchor, *pool, all_match), people=anchor.present)
        self.assertEqual(result.fast_records[-1].record, all_match)


class DatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = {t.sample_id: t for t in load_meld_targets(DB)}

    def test_read_only_connection_and_missing_file(self):
        with TemporaryDirectory(dir=PACKAGE) as root:
            scratch = Path(root) / "read only?#.sqlite3"
            with closing(sqlite3.connect(scratch)) as writable:
                writable.execute("CREATE TABLE probe(value)")
            with closing(_connect(scratch)) as readonly:
                with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                    readonly.execute("INSERT INTO probe VALUES (1)")
            missing = Path(root) / "missing?#.sqlite"
            with self.assertRaises(sqlite3.OperationalError):
                load_scenes(missing)
            self.assertFalse(missing.exists())

    def test_scenes_global_order_empty_scenes_speakers_and_double_episode(self):
        scenes = load_scenes(DB, seasons=[1], episodes=[1])
        nonempty = load_scenes(DB, seasons=1, episodes=1, skip_empty=True)
        self.assertTrue(nonempty)
        self.assertGreater(len(scenes), len(nonempty))
        self.assertEqual([s for s in scenes if s.utterances], nonempty)
        self.assertTrue(all((s.start_order, s.end_order) == (None,None)
                            for s in scenes if not s.utterances))
        orders = []
        for s in nonempty:
            self.assertEqual((s.season, s.episode), (1, 1))
            self.assertEqual(s.start_order, s.utterances[0].order)
            self.assertEqual(s.end_order, s.utterances[-1].order)
            orders += [u.order for u in s.utterances]
        self.assertEqual(orders, sorted(set(orders)))
        joint = next(s for s in scenes if s.scene_id == 21)
        self.assertIn("Ross", joint.present_speakers)
        self.assertIn("Rachel", joint.present_speakers)
        self.assertNotIn("Ross and Rachel", joint.present_speakers)
        self.assertEqual(load_scenes(DB, seasons=[]), [])
        self.assertEqual(load_scenes(DB, seasons=2, episodes=12),
                         load_scenes(DB, seasons=2, episodes=[13]))

    def test_target_projection_filters_and_unaligned(self):
        targets = load_meld_targets(DB, splits=["dev"], seasons=[1], only_aligned=False)
        self.assertTrue(targets)
        self.assertTrue(all((t.split, t.season) == ("dev",1) for t in targets))
        self.assertEqual(load_meld_targets(DB, splits=[]), [])
        self.assertEqual([t for t in targets if t.target_order is not None],
                         load_meld_targets(DB, splits="dev", seasons=1))
        self.assertFalse(any(t.target_order is None for t in self.targets.values()))
        target = next(t for t in targets if t.target_order is None)
        self.assertEqual(set(target.evaluation_only), {"gold_emotion"})
        self.assertEqual(target.actor_input(), {"speaker": target.speaker, "text": target.text})
        for mode in ["meld_dialog", "same_scene", "script_window"]:
            with self.assertRaisesRegex(ValueError, "no accepted"):
                get_local_context(DB, target, mode)

    def test_span_prefix_and_absent_target_suffix_in_all_modes(self):
        target = self.targets["MELD:dev:dia4:utt3"]
        with closing(_connect(DB)) as conn:
            source, = conn.execute("SELECT text FROM script_utterances WHERE id=?",
                                   (target.target_order,)).fetchone()
            actual_label, = conn.execute("SELECT emotion FROM meld_utterances WHERE sample_id=?",
                                         (target.sample_id,)).fetchone()
            self.assertEqual(target.evaluation_only, {"gold_emotion": actual_label})
            forbidden = (source[target.start_char:target.end_char], source[target.end_char:].strip())
            self.assertTrue(all(forbidden))
            for mode in ["meld_dialog", "same_scene", "script_window"]:
                with self.subTest(mode=mode):
                    history = get_local_context(DB, target, mode, window=12)
                    self.assertGreater(len(history), 1)
                    self.assertLessEqual(len(history), 12)
                    self.assertEqual(get_local_context(DB, target, mode, 1), history[-1:])
                    self.assertEqual(get_local_context(DB, target, mode, 0), [])
                    self.assertTrue(history[-1].is_same_turn_prefix)
                    self.assertEqual(history[-1].text, source[:target.start_char])
                    self.assertEqual(history[-1].end_char, target.start_char)
                    self.assertTrue(all(u.order < target.target_order for u in history[:-1]))
                    self.assertEqual([u.order for u in history], sorted(u.order for u in history))
                    for u in history:
                        text, pk = conn.execute("SELECT text, scene_pk FROM script_utterances WHERE id=?",
                                                (u.order,)).fetchone()
                        self.assertEqual(u.text, text[u.start_char:u.end_char])
                        self.assertFalse(any(s in u.text for s in forbidden))
                        if mode == "same_scene":
                            self.assertEqual(pk, target.scene_pk)
                        if mode == "meld_dialog" and not u.is_same_turn_prefix:
                            self.assertTrue(conn.execute("""
                                SELECT 1 FROM meld_with_script WHERE split=? AND dialogue_id=?
                                AND utterance_id<? AND script_utterance_id=? AND start_char=? AND end_char=?
                            """, (target.split, target.dialogue_id, target.utterance_id,
                                  u.order, u.start_char, u.end_char)).fetchone())
        with self.assertRaises(ValueError):
            get_local_context(DB, target, "typo")
        with self.assertRaises(ValueError):
            get_local_context(DB, target, window=-1)

    def test_split_source_turn_reordered_dialogue_and_scene_boundary(self):
        split = self.targets["MELD:dev:dia5:utt6"]
        history = get_local_context(DB, split)
        self.assertEqual(sum(h.order == split.target_order for h in history), 1)
        now = self.targets["MELD:train:dia111:utt12"]
        prev = self.targets["MELD:train:dia111:utt11"]
        self.assertGreater(prev.target_order, now.target_order)
        self.assertNotIn(prev.target_order, [u.order for u in get_local_context(DB, now)])
        with closing(_connect(DB)) as conn:
            row = conn.execute("""
                SELECT m.sample_id FROM meld_with_script m
                WHERE m.start_char=0 AND m.script_utterance_id>1 AND NOT EXISTS (
                    SELECT 1 FROM script_utterances u WHERE u.file_id=m.file_id AND u.scene_pk=m.scene_pk
                    AND u.id<m.script_utterance_id) LIMIT 1
            """).fetchone()
        target = self.targets[row[0]]
        self.assertEqual(get_local_context(DB, target, "same_scene"), [])
        window = get_local_context(DB, target, "script_window", window=3)
        self.assertTrue(window)
        self.assertTrue(all(u.order < target.target_order for u in window))


if __name__ == "__main__":
    unittest.main()
