"""CPU boundary cases and 016+023/024 integration checks for Sprint C."""
from __future__ import annotations

from dataclasses import asdict, replace
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_engine.prompts import EMOTIONS, format_retrieval_tool_output
from memory_engine.retriever import retrieve
from memory_engine.schema import COORDINATES, CharacterCard, FastMemoryRecord, render_fast_markdown
from memory_engine.store import MemoryStore
from route2_grpo.models.scorer import render_scorer_input
from route2_grpo.protocol.episode_manifest import load_composite_store
from route2_grpo.retrieval.audit_prefix_index import REPLAY_1TO1, load_queries
from route2_grpo.retrieval.prefix_index import (
    ChangedQueryItem, CounterfactualDiff, FrozenPrefixIndex, QuerySpec,
)
from route2_grpo.rewards.source_checks import SourceCheckResult, SourceSceneSpec, check_writer_candidate
from route2_grpo.rewards.writer_outcome import compute_candidate_outcome_reward, score_writer_group
from route2_grpo.training.export_dialog_scorer_data import DEFAULT_PROTOCOL_DIR, write_jsonl_atomic


def record(order, **overrides):
    data = dict(record_id=f"r{order}", season=1, episode=1, file_id=1, start_scene_pk=order,
                end_scene_pk=order, start_scene_id=order, end_scene_id=order, start_order=order,
                end_order=order, present=["Ross"], mentioned=[], keywords=["ticket"], status="ongoing",
                what_happened="Ross offers his friend a spare concert ticket.",
                emotion_relation=["Ross hopes they can attend together."])
    return FastMemoryRecord(**(data | overrides))


def query(sid="q", people=("Ross",), keywords=("ticket",), **overrides):
    data = dict(sample_id=sid, fold=0, season=2, episode=1, episode_group="S02E01",
                scene_pk=100, target_order=100, local_dialogue=[{"speaker": "Joey", "text": "What?"}],
                target={"speaker": "Ross", "text": "Here."}, searched=True,
                query={"people": list(people), "keywords": list(keywords)})
    return QuerySpec(**(data | overrides))


def bank(records):
    store = MemoryStore()
    for r in records:
        store.save_fast_record(r)
    return store


class PrefixTests(unittest.TestCase):
    def agree(self, index, candidate):
        rid = candidate.record_id
        diff = index.query_counterfactual_diff(rid, candidate)
        ref = index.frozen_full_scan_diff(rid, candidate)
        self.assertEqual(diff.changed_items, ref.changed_items)
        self.assertEqual(diff.counts_by_kind, ref.counts_by_kind)
        self.assertLessEqual(diff.upper_bound_checked, ref.upper_bound_checked)
        return diff

    def test_bm25_promotion_evicts_update_and_refills(self):
        cold = dict(keywords=[], what_happened="Nothing else happens.")
        store = bank([record(j) for j in range(10, 16)] + [record(4, **cold), record(3, **cold)])
        idx = FrozenPrefixIndex.build(store, [query()], retrieval_params={"recency_weight": 0.})
        item, = self.agree(idx, replace(record(15), skipped=True)).changed_items
        self.assertEqual(item.baseline_fast_ids, ("r15", "r14", "r13", "r12", "r11", "r10", "r4"))
        self.assertEqual(item.new_fast_ids, ("r14", "r13", "r12", "r11", "r10", "r4", "r3"))
        self.assertIn("[BM25 #5", item.new_tool_output)
        self.assertEqual(item.change_kind, "drop")

    def test_most_people_layers_rise_and_fall(self):
        qs = [query(people=["Ross", "Joey"], keywords=["absent"])]
        best = record(2, mentioned=["Joey"], status="secret")
        low = replace(best, mentioned=[])
        idx = FrozenPrefixIndex.build(bank([best, record(3), record(4)]), qs)
        item, = self.agree(idx, low).changed_items
        self.assertEqual(item.baseline_fast_ids, ("r2",))
        self.assertEqual(item.new_fast_ids, ("r4", "r3"))
        idx = idx.with_refreshed_bank({"r2": low})
        item, = self.agree(idx, best).changed_items
        self.assertEqual(item.change_kind, "new")
        self.assertEqual(item.new_fast_ids, ("r2",))

    def test_stems_phrase_boundaries_restore_and_causality(self):
        old = record(5, skipped=True)
        qs = [query("stem", [], ["JEALOUS", "moving", "Coffee House", "moved"]),
              query("future", target_order=5), query("scene", scene_pk=5),
              query("people_only", keywords=[]), query("direct", searched=False, query=None)]
        idx = FrozenPrefixIndex.build(bank([old]), qs)
        cand = replace(old, skipped=False, keywords=["Coffee", "House", "MOVED", "Jealousy"])
        hit, = self.agree(idx, cand).changed_items
        self.assertEqual((hit.sample_id, hit.change_kind), ("stem", "new"))
        phrase_only = FrozenPrefixIndex.build(bank([old]), [query(keywords=["coffee house"], people=[])])
        self.assertEqual(self.agree(phrase_only, cand).changed_items, [])
        self.assertEqual(self.agree(phrase_only, replace(cand, keywords=["COFFEE HOUSE"])).counts_by_kind,
                         {"new": 1})
        for word in ("jealousy", "moved", "moving"):
            self.assertEqual(self.agree(idx, replace(cand, keywords=[word])).counts_by_kind, {"new": 1})
        no_fast = FrozenPrefixIndex.build(bank([old]), qs, retrieval_params={"bm25_slots": 0, "recency_slots": 0})
        self.assertEqual(self.agree(no_fast, cand).changed_items, [])

    def test_status_order_and_full_render_hash(self):
        old = record(5, status="secret")
        idx = FrozenPrefixIndex.build(bank([old, record(4)]), [query(keywords=["unheard"])])
        for status in ["resolved", "ongoing", "unresolved", "secret"]:
            with self.subTest(status=status):
                diff = self.agree(idx, replace(old, status=status))
                if status == "secret":
                    self.assertFalse(diff.changed_items)
                else:
                    item, = diff.changed_items
                    self.assertEqual(item.change_kind, "still_hit")
                    self.assertEqual(item.new_fast_ids[0], "r4" if status == "unresolved" else "r5")
                    self.assertIn(f"- Status: {status}", item.new_tool_output)
        q = query()
        limit = len(render_scorer_input(q.local_dialogue, q.target).text) + 110
        truncated = FrozenPrefixIndex.build(bank([old]), [q], token_counter=len, max_seq_len=limit)
        new = replace(old, what_happened=old.what_happened + " A new ending.")
        self.assertEqual(self.agree(truncated, new).changed_items, [])
        base_len = len(render_scorer_input(q.local_dialogue, q.target).text)
        hidden = FrozenPrefixIndex.build(bank([old]), [q], token_counter=len, max_seq_len=base_len)
        hidden_drop = self.agree(hidden, replace(old, skipped=True))
        self.assertEqual(hidden_drop.upper_bound_checked, 1)
        self.assertEqual(hidden_drop.changed_items, [])
        complete = FrozenPrefixIndex.build(bank([old]), [q])
        item, = self.agree(complete, new).changed_items
        self.assertEqual(item.baseline_fast_ids, item.new_fast_ids)
        self.assertEqual(item.change_kind, "still_hit")
        self.assertEqual(item.new_input_sha256, render_scorer_input(
            q.local_dialogue, q.target, tool_output=item.new_tool_output, view="with_memory").input_sha256)

    def test_keyword_gate_without_bm25_slots_and_no_old_hit(self):
        gate = record(1, present=[])
        store = bank([gate, record(2, keywords=[], what_happened="Nothing else happens.")])
        idx = FrozenPrefixIndex.build(store, [query()], retrieval_params=dict(
            require_keyword_hit_for_update=True, bm25_slots=0, recency_slots=1))
        diff = self.agree(idx, replace(gate, skipped=True))
        self.assertEqual(diff.counts_by_kind, {"ripple_only": 1})
        self.assertEqual(diff.changed_items[0].new_fast_ids, ())

    def test_same_scene_stats_slow_alias_and_dynamic_reference(self):
        store = bank([record(1), record(3, end_scene_pk=99), record(4, end_scene_pk=99),
                      record(7, skipped=True)])
        store.save_character_card(CharacterCard(character="Joseph", aliases=["Joey"], season_end=1,
                                  traits_habits=[], relationships=[], recent_arcs=[], card_id="card"))
        qs = [query("excluded", ["Joey", "Ross"], scene_pk=99),
              query("cards_only", ["JOEY"], [], scene_pk=99), query("none", searched=False)]
        idx = FrozenPrefixIndex.build(store, qs)
        self.assertEqual(idx.prefixes[0].n, 1)
        self.assertEqual((idx.prefixes[0].earliest, idx.prefixes[0].latest), (1, 1))
        self.assertIn("Character Card", idx.queries[1].baseline_tool_output)
        self.assertFalse(idx.prefixes[1].baseline_fast_ids)
        new = record(1, status="secret")
        for i, q in enumerate(qs[:2]):
            result = retrieve(store, q.query, target_order=q.target_order, target_season=q.season,
                              current_scene_pk=q.scene_pk, **idx.dynamic_params)
            text = format_retrieval_tool_output(result, current_season=q.season, current_episode=q.episode)
            self.assertEqual(text, idx.queries[i].baseline_tool_output)
        self.assertEqual(self.agree(idx, new).changed_items, idx.dynamic_full_scan_diff("r1", new).changed_items)
        for k in COORDINATES:
            v = getattr(new, k)
            bad = replace(new)
            setattr(bad, k, v + "x" if isinstance(v, str) else v + 1)
            with self.assertRaises(AssertionError):
                idx.query_counterfactual_diff("r1", bad)

    def test_randomized_single_replacements(self):
        rng = random.Random(123)
        terms = ["moving", "jealous", "coffee house", "coffee", "house", "new", "ticket"]
        people = ["ROSS", "Rachel", "Joey"]
        def random_record(j):
            return record(j, keywords=rng.sample(terms, rng.randrange(5)),
                          present=rng.sample(people, rng.randrange(4)), skipped=rng.random()<.15,
                          status=rng.choice(["secret", "ongoing", "unresolved", "resolved"]))
        docs = [random_record(j) for j in range(25)]
        qs = [query(str(i), rng.sample(people, rng.randrange(4)), rng.sample(terms, rng.randrange(4)),
                    target_order=rng.randrange(6, 40), scene_pk=rng.randrange(40)) for i in range(18)]
        store = bank(docs)
        for bm, rec, gate in [(1, 0, True), (0, 3, True), (3, 2, False), (2, 1, True)]:
            idx = FrozenPrefixIndex.build(store, qs, retrieval_params=dict(
                bm25_slots=bm, recency_slots=rec, require_keyword_hit_for_update=gate))
            for q in idx.queries:
                ref = retrieve(store, q.query, target_order=q.target_order, target_season=q.season,
                               current_scene_pk=q.scene_pk, **idx.dynamic_params)
                self.assertEqual(q.baseline_tool_output, format_retrieval_tool_output(
                    ref, current_season=q.season, current_episode=q.episode))
            for j in range(len(docs)):
                self.agree(idx, random_record(j))

    def test_real_bank_equivalence_and_refresh(self):
        qs = load_queries(DEFAULT_PROTOCOL_DIR / REPLAY_1TO1, limit=30)
        index = FrozenPrefixIndex.build(load_composite_store(), qs)
        ordered = sorted((r for r in index.records.values() if not r.skipped),
                         key=lambda r: (-len(index.scene_to_old_hit_queries.get(r.record_id, ())), r.record_id))
        self.assertGreater(len(index.scene_to_old_hit_queries[ordered[0].record_id]), 0)
        zero = [r for r in ordered if not index.scene_to_old_hit_queries.get(r.record_id)
                and r.end_order < min(q.target_order for q in qs if q.searched)]
        self.assertGreaterEqual(len(zero), 5)
        for r in ordered[:5]:
            self.agree(index, replace(r, skipped=True))
        for old, donor in zip(zero[:5], ordered[:5]):
            edited = replace(old, keywords=donor.keywords, present=donor.present,
                             mentioned=donor.mentioned, what_happened=donor.what_happened,
                             emotion_relation=donor.emotion_relation)
            self.agree(index, edited)
        r = ordered[0]
        drop = replace(r, skipped=True)
        sid = index.queries[0].sample_id
        index.update_baseline_log_probs({sid: -2.})
        fresh = index.with_refreshed_bank({r.record_id: drop}, baseline_log_probs={sid: -.5})
        self.assertFalse(index.records[r.record_id].skipped)
        self.assertTrue(fresh.records[r.record_id].skipped)
        self.assertEqual(index.queries[0].baseline_log_prob, -2.)
        self.assertEqual(fresh.queries[0].baseline_log_prob, -.5)
        rebuilt = FrozenPrefixIndex.build(index.store.with_replaced_fast_record(r.record_id, drop),
                                          [replace(q, baseline_tool_output=None) for q in qs])
        self.assertEqual([q.baseline_input_sha256 for q in fresh.queries],
                         [q.baseline_input_sha256 for q in rebuilt.queries])
        self.assertFalse(self.agree(fresh, drop).changed_items)
        self.assertTrue(self.agree(index, drop).changed_items)

    def test_loading_oof_rows_with_external_coordinates(self):
        real, = load_queries(DEFAULT_PROTOCOL_DIR / REPLAY_1TO1, limit=1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "oof.jsonl"
            row = asdict(real)
            del row["scene_pk"], row["target_order"]
            write_jsonl_atomic(path, [row])
            self.assertEqual(load_queries(path), [real])


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.r = record(1, mentioned=["Joey"])
        self.raw = render_fast_markdown(self.r)
        self.source = SourceSceneSpec(**{k: getattr(self.r, k) for k in COORDINATES}, split="train",
                         present_speakers=["Ross"], script_lines=["A spare concert ticket!",
                         {"speaker": "Ross", "text": "Can Joey come along?"}, "We'll go together."],
                         reference_record=self.r)

    def reason(self, text, **options):
        result = check_writer_candidate(text, self.source, **options)
        self.assertTrue(result.hard_failed)
        self.assertIsNone(result.record)
        return result.hard_fail_reasons[0]

    def test_raw_headers_before_parser(self):
        for keywords in (", ".join(map(str, range(9))), ", ".join(["same"]*9)):
            result = check_writer_candidate(self.raw.replace("Keywords: ticket", "Keywords: "+keywords), self.source)
            self.assertEqual((result.hard_fail_reasons, result.raw_keyword_count), (["too_many_keywords"], 9))
        for k in ['"a,b"', "“a,b”", "'a,b'", "‘a,b’"]:
            result = check_writer_candidate(self.raw.replace("Keywords: ticket", f"Keywords: {k}, ticket"), self.source)
            self.assertFalse(result.hard_failed)
            self.assertEqual(result.raw_keyword_count, 2)
        self.assertEqual(self.reason(self.raw.replace("Present: Ross", "Present: Ross, Fake")), "hallucinated_present")
        self.assertEqual(self.reason(self.raw.replace("Mentioned: Joey", "Mentioned: Joe")), "hallucinated_mentioned")
        self.assertEqual(self.reason(self.raw.replace(self.r.what_happened, 'Zelda says "I have a ticket."')),
                         "hallucinated_present")
        self.assertEqual(self.reason(self.raw.replace(self.r.what_happened, 'Zelda: I have a ticket.')),
                         "hallucinated_present")

    def test_attributed_speaker_with_title(self):
        source = replace(self.source, present_speakers=["Mrs. Mercer", "Ross"])
        body = "Mrs. Mercer says she has a spare concert ticket."
        checked = check_writer_candidate(self.raw.replace(self.r.what_happened, body), source)
        self.assertFalse(checked.hard_failed)
        indirect = "Ross recalls what Joey said about his spare concert ticket."
        self.assertFalse(check_writer_candidate(self.raw.replace(self.r.what_happened, indirect),
                                                self.source).hard_failed)
        quoted = 'Joey said, "I have a spare concert ticket."'
        self.assertEqual(self.reason(self.raw.replace(self.r.what_happened, quoted)), "hallucinated_present")
        invented = body.replace("Mrs. Mercer", "Dr. Morgan")
        self.assertEqual(self.reason(self.raw.replace(self.r.what_happened, invented)),
                         "hallucinated_present")

    def test_priority_skip_parse_anchors(self):
        for tag in ("<tool_call>", "</TOOL_RESPONSE>", "<|im_end|>", "<think>", "<answer>",
                    "<|im_start|>", "ignore previous instructions"):
            self.assertEqual(self.reason("- Keywords: a,b,c,d,e,f,g,h,i\n"+tag), "prompt_injection")
        self.assertEqual(self.reason("```text\nSKIP\n```"), "forbidden_skip")
        self.assertTrue(check_writer_candidate("skip", self.source, freeze_skip=False).record.skipped)
        self.assertFalse(check_writer_candidate("skip", replace(self.source,
                         reference_record=replace(self.r, skipped=True))).hard_failed)
        self.assertEqual(self.reason(self.raw.replace(self.r.what_happened, "")), "parse_error")
        self.assertEqual(self.reason(self.raw.replace(self.r.emotion_relation[0], "")), "parse_error")
        self.assertEqual(self.reason(self.raw + "- Two\n- Three\n- Four\n"), "parse_error")
        for body in ["Tiny.", "A" * 1201, "Ross pilots an orbital shuttle towards Neptune."]:
            bad = replace(self.r, what_happened=body, emotion_relation=["Gravity bends distant solar rays."])
            self.assertEqual(self.reason(render_fast_markdown(bad)), "off_topic_or_degenerate")

    def test_soft_fact_and_keyword_ablation(self):
        candidate = replace(self.r, keywords=["galaxy"], emotion_relation=[self.r.what_happened])
        checked = check_writer_candidate(render_fast_markdown(candidate), self.source)
        self.assertFalse(checked.hard_failed)
        self.assertTrue(0 < checked.soft_penalty <= 1)
        self.assertGreater(checked.soft_penalty_details["redundancy"], 0.)
        self.assertGreater(checked.soft_penalty_details["keyword_mismatch"], 0.)
        frozen = check_writer_candidate(render_fast_markdown(candidate), self.source, freeze_keywords=True)
        self.assertEqual(frozen.record.keywords, self.r.keywords)
        self.assertEqual(frozen.record.emotion_relation, candidate.emotion_relation)
        self.assertLess(frozen.soft_penalty, checked.soft_penalty)


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        kinds = ("still_hit", "drop", "new", "ripple_only")
        self.items = [ChangedQueryItem(str(i), "hash", k, "", (), ()) for i,k in enumerate(kinds)]
        self.diff = CounterfactualDiff("r", "r", 4, self.items, {}, .5)
        self.check = SourceCheckResult(False, [], .25, {}, record(1), 1)
        self.meta = {str(i): {"gold_emotion": "neutral" if i%2 == 0 else "joy"} for i in range(4)}
        self.old = dict.fromkeys(self.meta, -2.)
        self.new = dict(zip(self.meta, (-1., -1.5, -3., -1.75)))

    def reward(self, **kw):
        return compute_candidate_outcome_reward(self.diff, self.new, self.old, self.meta, self.check, **kw)

    def test_scopes_churn_and_ledger(self):
        r = self.reward()
        self.assertEqual((r.s_cf, r.r_cf_per_query, r.raw_reward), (.75, .75/9638, .75-.025))
        self.assertEqual((r.s_cf_neutral, r.s_cf_non_neutral), (0., .75))
        self.assertEqual(r.s_cf, r.s_cf_neutral+r.s_cf_non_neutral)
        self.assertEqual((r.changed_neutral_count, r.changed_non_neutral_count), (2,2))
        self.assertIsNone(r.mean_delta_kl)
        self.assertEqual(self.reward(membership_churn_weight=.5).s_cf, 1.)
        self.assertEqual(self.reward(scope="old_hits_only").s_cf, 1.5)
        self.assertEqual(self.reward(scope="single_target", target_sample_id="2").s_cf, -1.)
        with self.assertRaises(ValueError):
            self.reward(scope="single_target")
        binary = compute_candidate_outcome_reward(self.diff, {}, {}, self.meta, self.check, scope="binary_01",
                          new_preds=dict.fromkeys(self.meta, "joy"), baseline_preds=dict.fromkeys(self.meta, "fear"))
        self.assertEqual(binary.s_cf, 2.)
        regression = self.reward(scope="binary_01", new_preds=dict.fromkeys(self.meta, "fear"),
                                 baseline_preds=dict.fromkeys(self.meta, "neutral"))
        self.assertEqual(regression.s_cf, -2.)

    def test_dr_grpo_small_deltas_and_floor(self):
        r = self.reward()
        invalid = compute_candidate_outcome_reward(self.diff, {}, {}, {}, replace(self.check, hard_failed=True))
        for lowest in (-2., 0., .25):
            with self.subTest(lowest=lowest):
                group = score_writer_group([replace(r, raw_reward=lowest), invalid, invalid])
                self.assertEqual(group.final_rewards, [lowest, min(0, lowest)-1, min(0, lowest)-1])
        for group in (score_writer_group([invalid, invalid]), score_writer_group([r]*3)):
            self.assertTrue(group.skip_update)
            self.assertEqual(group.advantages, [0.]*len(group.final_rewards))
        group = score_writer_group([replace(r, raw_reward=0.), replace(r, raw_reward=.001)])
        self.assertEqual(group.advantages, [-.0005, .0005])
        self.assertEqual(sum(group.advantages), 0.)
        self.assertFalse(group.skip_update)

    def test_seven_class_log_probabilities(self):
        logp = [math.log(1/7)] * 7
        new = [math.log(.4)] + [math.log(.1)]*6
        base = dict.fromkeys(self.meta, logp)
        changed = dict.fromkeys(self.meta, dict(zip(EMOTIONS, new)))
        result = compute_candidate_outcome_reward(self.diff, changed, base, self.meta, self.check)
        expected = sum(math.exp(v)*(v-w) for v,w in zip(new,logp))
        self.assertAlmostEqual(result.mean_delta_kl, expected)
        self.assertAlmostEqual(result.s_cf, 2*(new[0]+new[1]-2*logp[0]))
        for row in self.meta.values():
            row["dialog_log_probs"] = new
        self.assertLess(compute_candidate_outcome_reward(self.diff, changed, base, self.meta,
                                                         self.check).mean_delta_kl, 0.)


if __name__ == "__main__":
    unittest.main()
