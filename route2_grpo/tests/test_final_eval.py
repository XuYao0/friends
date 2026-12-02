"""Final-eval tests. Real held-out data is only exported in a temporary directory."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_engine import retriever
from memory_engine.prompts import EMOTIONS
from memory_engine.schema import CharacterCard, FastMemoryRecord
from memory_engine.store import MemoryStore
from route2_grpo.evaluation import final_eval as ev
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic

CALL = '<think>Recall.</think><tool_call>{"name":"search_memory","arguments":{"people":["A"],"keywords":["ticket","offer"]}}</tool_call>'
ANSWER = "<think>Context.</think><answer>joy</answer>"


def blind(i, season=2):
    return dict(sample_id=f"sample{i}", split="dev", season=season, episode=1,
                episode_group=f"S{season:02d}E01", scene_pk=10, target_order=20,
                local_dialogue=[], target=dict(speaker="A", text=f"Turn {i}."), exp014_needs_long_history=i%2 == 0)


def fast(i, kw, **changes):
    r = FastMemoryRecord(record_id=f"r{i}", season=1, episode=1, file_id=1, start_scene_pk=i,
                         end_scene_pk=i, start_scene_id=i, end_scene_id=i, start_order=i, end_order=i,
                         present=["A"], mentioned=[], keywords=[kw], status="secret", what_happened="Waiting.",
                         emotion_relation=["Worry."])
    return replace(r, **changes)


def card(name, season):
    return CharacterCard(card_id=f"{season}-{name}", season_end=season, character=name, aliases=[name+" alias"],
                         traits_habits=[name+" habit"], relationships=[name+" friend"], recent_arcs=[name+" arc"])


def logs(gold, prob):
    return [math.log(prob if e == gold else (1-prob)/6) for e in EMOTIONS]


def dataset():
    # Unequal episode sizes and both neutral/categorically emotional examples.
    vault, base = {}, []
    for i, (s, g) in enumerate([(1, "neutral"), (2, "neutral"), (2, "joy"), (3, "anger")]):
        row = blind(i, s)
        vault[row["sample_id"]] = dict(gold_emotion=g, episode_group=row["episode_group"], split="dev")
        base.append(dict(**row, pred_emotion=g, log_probs=logs(g, .5), searched=True, query={"keywords": ["apple"]},
                         r1_strict_format_ok=True, r2_strict_format_ok=True, recalled_card_ids=[],
                         recalled_fast_records=[dict(record_id="x", status="secret"), dict(record_id="y")]))
    return base, vault


class FinalEvalTests(unittest.TestCase):
    def test_real_sealed_export(self):
        with TemporaryDirectory() as tmp:
            summary = ev.export_sealed_eval_splits(tmp)
            groups = {s: set() for s in ("train", "dev", "test")}
            for coords, s in ev.load_episode_split_map().items():
                groups[s].add(ev.episode_group(*coords))
            self.assertTrue(groups["train"].isdisjoint(groups["dev"] | groups["test"]))
            self.assertTrue(groups["dev"].isdisjoint(groups["test"]))
            for s, n, e in (("dev", 899, 16), ("test", 2977, 37)):
                path = Path(tmp) / f"{s}_all_eval_{n}.jsonl"
                rows = list(iter_jsonl(path))
                self.assertEqual(len(rows), n)
                self.assertEqual(len({r["sample_id"] for r in rows}), n)
                subset = {r["episode_group"] for r in rows}
                self.assertEqual(len(subset), e)
                self.assertTrue(subset <= groups[s])
                self.assertTrue(all(r["split"] == s for r in rows))
                self.assertNotIn(b'"gold_emotion"', path.read_bytes())
                self.assertEqual(set(rows[0]), {*ev.META, "target", "local_dialogue"})
                vault = Path(summary[s]["vault_path"])
                self.assertEqual(vault, Path(tmp, "sealed_vaults", s+"_gold_vault.json"))
                self.assertTrue(vault.is_file())

    def test_derangement_and_fast_switch(self):
        store = MemoryStore()
        store.save_fast_record(fast(1, "ticket"))
        for s in (1, 2):
            for name in "ABCDE":
                store.save_character_card(card(name, s))
        self.assertIs(ev.apply_card_ablation(store, "normal"), store)
        empty = ev.apply_card_ablation(store, "none")
        self.assertFalse(empty.character_cards)
        self.assertEqual(empty.fast_records, store.fast_records)
        changed = ev.apply_card_ablation(store, "mismatched", seed=19)
        self.assertEqual(changed.character_cards, ev.apply_card_ablation(store, "mismatched", seed=19).character_cards)
        def body(c):
            return (tuple(c.traits_habits), tuple(c.relationships), tuple(c.recent_arcs))
        for s in (1, 2):
            orig = {c.card_id: c for c in store.character_cards if c.season_end == s}
            new = {c.card_id: c for c in changed.character_cards if c.season_end == s}
            self.assertEqual(orig.keys(), new.keys())
            self.assertCountEqual(map(body, orig.values()), map(body, new.values()))
            for key, c in new.items():
                self.assertNotEqual(body(c), body(orig[key]))
                self.assertEqual((c.character, c.aliases), (orig[key].character, orig[key].aliases))
        disabled = ev.apply_fast_ablation(changed, disable_fast=True)
        self.assertFalse(disabled.fast_records)
        self.assertEqual(disabled.character_cards, changed.character_cards)
        self.assertEqual(len(store.fast_records), 1)
        singleton = MemoryStore()
        singleton.save_character_card(card("only", 1))
        with self.assertRaisesRegex(ValueError, "derangement"):
            ev.apply_card_ablation(singleton, "mismatched")

    def test_dynamic_prefix_batch_and_scorer(self):
        store = MemoryStore()
        for r in (fast(1, "ticket"), fast(2, "offer"), fast(10, "ticket"), fast(20, "ticket")):
            store.save_fast_record(r)
        store.save_character_card(card("A", 1))
        store.save_character_card(card("A", 2))
        rows = [blind(0), blind(1)]
        def both(prompts):
            return [CALL, ANSWER] if len(prompts) == 2 else [ANSWER]
        def score(inputs):
            self.assertTrue(inputs[0]["tool_output"] and inputs[1]["tool_output"] is None)
            self.assertEqual(set(inputs[0]), {"local_dialogue", "target", "tool_output"})
            return [logs("joy", .4)] * 2
        with TemporaryDirectory() as tmp, patch.object(retriever, "retrieve", wraps=retriever.retrieve) as retrieve:
            kwargs = dict(arm_name="original", arm_mode="two_step", recognizer_gen_fn=both,
                          out_dir=tmp, scorer_fn=score, run_signature="mock-v1")
            with patch.object(ev, "read_json", side_effect=AssertionError("No vault access")):
                original = ev.run_arm_inference(rows, store, **kwargs)
            self.assertEqual(retrieve.call_count, 1)
            self.assertEqual((retrieve.call_args.kwargs["top_k"], retrieve.call_args.kwargs["recency_slots"]), (7, 2))
            p, direct = original
            self.assertEqual((p["r1_raw"], p["r2_raw"], p["pred_emotion"]), (CALL, ANSWER, "joy"))
            self.assertTrue(p["r1_strict_format_ok"] and p["r2_strict_format_ok"])
            self.assertFalse(direct["searched"])
            self.assertEqual(p["recalled_card_ids"], ["1-A"])
            self.assertEqual({h["record_id"] for h in p["recalled_fast_records"]}, {"r1", "r2"})
            for row, pred in zip(rows, original, strict=True):
                self.assertEqual(pred["log_probs"], logs("joy", .4))
                self.assertEqual(pred["input_sha256"], ev.render_scorer_input(
                    row["local_dialogue"], row["target"], tool_output=pred["tool_output"]).input_sha256)
            # More visible 'offer' documents make 'ticket' rare; fixed prefix df would miss the change.
            self.assertEqual(p["recalled_fast_records"][0]["record_id"], "r2")
            for i in range(3, 9):
                store.save_fast_record(fast(i, "offer"))
            rewritten = ev.run_arm_inference(rows, store, **{**kwargs, "arm_name": "changed"})
            self.assertEqual(rewritten[0]["recalled_fast_records"][0]["record_id"], "r1")
            self.assertNotEqual(rewritten[0]["input_sha256"], p["input_sha256"])
            self.assertEqual(list(iter_jsonl(Path(tmp, "preds_original.jsonl"))), original)
            with self.assertRaisesRegex(ValueError, "Resume inputs"):
                ev.run_arm_inference(rows, store, **kwargs)

    def test_leaks_and_causality_fail_closed(self):
        with TemporaryDirectory() as tmp:
            gen = Mock(return_value=[CALL])
            kwargs = dict(arm_name="guard", arm_mode="two_step", recognizer_gen_fn=gen, out_dir=tmp)
            for row in (dict(blind(0), gold_emotion="joy"), dict(blind(0), target={"gold_emotion": "joy"})):
                with self.assertRaisesRegex(AssertionError, "gold_emotion"):
                    ev.run_arm_inference([row], MemoryStore(), **kwargs)
            gen.assert_not_called()
            for i, r in enumerate((fast(20, "ticket"), fast(10, "ticket"), None)):
                result = retriever.RetrievalResult(retriever.SearchQuery(), [card("A", 2)] if r is None else [],
                          [] if r is None else [retriever.RetrievedFastRecord(r, "bm25", 1., [], [])])
                with patch.object(retriever, "retrieve", return_value=result), self.assertRaisesRegex(AssertionError, "Noncausal"):
                    ev.run_arm_inference([blind(0)], MemoryStore(), **{**kwargs, "arm_name": f"bad{i}"})
            with patch.object(retriever, "retrieve", side_effect=AssertionError("dialog-only search")):
                pred, = ev.run_arm_inference([blind(0)], MemoryStore(), **{**kwargs, "arm_mode": "dialog_only"})
            self.assertIsNone(pred["pred_emotion"])
            self.assertFalse(pred["r1_strict_format_ok"] or pred["searched"])

    def test_resume_batches(self):
        with TemporaryDirectory() as tmp:
            generate = Mock(side_effect=[[ANSWER], InterruptedError()])
            kwargs = dict(arm_name="resume", arm_mode="dialog_only", recognizer_gen_fn=generate,
                          out_dir=tmp, batch_size=1, run_signature="fixed")
            rows = [blind(0), blind(1)]
            with self.assertRaises(InterruptedError):
                ev.run_arm_inference(rows, MemoryStore(), **kwargs)
            self.assertFalse(Path(tmp, "preds_resume.jsonl").exists())
            generate.side_effect = [[ANSWER]]
            self.assertEqual(len(ev.run_arm_inference(rows, MemoryStore(), **kwargs)), 2)
            self.assertEqual(generate.call_count, 3)
            ev.run_arm_inference(rows, MemoryStore(), **kwargs)
            self.assertEqual(generate.call_count, 3)

    def test_holm(self):
        for ps, expected in (([.01, .02, .04], [.03, .04, .04]), ([0., .03, .02], [0., .04, .04]),
                             ([.5, .5, 1.], [1., 1., 1.])):
            result = ev.holm_bonferroni(dict(zip("abc", ps)))
            self.assertEqual([result[k]["adjusted_p"] for k in "abc"], expected)
            ordered = list(result.values())
            self.assertEqual([v["rank"] for v in ordered], [1, 2, 3])
            self.assertEqual(sorted(expected), [v["adjusted_p"] for v in ordered])
            for v in ordered:
                self.assertEqual(v["reject_at_alpha"], v["adjusted_p"] <= .05)
        with self.assertRaises(ValueError):
            ev.holm_bonferroni({"bad": math.nan})

    def test_pairing_bootstrap_and_seasons(self):
        base, vault = dataset()
        new = [dict(r, pred_emotion="joy", log_probs=logs(vault[r["sample_id"]]["gold_emotion"], .75)) for r in base]
        pair = ev.paired_episode_bootstrap(new[::-1], base, vault, iterations=100, seed=11)
        self.assertAlmostEqual(pair["delta_nll"]["point_estimate"], math.log(1.5))
        self.assertEqual(pair["delta_acc"]["point_estimate"], -.75)
        self.assertAlmostEqual(pair["delta_w_f1"]["point_estimate"], -.9)
        self.assertAlmostEqual(pair["delta_m_f1"]["point_estimate"], (.4-3)/7)
        self.assertAlmostEqual(pair["mean_kl_a_b"], .75*math.log(1.5)+.25*math.log(.5))
        self.assertEqual(pair["delta_nll"]["p_boot_le_zero"], 0.)
        self.assertEqual(pair["delta_nll"]["p_two_sided"], 0.)
        # An independent row-level calculation for each sampled intact episode.
        rng = ev.random.Random(11)
        draws = []
        for _ in range(100):
            sizes = rng.choices([(0, 1), (1, 2), (0, 1)], k=3)
            draws.append(sum(c for c, n in sizes) / sum(n for c, n in sizes)-1)
        self.assertEqual(pair["delta_acc"]["ci_95_high"], ev._summarize_bootstrap_samples(-.75, draws)["ci_95_high"])
        loo = ev.compute_leave_one_season_out(new, base, vault)
        self.assertEqual(len(loo), 9)
        self.assertEqual(loo["S02"]["delta_w_f1"], -1.)
        self.assertAlmostEqual(loo["S09"]["delta_w_f1"], -.9)
        self.assertAlmostEqual(loo["S01"]["delta_nll"], math.log(1.5))
        for bad in (base[:-1], base+[base[0]], [dict(base[0], episode_group="S09E01"), *base[1:]],
                    [dict(base[0], log_probs=None), *base[1:]]):
            with self.assertRaises(ValueError):
                ev.paired_episode_bootstrap(new, bad, vault, iterations=5)

    def test_interaction_and_proxy_metrics(self):
        base, vault = dataset()
        def cell(p):
            return [dict(r, log_probs=logs(vault[r["sample_id"]]["gold_emotion"], p)) for r in base]
        c10 = cell(.2)
        c10[0] = dict(c10[0], pred_emotion="anger", recalled_fast_records=[dict(record_id="z", keywords=["angry"])])
        c10[1] = dict(c10[1], recalled_fast_records=[])
        h = ev.compute_slow_card_interaction(cell(.4), cell(.5), c10, cell(.8), vault, iterations=50)
        for s, n in (("overall", 4), ("old_conflict_neutral", 1)):
            self.assertEqual(h[s]["count"], n)
            for key in ("point_estimate", "ci_95_low", "ci_95_high"):
                self.assertAlmostEqual(h[s]["h_slow"][key], math.log(4) - math.log(1.25))
        self.assertEqual(h["overall"]["cells"]["10"]["neutral_error_rate"]["point_estimate"], .5)
        self.assertEqual(h["old_conflict_neutral"]["cells"]["10"]["neutral_error_rate"]["point_estimate"], 1.)
        changed = cell(.5)
        changed[0] = dict(changed[0], log_probs=logs("neutral", .7), pred_emotion="anger")
        base[1] = dict(base[1], pred_emotion="sadness")
        changed[1] = dict(changed[1], log_probs=logs("neutral", .3))
        changed[2] = dict(changed[2], searched=False, query=None, recalled_fast_records=[])
        changed[3] = dict(changed[3], query={"keywords": ["different"]})
        for i in (0, 1):
            changed[i] = dict(changed[i], recalled_fast_records=[dict(record_id="y"), dict(record_id="z")])
        d = ev.compute_proxy_gap_and_churn_diagnostics(base, changed, vault)
        self.assertEqual((d["proxy_up_reader_down_rate"], d["proxy_down_reader_up_rate"], d["sign_agreement_rate"]),
                         (.25, .25, .5))
        self.assertEqual((d["same_query_count"], d["slot_retention_rate"], d["slot_dropout_rate"],
                          d["slot_entry_rate"], d["delta_search_rate"]), (2, .5, .5, .5, -.25))
        self.assertAlmostEqual(ev.compute_whole_bank_interaction(.3, {"s1": .2, "s2": .15})["interaction"], -.05)

    def test_query_transfer(self):
        rows, vault = dataset()
        oof = [dict(rows[0], sample_id="train", recalled_fast_records=[dict(record_id="x")]),
               dict(rows[1], sample_id="train2", searched=False, recalled_fast_records=[])]
        report = ev.build_confirmatory_report({"M4": rows, "M8_full": rows}, vault, split="dev", iterations=8,
                                               oof_query_rows=oof, oof_gains={"M8_full": {"delta_nll": .02}})
        transfer = report["query_transfer"]["M8_full"]
        self.assertEqual(transfer["oof"]["skip_rate"], .5)
        self.assertEqual(transfer["search_rate_change"], .5)
        self.assertEqual(transfer["slot_frequency_overlap"], .5)
        self.assertIsNone(transfer["paired_slot_jaccard"])
        self.assertEqual(transfer["oof_minus_deployment_gain"], {"delta_nll": .02})
        self.assertEqual(report["bank_ranking"]["ties"], 1)
        paired = ev.compute_query_transfer(rows, rows)
        self.assertEqual(paired["paired_slot_jaccard"], 1.)
        self.assertEqual(paired["paired_ids"], 4)

    def test_confirmatory_report(self):
        with self.assertRaisesRegex(PermissionError, ev.TEST_LOCK):
            ev.build_confirmatory_report({}, None, split="test")
        with patch.object(ev, "read_json", side_effect=AssertionError("opened file")), self.assertRaises(PermissionError):
            ev.main(["--mode", "score-report", "--split", "test"])
        base, vault = dataset()
        arms = {k: base for k in ("M8_full", "M1_indep", "M4", "M8_unseen", "M2", "M5", "M9", "A2_00",
                                  "A2_01", "A2_10", "A2_11", "A2_mismatched", "single_scene_x")}
        report = ev.build_confirmatory_report(arms, vault, split="dev", iterations=12)
        family = {"M8_full_vs_M1_indep", "M8_full_vs_M4", "M8_unseen_vs_M4"}
        for endpoint in ("delta_w_f1", "delta_nll"):
            self.assertEqual(set(report["holm"][endpoint]), family)
            self.assertTrue(all(v["adjusted_p"] == 1. for v in report["holm"][endpoint].values()))
        for k in ("M8_full_vs_M5", "M4_vs_M2", "M8_full_vs_M9", "A2_11_vs_A2_mismatched"):
            self.assertEqual(report["comparisons"][k]["analysis_tier"], "exploratory_ablation")
        arm = report["arms"]["M8_full"]
        self.assertEqual(arm["overall"]["weighted_f1"], 1.)
        self.assertEqual(len(arm["overall"]["confusion_matrix"]), 7)
        self.assertEqual(arm["overall"]["confusion_matrix"][0], [2, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(arm["overall"]["mean_nll"], math.log(2))
        self.assertEqual(arm["slices"]["neutral"]["count"], 2)
        self.assertEqual(arm["slices"]["exp014_negative"]["bootstrap"]["accuracy"]["ci_95_low"], 1.)
        self.assertEqual(report["whole_bank_interaction"]["delta_nll"]["interaction"], 0.)
        self.assertEqual(set(report["leave_one_season_out"]), set(report["comparisons"]))
        self.assertEqual(report["slow_card_interaction"]["A2"]["overall"]["h_slow"]["point_estimate"], 0.)
        reader_only = [dict(r, log_probs=None, pred_emotion=None) for r in base]
        partial = ev.build_confirmatory_report({"M8_full": reader_only, "M4": base}, vault, split="dev", iterations=6)
        self.assertEqual(partial["holm"]["delta_nll"], {})
        self.assertEqual(sum(partial["arms"]["M8_full"]["overall"]["invalid_by_gold"]), 4)

    def test_cli_one_time_unseal_synthetic(self):
        base, vault = dataset()
        with TemporaryDirectory() as tmp, patch.dict(ev.POPULATION, test=(4, 3)):
            root = Path(tmp)
            sealed = root / "sealed_vaults" / "test_gold_vault.json"
            ev.write_json(sealed, {s: dict(g, split="test") for s, g in vault.items()})
            pred = root / "preds_M4.jsonl"
            write_jsonl_atomic(pred, [dict(r, split="test", arm_name="M4") for r in base])
            args = ["--action", "report", "--split", "test", "--gold-vault", str(sealed),
                    "--pred-dir", tmp, "--iterations", "4", "--report-out", str(root / "report.json")]
            with self.assertRaises(PermissionError):
                ev.main(args)
            with self.assertRaisesRegex(ValueError, "Vault name"):
                ev.main([*args, "--split", "dev"])
            self.assertFalse(sealed.with_suffix(".opened.json").exists())
            ev.main([*args, "--unseal-test-gold"])
            self.assertEqual(ev.read_json(root / "report.json")["count"], 4)
            with patch.object(ev, "build_confirmatory_report", side_effect=AssertionError("rescoring")):
                ev.main([*args, "--unseal-test-gold"])
            with self.assertRaises(PermissionError):
                ev.main([*args, "--unseal-test-gold", "--seed", "1"])


if __name__ == "__main__":
    unittest.main()
