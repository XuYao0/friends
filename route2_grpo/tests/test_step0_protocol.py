import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import MappingProxyType
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_engine.db import load_exp014_flags
from memory_engine.schema import render_card_markdown
from route2_grpo.protocol import episode_manifest as ep


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = ep.load_composite_store()
        cls.targets = ep.load_train_targets(with_gold=True)
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.manifest = ep.build_and_save_protocol_manifest(cls.root)

    def test_store_layers_immutable_and_overlay_isolated(self):
        store = self.store
        self.assertIsNone(store.root)
        self.assertIsInstance(store._fast, MappingProxyType)
        self.assertIsInstance(store._cards, MappingProxyType)
        records, cards = store.fast_records, store.character_cards
        self.assertEqual((len(records), sum(r.skipped for r in records), len(cards)), (3552, 307, 199))
        self.assertLessEqual(max(len(render_card_markdown(c)) for c in cards), 1600)
        record = next(r for r in records if not r.skipped)
        with self.assertRaises(TypeError):
            store.save_fast_record(record)
        with self.assertRaises(TypeError):
            store.save_character_card(cards[0])
        record.what_happened = "replacement"
        overlay = store.with_replaced_fast_record(record.record_id, record)
        self.assertNotEqual(store._fast[record.record_id].what_happened, record.what_happened)
        self.assertEqual(overlay._fast[record.record_id].what_happened, "replacement")
        self.assertEqual(set(overlay._cards), set(store._cards))

    def test_current_scene_and_time_boundary(self):
        store = self.store
        self.assertEqual(store.visible_cards(1), [])
        self.assertTrue(all(c.season_end == 1 for c in store.visible_cards(2)))
        r = next(r for r in store.fast_records if not r.skipped and r.end_order > r.start_order)
        for order, scene in [(r.start_order, r.end_scene_pk), (r.end_order, -1),
                             (r.end_order + 1, r.end_scene_pk)]:
            self.assertNotIn(r.record_id, {v.record_id for v in store.visible_fast_records(order, scene)})
        self.assertIn(r.record_id, {v.record_id for v in store.visible_fast_records(r.end_order + 1, -1)})

    def test_gold_whitelist_and_held_out_folds(self):
        path = self.root / "train_gold_vault.json"
        vault = ep.GoldLabelVault.load(path)
        labels = ep.read_json(path)
        self.assertEqual(labels.keys(), ep.train_ids())
        folds = self.manifest["fold_of_sample"]
        for t in self.targets:
            self.assertEqual(t.evaluation_only["gold_emotion"], vault.get_gold(t.sample_id,
                                                                               exclude_fold=(folds[t.sample_id]+1)%3))
            with self.assertRaises(PermissionError):
                vault.get_gold(t.sample_id, exclude_fold=folds[t.sample_id])
        subsets = ep.read_json(ep.SCHEME_A_PATH)["subsets"]
        for sid in [*subsets["dev_all"], *subsets["test_all"], "unknown"]:
            with self.assertRaises(PermissionError):
                vault.get_gold(sid)
        labels[subsets["test_all"][0]] = labels[self.targets[0].sample_id]
        ep.write_json(self.root / "bad_vault.json", labels)
        with self.assertRaises(ValueError):
            ep.GoldLabelVault.load(self.root / "bad_vault.json")

    def test_all_writer_sources(self):
        guard = ep.WriterSourceGuard(self.store, ep.load_episode_split_map())
        self.assertEqual(len(guard.sources), 3552)
        for sid, (split, skip) in [*guard.sources.items(), ("unknown", ("unknown", False))]:
            for expected, check in [("train", guard.assert_train_writer_source),
                                    ("test", guard.assert_unseen_test_source)]:
                for allow in (False, True):
                    if split == expected and (allow or not skip):
                        check(sid, allow_skipped=allow)
                    else:
                        with self.assertRaises(PermissionError):
                            check(sid, allow_skipped=allow)
        self.assertEqual(set(self.manifest["writer_train_ids"]), {s for s, v in guard.sources.items()
                                                                 if v == ("train", False)})

    def test_folds_complete_balanced_and_deterministic(self):
        m = self.manifest
        rerun = ep.build_balanced_episode_folds(reversed(self.targets), ep.load_exp014_flags(ep.EXP014_DIR))
        self.assertEqual(rerun["fold_of_sample"], m["fold_of_sample"])
        self.assertEqual(set(m["fold_of_sample"]), ep.train_ids())
        for t in self.targets:
            self.assertEqual(m["fold_of_episode"][f"S{t.season:02d}E{t.episode:02d}"], m["fold_of_sample"][t.sample_id])
        self.assertEqual(m["fold_of_episode"]["S06E15"], m["fold_of_episode"]["S06E16"])
        folds = m["fold_summary"]
        self.assertEqual([f["episodes"] for f in folds], [43]*3)
        for f in folds:
            self.assertLess(abs(f["samples"] / (9638/3) - 1), .03)
            self.assertLess(abs(f["exp014_positive"] / (1438/3) - 1), .04)
        for emotion in ep.EMOTIONS:
            counts = [f["emotions"][emotion] for f in folds]
            self.assertLess(max(counts)/min(counts), 1.10)
        for season in folds[0]["season_episodes"]:
            counts = [f["season_episodes"][season] for f in folds]
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_manifest_hash_and_causal_inventory(self):
        m = ep.read_json(self.root / "protocol_manifest.json")
        checksum = m.pop("protocol_sha256")
        self.assertEqual(ep.digest(m), checksum)
        self.assertEqual(ep.file_hash(self.root / "train_gold_vault.json"), m["train_gold_vault_sha256"])
        self.assertEqual(m["causal_audit"]["verified_train_spans"], 9638)
        self.assertEqual(m["causal_audit"]["visible_cards_by_season"]["1"], 0)
        self.assertIn(str(ep.SLOW_023_DIR/"slow_index.json"), m["input_sha256"])

    def test_exp018_exact_difference_and_malformed_input(self):
        audit = ep.audit_exp018_queries()
        reused, skipped, missing = map(set, (audit["reused_queries"], audit["v1_skipped_ids"], audit["missing_ids"]))
        self.assertEqual((len(reused),len(skipped),len(missing)), (2238,638,6762))
        self.assertEqual(reused | skipped, set(ep.read_json(ep.SCHEME_A_PATH)["subsets"]["train_balanced_1to1"]))
        self.assertEqual(set(audit["pending_ids"]), ep.train_ids() - reused)
        self.assertEqual(len(skipped | missing), 7400)
        row = next(ep.jsonl_rows(ep.EXP018_TRAIN_PREDS))
        row.update(searched=True, search_calls=[])
        path = self.root / "bad018.jsonl"
        path.write_text(json.dumps(row) + "\n")
        with self.assertRaises(ValueError):
            ep.audit_exp018_queries(path)
