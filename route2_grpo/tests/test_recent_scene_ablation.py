import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from memory_engine.schema import CharacterCard, FastMemoryRecord
from route2_grpo.models.scorer import build_scorer_messages
from route2_grpo.training.export_dialog_scorer_data import write_jsonl_atomic
from route2_grpo.training.recent_scene_ablation import ARMS, FixedHistory, compare


def scene(n, *, skipped=False):
    return FastMemoryRecord(
        record_id=f"scene_{n}", season=6, episode=15, file_id=134,
        start_scene_pk=n, end_scene_pk=n, start_scene_id=n, end_scene_id=n,
        start_order=n * 10, end_order=n * 10 + 9, present=["Alex"], mentioned=[],
        keywords=[], status="resolved", what_happened=f"scene text {n}",
        emotion_relation=["scene evidence"], skipped=skipped,
    )


def card(season):
    return CharacterCard(character="Alex", aliases=["Al"], season_end=season,
                         traits_habits=["card evidence"], relationships=[], recent_arcs=[],
                         card_id=f"card_{season}")


def target(n, episode=16, speaker="AL"):
    return {"sample_id": str(n), "scene_pk": n, "target_order": n * 10 + 1,
            "season": 6, "episode": episode, "fold": 0,
            "local_dialogue": [{"speaker": "Sam", "text": "earlier line"}],
            "target": {"speaker": speaker, "text": "last line"}}


class TestFixedHistory(unittest.TestCase):
    def setUp(self):
        self.h = FixedHistory(SimpleNamespace(
            fast_records=[scene(n, skipped=n == 22) for n in (17, 20, 21, 22, 24, 25)],
            character_cards=[card(s) for s in (2, 4, 6, 7)],
        ))

    def test_recent_slots_follow_episode_time(self):
        self.assertEqual(self.h.evidence(target(20))["scene_ids"], [])
        self.assertEqual(self.h.evidence(target(25))["scene_ids"], ["scene_21", "scene_24"])
        mismatched = self.h.evidence(target(24, episode=15))
        self.assertTrue(mismatched["episode_mismatch"])
        self.assertEqual(mismatched["scene_ids"], [])
        self.assertEqual(self.h.evidence(target(24))["card_id"], "card_4")
        self.assertIsNone(self.h.evidence(target(24, speaker="guest"))["card_id"])

    def test_only_the_requested_material_is_removed(self):
        row = target(25)
        evidence = self.h.evidence(row)
        for arm in ARMS:
            sample = self.h.model_row(row, evidence, arm, "test-protocol")
            user = build_scorer_messages(sample["local_dialogue"], sample["target"],
                                         tool_output=sample["tool_output"],
                                         prompt_layout="memory_first")[-1]["content"]
            self.assertEqual("earlier line" in user, arm != "no_local_dialogue")
            self.assertEqual("card evidence" in user, arm != "no_character_card")
            self.assertEqual("scene text 21" in user, arm != "no_recent_scenes")
            self.assertTrue(user.endswith('"last line"}}'))
            self.assertEqual(sample["sample_id"], row["sample_id"])

    def test_compare_pairs_by_id_and_detects_missing_predictions(self):
        gold = {"a": "neutral", "b": "joy"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for arm in ARMS:
                rows = [{"sample_id": sid, "fold": 0, "gold_emotion": label,
                         "pred_emotion": label if arm == "full" else "neutral",
                         "gold_log_prob": -0.8, "input_sha256": sid if sid == "a" else arm} for sid, label in gold.items()]
                write_jsonl_atomic(root / arm / "oof_preds_fold0.jsonl",
                                   rows if arm == "full" else reversed(rows))
            report = compare(root, gold)
            paired = report["paired_comparisons"]["no_character_card"]
            self.assertEqual(paired["full_only_correct"], 1)
            self.assertEqual(paired["ablated_only_correct"], 0)
            self.assertEqual(paired["changed_inputs"]["count"], 1)
            self.assertEqual(paired["full_minus_ablated"]["accuracy"], 0.5)
            write_jsonl_atomic(root / "full" / "oof_preds_fold0.jsonl", rows[:1])
            with self.assertRaisesRegex(ValueError, "held-out targets differ"):
                compare(root, gold)
