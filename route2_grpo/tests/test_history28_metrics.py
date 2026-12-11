import json
import math
import tempfile
import unittest
from pathlib import Path

from route2_grpo.history28.metrics import compare, interaction, label_sensitivity, score


class HistoryMetricsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        self.labels = ["a", "b", "c"] + [f"other_{i}" for i in range(25)]
        (self.data / "labels.json").write_text(json.dumps(self.labels))
        self.test = [
            {"id": uid, "episode": "E1" if uid != "u4" else "E2"}
            for uid in ("u1", "u2", "u3", "u4")
        ]
        self.gold = [
            {"id": "u1", "sol": "a", "gemini": "a"},
            {"id": "u2", "sol": "a", "gemini": "b"},
            {"id": "u3", "sol": "b", "gemini": None},
            {"id": "u4", "sol": "b", "gemini": "c"},
        ]
        self.write("test", self.test)
        self.write("test_labels", self.gold[::-1])
        self.baseline = [{"id": row["id"], "pred": p} for row, p in zip(self.test, "baab")]
        self.predictions = [{"id": row["id"], "pred": p} for row, p in zip(self.test, "abbc")]

    def write(self, name, rows):
        (self.data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_hard_scores_by_uid_and_per_item_vote_weights(self):
        report = score(self.data, self.predictions[::-1])
        sol = report["sol"]
        self.assertEqual(sol["hits"], 2)
        self.assertEqual(sol["accuracy"], 0.5)
        self.assertAlmostEqual(sol["weighted_f1"], 7 / 12)
        self.assertAlmostEqual(sol["macro_f1"], (2 / 3 + 1 / 2) / 28)
        self.assertEqual(sol["classes_present"], 2)
        self.assertEqual(sol["classes_predicted"], 3)
        self.assertEqual(sol["per_class"]["a"], {
            "support": 2, "predicted": 1, "precision": 1.0, "recall": 0.5, "f1": 2 / 3,
        })
        self.assertEqual(sol["per_class"]["other_0"]["f1"], 0.0)
        self.assertEqual(report["gemini"]["n"], 3)
        self.assertEqual(report["gemini"]["accuracy"], 1.0)
        self.assertEqual(report["either_primary_accuracy"], 1.0)
        self.assertEqual(report["average_vote_hit_rate"], 0.75)
        self.assertIsNone(report["probability_scores"])

    def test_brier_and_log_score_for_hard_and_split_votes(self):
        probabilities = [[1, 0, 0], [0.25, 0.75, 0], [0, 1, 0], [0, 0, 1]]
        rows = [dict(row, probs=p + [0] * 25) for row, p in zip(self.predictions, probabilities)]
        report = score(self.data, rows[::-1])
        json.dumps(report, allow_nan=False)
        scores = report["probability_scores"]
        self.assertAlmostEqual(scores["sol"]["brier"], (1.125 + 2) / 4)
        self.assertAlmostEqual(scores["sol"]["log_score"], (math.log(0.25) + math.log(1e-15)) / 4)
        self.assertAlmostEqual(scores["votes"]["brier"], (0.125 + 0.5) / 4)
        self.assertAlmostEqual(scores["votes"]["log_score"], math.log(0.25 * 0.75 * 1e-15) / 8)

    def test_no_valid_gemini_vote(self):
        self.write("test_labels", [dict(row, gemini=None) for row in self.gold])
        report = score(self.data, self.predictions)
        self.assertEqual(report["gemini"]["n"], 0)
        self.assertIsNone(report["gemini"]["accuracy"])
        self.assertEqual(report["average_vote_hit_rate"], report["sol"]["accuracy"])
        self.assertEqual(report["either_primary_accuracy"], report["sol"]["accuracy"])

    def test_pairing_in_test_order_and_whole_episode_intervals(self):
        report = compare(self.data, self.baseline[::-1], self.predictions[::-1], draws=500)
        self.assertEqual(report["corrected_ids"], ["u1", "u3"])
        self.assertEqual(report["regressed_ids"], ["u2", "u4"])
        self.assertEqual(report["by_emotion"]["b"], {"support": 2, "corrected": 1, "regressed": 1})
        self.assertEqual(report["delta_accuracy"]["estimate"], 0)
        self.assertAlmostEqual(report["delta_weighted_f1"]["estimate"], 1 / 12)
        # Both E1 draws give +1/3, both E2 draws give -1. Mixed draws use all 4 rows.
        for metric in ("delta_accuracy", "delta_weighted_f1"):
            low, high = report[metric]["ci_95"]
            self.assertEqual(low, -1)
            self.assertAlmostEqual(high, 1 / 3)
        self.assertEqual(report, compare(self.data, self.baseline, self.predictions, draws=500))
        same = compare(self.data, self.predictions, self.predictions[::-1], draws=20)
        self.assertEqual(same["delta_weighted_f1"]["ci_95"], [0, 0])
        self.assertEqual(same["corrected_ids"], [])

    def test_interaction_uses_the_same_resampled_episodes(self):
        arms = dict(d0=self.baseline, d1=self.baseline[::-1],
                    t0=self.predictions, t1=self.predictions[::-1])
        report = interaction(self.data, arms, draws=500)
        for metric in ("accuracy", "weighted_f1"):
            self.assertEqual(report[metric], {"estimate": 0, "ci_95": [0, 0]})
        arms["t0"] = self.baseline
        report = interaction(self.data, arms, draws=500)
        self.assertAlmostEqual(report["weighted_f1"]["estimate"], 1 / 12)

    def test_rescore_under_both_references_without_changing_predictions(self):
        self.write("test_labels", [dict(r, sol_local=p["pred"])
                                   for r, p in zip(self.gold, self.baseline)])
        arms = dict(d0=self.baseline, t0=self.predictions, d1=self.baseline, t1=self.baseline)
        result = label_sensitivity(self.data, arms, draws=40)
        self.assertEqual(result["changed"], 2)
        self.assertEqual(result["predictions_on_changed"]["t0"],
                         dict(history=2, local=0, neither=0))
        self.assertEqual(result["reasoning_effect"]["d0->t0"]["accuracy"]["difference"]["estimate"], 1)
        self.assertEqual(result["reasoning_effect"]["d1->t1"]["weighted_f1"]["difference"]["ci_95"], [0, 0])

    def test_invalid_or_incomplete_rows(self):
        first, *rest = self.predictions
        for invalid in (
            rest, [first, first, *rest], [dict(first, id="unknown"), *rest],
            [dict(first, pred="unknown"), *rest], [dict(first, probs=[1] + [0] * 27), *rest],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                score(self.data, invalid)
        for probs in ([1], [0] * 28, [-1, 2] + [0] * 26, [math.nan] * 28, ["1"] + [0] * 27):
            with self.subTest(probs=probs), self.assertRaises(ValueError):
                compare(self.data, self.baseline, [dict(r, probs=probs) for r in self.predictions])
        self.write("test_labels", self.gold[1:])
        with self.assertRaises(ValueError):
            score(self.data, self.predictions)
        self.write("test_labels", [dict(row, sol=None) for row in self.gold])
        with self.assertRaises(ValueError):
            score(self.data, self.predictions)


if __name__ == "__main__":
    unittest.main()
