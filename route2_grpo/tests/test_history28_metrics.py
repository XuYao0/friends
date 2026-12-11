import json
import math
import tempfile
import unittest
from pathlib import Path

from route2_grpo.history28.metrics import by_local_change, compare, interaction, score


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

    def test_hard_scores_by_uid_and_gemini_abstentions(self):
        report = score(self.data, self.predictions[::-1])
        sol = report["sol"]
        self.assertEqual(sol["hits"], 2)
        self.assertEqual(sol["accuracy"], 0.5)
        self.assertAlmostEqual(sol["weighted_f1"], 7 / 12)
        self.assertAlmostEqual(sol["macro_f1"], (2 / 3 + 1 / 2) / 28)
        self.assertEqual(report["gemini"]["n"], 3)
        self.assertEqual(report["gemini"]["accuracy"], 1.0)
        self.assertEqual(report["gemini"]["weighted_f1"], 1.0)
        self.assertAlmostEqual(report["gemini"]["macro_f1"], 3 / 28)
        self.assertEqual(report["either_primary_hits"], 4)
        self.assertEqual(report["either_primary_accuracy"], 1.0)
        self.assertEqual(score(self.data, self.baseline)["either_primary_hits"], 2)

    def test_no_valid_gemini_vote(self):
        self.write("test_labels", [dict(row, gemini=None) for row in self.gold])
        report = score(self.data, self.predictions)
        self.assertEqual(report["gemini"]["n"], 0)
        self.assertIsNone(report["gemini"]["accuracy"])
        self.assertIsNone(report["gemini"]["weighted_f1"])
        self.assertIsNone(report["gemini"]["macro_f1"])
        self.assertEqual(report["either_primary_accuracy"], report["sol"]["accuracy"])
        json.dumps(report, allow_nan=False)

    def test_local_vote_defines_groups_but_history_defines_correctness(self):
        votes = [dict(row, sol_local=label) for row, label in zip(self.gold, ("b", "a", None, "abstain"))]
        self.write("test_labels", votes[::-1])
        arms = {"Local": self.baseline[::-1], "D": self.predictions}
        groups = by_local_change(self.data, arms)
        self.assertEqual({k: g["n"] for k, g in groups.items()}, {"changed": 1, "unchanged": 1, "missing": 2})
        self.assertEqual(groups["changed"]["conditions"]["D"]["accuracy"], 1.0)
        self.assertAlmostEqual(groups["changed"]["conditions"]["D"]["macro_f1"], 1 / 28)
        self.assertEqual(groups["changed"]["comparisons"]["Local->D"]["corrected_ids"], ["u1"])
        self.assertEqual(groups["unchanged"]["comparisons"]["Local->D"]["regressed_ids"], ["u2"])
        missing = groups["missing"]["comparisons"]["Local->D"]
        self.assertEqual((missing["corrected"], missing["regressed"], missing["net_correct"]), (1, 1, 0))
        self.write("test_labels", self.gold)
        self.assertEqual(set(by_local_change(self.data, arms)), {"missing"})
        self.write("test_labels", [dict(v, sol_local="invalid") for v in self.gold])
        with self.assertRaisesRegex(ValueError, "sol_local"):
            by_local_change(self.data, arms)

    def test_pairing_in_test_order_and_whole_episode_intervals(self):
        report = compare(self.data, self.baseline[::-1], self.predictions[::-1], draws=500)
        self.assertEqual(report["corrected_ids"], ["u1", "u3"])
        self.assertEqual(report["regressed_ids"], ["u2", "u4"])
        self.assertEqual((report["corrected"], report["regressed"], report["net_correct"]), (2, 2, 0))
        self.assertEqual([r["id"] for r in report["changes"]], ["u1", "u2", "u3", "u4"])
        self.assertEqual(report["changes"][0], dict(id="u1", sol="a", before="b", after="a",
                                                     change="corrected"))
        self.assertEqual(report["changes"][3], dict(id="u4", sol="b", before="b", after="c",
                                                     change="regressed"))
        self.assertEqual(report["delta_accuracy"]["estimate"], 0)
        self.assertAlmostEqual(report["delta_weighted_f1"]["estimate"], 1 / 12)
        self.assertAlmostEqual(report["delta_macro_f1"]["estimate"], 1 / 168)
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
        arms = dict(A=self.baseline, B=self.predictions,
                    C=self.baseline[::-1], D=self.predictions[::-1])
        report = interaction(self.data, arms, draws=500)
        for metric in ("accuracy", "weighted_f1", "macro_f1"):
            self.assertEqual(report[metric], {"estimate": 0, "ci_95": [0, 0]})
        arms["B"] = self.baseline
        report = interaction(self.data, arms, draws=500)
        self.assertAlmostEqual(report["weighted_f1"]["estimate"], 1 / 12)
        arms["B"], arms["D"] = arms["D"], arms["B"]
        report = interaction(self.data, arms, draws=500)
        self.assertAlmostEqual(report["weighted_f1"]["estimate"], -1 / 12)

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
