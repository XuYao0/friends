import unittest

from route2_grpo.evaluation.astra_bm25_metrics import summarize


class BM25ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(sample_id=sid, episode_group=episode, gold_emotion=gold,
                 bm25_count=hit, control_count=control)
            for sid, episode, gold, hit, control in [
                ("a", "S01E01", "joy", 5, 5), ("b", "S01E01", "neutral", 2, 1),
                ("c", "S01E02", "neutral", 0, 0), ("d", "S01E02", "joy", 1, 1),
            ]
        ]
        labels = {"A": ["neutral", "neutral", "neutral", "joy"],
                  "B": ["joy", "joy", "neutral", "joy"],
                  "C": ["neutral", None, "neutral", "neutral"]}
        self.predictions = {
            arm: [dict(row, pred_emotion=label, gold_log_prob=-0.5)
                  for row, label in zip(reversed(self.rows), reversed(sequence), strict=True) if label]
            for arm, sequence in labels.items()
        }

    def test_deltas_align_by_id_and_use_only_matched_controls(self):
        all_rows = summarize(self.rows, self.predictions, bootstrap=100)["all"]
        self.assertEqual(all_rows["count"], 4)
        self.assertEqual(all_rows["unmatched_control_ids"], ["b"])
        ba = all_rows["B_minus_A"]
        self.assertEqual(ba["rescued_ids"], ["a"])
        self.assertEqual(ba["regressed_ids"], ["b"])
        self.assertEqual(ba["metrics"]["B"]["confusion_matrix"]["matrix"][0][0], 1)
        bc = all_rows["B_minus_C"]
        self.assertEqual(bc["count"], 3)
        self.assertAlmostEqual(bc["metrics"]["B"]["accuracy"], 1.)
        self.assertEqual(bc["paired_bootstrap"]["num_episode_groups"], 2)
        self.assertAlmostEqual(bc["paired_bootstrap"]["deltas_a_minus_b"]["accuracy"]["point_estimate"], 2/3)
        hits = summarize(self.rows, self.predictions, bootstrap=100)["bm25_hits"]
        self.assertEqual(hits["count"], 3)
        self.assertEqual(hits["B_minus_C"]["rescued_ids"], ["a", "d"])

    def test_missing_mismatched_and_duplicate_predictions_rejected(self):
        for replacement, msg in [
            (self.predictions["C"][1:], "IDs differ"),
            (self.predictions["C"] + self.predictions["C"][:1], "Duplicate prediction ID"),
            ([dict(p, episode_group="S99E99") for p in self.predictions["C"]], "metadata"),
        ]:
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                summarize(self.rows, {**self.predictions, "C": replacement}, bootstrap=1)

    def test_no_hits_produces_explicit_empty_subset(self):
        row = self.rows[2]
        preds = {arm: [p for p in seq if p["sample_id"] == "c"] for arm, seq in self.predictions.items()}
        hits = summarize([row], preds, bootstrap=1)["bm25_hits"]
        self.assertEqual(hits["count"], 0)
        self.assertIsNone(hits["B_minus_A"]["paired_bootstrap"])
