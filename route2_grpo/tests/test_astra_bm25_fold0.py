"""Coverage for the matched-scene controls and deduplicated prediction path."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from route2_grpo.evaluation import astra_bm25_fold0 as run

try:
    import torch
except ImportError:
    torch = None


class MatchedScenesTest(unittest.TestCase):
    def test_slot_matching_is_unique_nearest_and_deterministic(self):
        lengths = {"r1": 21, "r2": 21, "exact": 21, "close": 22, "far": 30}
        args = (lengths, ["close", "exact", "far"], ["r1", "r2"], "example")
        self.assertEqual(run.match_controls(*args), ["exact", "close"])
        self.assertEqual(run.match_controls(*args), run.match_controls(*args))
        with self.assertRaises(ValueError):
            run.match_controls(lengths, ["exact"], ["r1", "r2"], "example")

    @unittest.skipUnless(torch is not None, "Forward-path check uses torch on CPU")
    def test_forward_to_published_predictions_with_a_mismatched_probe(self):
        class Tokenizer:
            pad_token_id = 0

            @staticmethod
            def encode(text, **kw):
                return [int(text)]

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rows_seen = 0

            def forward(self, input_ids, attention_mask):
                self.rows_seen += len(input_ids)
                logits = torch.nn.functional.one_hot(input_ids[:, 0], num_classes=7).float() * 2
                return {"logits": logits, "log_probs": logits.log_softmax(dim=-1)}

        def prompt(i):
            text = str(i)
            return {"text": text, "input_sha256": run.compute_input_sha256(text),
                    "tokens_sha256": run.digest([i]), "token_len": 1}

        model = Model().eval()
        inputs = [prompt(0), prompt(1), prompt(2)]
        addresses = [p["input_sha256"] for p in inputs]
        rows = []
        for i in range(16):
            hit = i % 2
            rows.append({
                "sample_id": f"id{i}", "episode_group": f"S01E{i%2+1:02d}", "season": 1, "episode": i%2+1,
                "fold": 0, "gold_emotion": "joy", "bm25_count": hit, "control_count": hit,
                "inputs": dict(zip(run.ARMS, addresses if hit else [addresses[0]] * 3)),
                "original_probe": {"input_sha256": addresses[0], "pred_emotion": "joy" if i == 7 else "neutral",
                                   "logits": [2., 0., 0., 0., 0., 0., 0.]},
            })
        with TemporaryDirectory() as tmp:
            prepared, scored = Path(tmp) / "prepared", Path(tmp) / "scored"
            prepared.mkdir()
            scored.mkdir()
            run.write_jsonl_atomic(prepared / "inputs.jsonl", inputs)
            run.write_jsonl_atomic(prepared / "evidence.jsonl", rows)
            run.write_json(prepared / "preparation.json", {"synthetic": True})
            with patch.object(run, "load_lora_scorer", return_value=(model, Tokenizer(), {})) as loader:
                passed = run.evaluate(prepared, scored, "test-checkpoint", "test-model", 2, "protocol", device="cpu")
            self.assertFalse(passed)
            self.assertEqual(model.rows_seen, 3)
            self.assertEqual(loader.call_args.kwargs["expected_template_version"], "route2_scorer_v2_memfirst")
            self.assertEqual(loader.call_args.kwargs["expected_fold"], 0)
            self.assertEqual(len(list(run.iter_jsonl(scored / "predictions_B.jsonl"))), 16)
            probes = run.read_json(scored / "original_probes.json")
            self.assertEqual([p["sample_id"] for p in probes if not p["same_prediction"]], ["id7"])
            self.assertFalse(run.read_json(scored / "run.json")["original_probe_predictions_agree"])
            comparison = run.read_json(scored / "comparison.json")
            self.assertEqual(comparison["bm25_hits"]["B_minus_A"]["rescued_count"], 8)
            self.assertEqual(comparison["all"]["B_minus_C"]["rescued_count"], 8)


if __name__ == "__main__":
    unittest.main()
