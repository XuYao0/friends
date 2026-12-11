"""Synthetic scene banks, queries and Reader. No model or real test data required."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from route2_grpo.history28.evaluation import compare_rewards, evaluate, report


class FakeReader:
    def __init__(self):
        self.calls = []

    def predict(self, rows, memories):
        result = []
        for row, cards in zip(rows, memories, strict=True):
            assert row.keys() == {"id", "episode", "order", "target", "context"}
            assert len(cards) <= 3 and all(c["order"] < row["order"] for c in cards)
            texts = tuple(c["text"] for c in cards)
            self.calls.append((row["id"], texts))
            changed = any("rewritten" in text for text in texts)
            probs = ([0.0, 1.0] if changed else [1.0, 0.0]) + [0.0] * 26
            result.append(dict(id=row["id"], pred="L1" if changed else "L0",
                               probs=probs, input_tokens=10 + 2 * len(cards)))
        return result


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.paths = self.out / "predictions"
        self.scenes = [dict(id=f"s{i}", order=i, episode="a" if i < 3 else "b", lines=["scene"])
                       for i in range(7)]
        self.rows = [dict(id=f"u{i}", order=i, episode=self.scenes[i]["episode"],
                          target="ticket", context=[]) for i in (0, 3, 5)]
        bank = {"s0": "beach", "s1": "ticket", "s2": "beach trip", "s3": "ticket sale",
                "s4": "beach house", "s5": "beach now", "s6": "beach later"}
        self.banks = {"sft": bank, "grpo": dict(bank, s1="SKIP", s2="beach rewritten")}
        self.queries = {}
        for stage, term, tokens in (("sft", "ticket", 7), ("grpo", "beach", 8)):
            query = dict(action="search_memory", people=[], keywords=[term])
            self.queries[stage] = {
                r["id"]: dict(query=query if r["order"] else {"action": "SKIP"},
                              valid=True, input_tokens=tokens)
                for r in self.rows
            }
        self.reader = FakeReader()

    def run_eval(self):
        with redirect_stdout(io.StringIO()):
            evaluate(out=self.out, test=self.rows, scenes=self.scenes, reader=self.reader,
                     banks=self.banks, queries=self.queries, batch=2)

    def read(self, name):
        path = self.paths / f"{name}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_factorial_conditions_causal_scopes_and_prompt_reuse(self):
        self.run_eval()  # There is no test-label file at generation time.
        self.assertEqual({p.stem for p in self.paths.glob("*.jsonl")},
                         {"A", "B", "C", "D", "Local", "Within-Episode"})
        self.assertEqual(self.read("A")[2]["retrieved"], ["s3", "s1"])
        self.assertEqual(self.read("C")[2]["retrieved"], ["s3"])
        for name in ("B", "D"):
            self.assertEqual(self.read(name)[2]["retrieved"], ["s4", "s2", "s0"])
        self.assertEqual(self.read("B")[2]["pred"], "L0")
        self.assertEqual(self.read("D")[2]["pred"], "L1")
        within = self.read("Within-Episode")
        self.assertEqual([r["retrieved"] for r in within], [[], [], ["s4"]])
        self.assertEqual(within[2]["query"], self.read("D")[2]["query"])
        for row in self.read("Local"):
            self.assertEqual(row["retrieved"], [])
            self.assertIsNone(row["query"])
            self.assertEqual(row["retriever_input_tokens"], 0)
        self.assertEqual(self.read("A")[0]["retriever_input_tokens"], 7)
        self.assertEqual(self.read("D")[0]["retriever_input_tokens"], 8)
        self.assertEqual(self.reader.calls[:2], [("u0", ()), ("u3", ())])
        self.assertEqual(self.reader.calls.count(("u0", ())), 1)
        self.assertEqual(len(set(self.reader.calls)), len(self.reader.calls))

    def test_report_on_saved_predictions_and_offline_writer_cost(self):
        self.run_eval()

        def save_rows(name, rows):
            (self.out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

        save_rows("test.jsonl", self.rows)
        save_rows("test_labels.jsonl", [dict(id=r["id"], sol="L1", sol_local="L0", gemini=None)
                                        for r in self.rows])
        (self.out / "labels.json").write_text(json.dumps([f"L{i}" for i in range(28)]))
        writer = {stage: dict(count=7, mean_input_tokens=22.5) for stage in self.banks}
        (self.out / "writer_tokens.json").write_text(json.dumps(writer))
        (self.out / "writer_grpo").mkdir()
        stats = dict(attempts=2, updates=1, zero_variance_groups=1)
        (self.out / "writer_grpo" / "updates.json").write_text(json.dumps(stats))
        result = report(self.out, self.out, draws=10)
        self.assertEqual(result, json.loads((self.out / "summary.json").read_text()))
        self.assertEqual(result["contrast_lambda"], 1.0)
        grouped = result["by_local_change"]
        self.assertEqual(set(grouped), {"changed"})
        self.assertEqual(set(grouped["changed"]["conditions"]), set(result["conditions"]))
        self.assertEqual(grouped["changed"]["comparisons"]["Local->D"]["corrected_ids"], ["u3", "u5"])
        self.assertEqual(set(result["comparisons"]), {
            "A->B", "C->D", "A->C", "B->D", "A->D",
            "Local->Within-Episode", "Within-Episode->D", "Local->D",
        })
        self.assertEqual(result["comparisons"]["B->D"]["corrected_ids"], ["u3", "u5"])
        self.assertEqual(result["comparisons"]["Local->D"]["net_correct"], 2)
        self.assertAlmostEqual(result["interaction"]["accuracy"]["estimate"], 2 / 3)
        self.assertEqual(result["writer_tokens"], writer)
        self.assertEqual(result["writer_training"], stats)
        tokens = result["conditions"]["D"]["mean_input_tokens"]
        self.assertEqual(tokens["reader"], 40 / 3)
        self.assertEqual(tokens["retriever"], 8)
        self.assertEqual(tokens["total"], 64 / 3)
        self.assertEqual(result["conditions"]["Local"]["mean_input_tokens"]["total"], 10)
        markdown = (self.out / "results.md").read_text()
        self.assertIn("Within-Episode → D", markdown)
        self.assertIn("D（Full-History）", markdown)
        self.assertIn("D − C − B + A", markdown)

    def test_compare_rewards_uses_saved_decisions_and_requires_shared_local(self):
        self.run_eval()
        plain = self.out / "plain"
        (plain / "predictions").mkdir(parents=True)
        dest = self.out / "comparison"

        def save_rows(path, rows):
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))

        save_rows(self.out / "test.jsonl", self.rows)
        votes = [dict(id=r["id"], sol="L1", sol_local=local, gemini=None)
                 for r, local in zip(self.rows, ("L1", "L0", "L1"))]
        save_rows(self.out / "test_labels.jsonl", votes)
        (self.out / "labels.json").write_text(json.dumps([f"L{i}" for i in range(28)]))
        plain_local = plain / "predictions" / "Local.jsonl"
        save_rows(plain_local, self.read("Local")[::-1])
        save_rows(plain / "predictions" / "D.jsonl", [dict(r, condition="D") for r in self.read("B")])
        result = compare_rewards(self.out, plain, self.out, dest)
        self.assertEqual(result, json.loads((dest / "reward_comparison.json").read_text()))
        self.assertIn("首选改变（1 句）", (dest / "reward_comparison.md").read_text())
        overall = result["overall"]["comparisons"]
        self.assertEqual(overall["plain->contrast"]["corrected_ids"], ["u3", "u5"])
        self.assertAlmostEqual(overall["plain->contrast"]["delta_accuracy"], 2 / 3)
        self.assertEqual(overall["Local->plain"]["net_correct"], 0)
        self.assertEqual(overall["Local->contrast"]["net_correct"], 2)
        self.assertEqual(result["by_local_change"]["changed"]["comparisons"]
                         ["plain->contrast"]["corrected_ids"], ["u3"])
        save_rows(plain_local, [dict(r, condition="Local") for r in self.read("D")])
        with self.assertRaisesRegex(ValueError, "Local predictions differ"):
            compare_rewards(self.out, plain, self.out, dest)

    def test_resume_uneven_prefixes_and_reject_mismatched_id(self):
        self.run_eval()
        self.reader.calls.clear()
        self.run_eval()
        self.assertEqual(self.reader.calls, [])
        a, b = self.paths / "A.jsonl", self.paths / "D.jsonl"
        orig_a, orig_b = a.read_bytes(), b.read_bytes()
        a.write_bytes(orig_a.splitlines()[0] + b'\n{"id": "u')
        b.write_bytes(b"\n".join(orig_b.splitlines()[:2]))  # Valid row, no final newline.
        self.run_eval()
        self.assertEqual(sorted(uid for uid, _ in self.reader.calls), ["u3", "u5", "u5"])
        self.assertEqual((a.read_bytes(), b.read_bytes()), (orig_a, orig_b))
        local = self.paths / "Local.jsonl"
        saved = local.read_bytes()
        local.write_bytes(saved.splitlines()[0] + b"\n")
        self.reader.calls.clear()
        self.run_eval()
        self.assertEqual(self.reader.calls[:2], [("u0", ()), ("u3", ())])
        self.assertEqual(local.read_bytes(), saved)
        a.write_bytes(orig_a.replace(b"u0", b"u9", 1))
        with self.assertRaisesRegex(ValueError, "unexpected prediction ID"):
            self.run_eval()


if __name__ == "__main__":
    unittest.main()
