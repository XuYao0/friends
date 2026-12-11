"""Synthetic training-like scenes only. No model weights or annotated data needed."""
import io
import json
import tempfile
import unittest
import weakref
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from route2_grpo.history28.evaluation import evaluate, report
from route2_grpo.history28.retrieval import fixed_query


class FakeReader:
    def __init__(self, stage, counts):
        self.stage, self.counts = stage, counts

    def queries(self, rows):
        self.counts[self.stage] += len(rows)
        return [("ticket beach" if row["order"] else "", object()) for row in rows]

    def predict(self, rows, index, mode, think, *, queries=None):
        assert think == (self.stage not in ("d0", "d1"))
        assert (queries is not None) == (mode == "query")
        result = []
        for i, row in enumerate(rows):
            assert row.keys() == {"id", "episode", "order", "target", "context"}
            q = queries[i][0] if mode == "query" else fixed_query(row) if mode == "fixed" else ""
            cards = index.random(row) if mode == "random" else index.search(row, q)
            assert len(cards) <= 3 and all(c["order"] < row["order"] for c in cards)
            result.append(dict(id=row["id"], pred="L0", probs=[1.0] + [0.0] * 27, query=q,
                               retrieved=[c["id"] for c in cards],
                               memory_chars=sum(len(c["text"]) for c in cards),
                               reason_tokens=2 if think else 0, forced_close=think and not cards))
        return result


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.paths = self.out / "predictions"
        self.scenes = [dict(id=f"s{i}", order=i, episode="a" if i < 4 else "b",
                            lines=[f"ticket beach {i}" if i < 4 else f"ticket {i}"])
                       for i in range(9)]
        self.rows = [dict(id=f"u{i}", order=i, episode=self.scenes[i]["episode"],
                          target="ticket", context=[]) for i in (0, 4, 7)]
        self.warm = {s["id"]: 0 for s in self.scenes}
        self.loaded, self.queries, self.live = [], Counter(), weakref.WeakSet()

    def load_reader(self, stage):
        self.assertEqual(len(self.live), 0)
        self.loaded.append(stage)
        reader = FakeReader(stage, self.queries)
        self.live.add(reader)
        return reader

    def run_eval(self):
        with redirect_stdout(io.StringIO()):
            evaluate(out=self.out, test=self.rows, scenes=self.scenes, load_reader=self.load_reader,
                     writer_choices={"warm": self.warm, "rl": dict(self.warm, s3=-1)}, batch=2)

    def read(self, name):
        path = self.paths / f"{name}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_causal_scopes_query_reuse_and_separate_scoring(self):
        self.run_eval()  # No test-label file exists at inference time.
        self.assertEqual(self.loaded, ["d0", "d1", "t0", "t1", "q0", "reason_only", "q1"])
        self.assertEqual(self.queries, {"q0": 3, "reason_only": 3, "q1": 3})
        self.assertEqual(len(list(self.paths.glob("*.jsonl"))), 20)
        for name in ("q1", "t1_cross", "q1_cross", "writer_warm"):
            self.assertEqual(self.read(name)[2]["retrieved"], ["s3", "s2", "s1"])
        for name in ("t1", "t1_same", "q1_fixed", "q1_same", "writer_rl_same"):
            self.assertEqual(self.read(name)[2]["retrieved"], ["s6", "s5", "s4"])
        self.assertEqual(self.read("writer_rl")[2]["retrieved"], ["s2", "s1", "s0"])
        self.assertEqual(self.read("writer_rl_none"), self.read("q1_none"))
        self.assertEqual(self.read("q1_same")[1]["retrieved_count"], 0)
        self.assertEqual(self.read("q1_random")[2]["retrieved_count"], 3)

        def save_rows(name, rows):
            (self.out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

        save_rows("test.jsonl", self.rows)
        save_rows("test_labels.jsonl", [dict(id=r["id"], sol="L0", sol_local="L0", gemini=None)
                                        for r in self.rows])
        (self.out / "labels.json").write_text(json.dumps([f"L{i}" for i in range(28)]))
        result = report(self.out, self.out, draws=10)
        self.assertEqual(result, json.loads((self.out / "summary.json").read_text()))
        self.assertEqual(len(result["comparisons"]), 18)
        self.assertEqual(result["label_sensitivity"]["changed"], 0)
        self.assertEqual(result["comparisons"]["q1->writer_rl"]["bootstrap"]["episodes"], 2)
        d = result["conditions"]["q1"]["diagnostics"]
        self.assertEqual(d["mean_retrieved"], 2)
        self.assertEqual(d["zero_hit_rate"], 1 / 3)
        self.assertEqual(d["cross_episode_hit_share"], 1)
        self.assertEqual(d["forced_close_rate"], 1 / 3)
        self.assertIsNone(result["conditions"]["d0"]["diagnostics"]["forced_close_rate"])
        self.assertIn("writer_rl_same → writer_rl", (self.out / "results.md").read_text())

    def test_resume_uneven_prefixes_and_reject_mismatched_id(self):
        self.run_eval()
        self.loaded.clear()
        self.queries.clear()
        self.run_eval()
        self.assertEqual(self.loaded, [])
        a, b = self.paths / "q1.jsonl", self.paths / "writer_rl.jsonl"
        orig_a, orig_b = a.read_bytes(), b.read_bytes()
        a.write_bytes(orig_a.splitlines()[0] + b'\n{"id": "u')
        b.write_bytes(b"\n".join(orig_b.splitlines()[:2]))  # complete row, no final newline
        self.run_eval()
        self.assertEqual(self.loaded, ["q1"])
        self.assertEqual(self.queries, {"q1": 2})
        self.assertEqual((a.read_bytes(), b.read_bytes()), (orig_a, orig_b))
        a.write_bytes(orig_a.replace(b"u0", b"u9", 1))
        with self.assertRaisesRegex(ValueError, "unexpected prediction ID"):
            self.run_eval()


if __name__ == "__main__":
    unittest.main()
