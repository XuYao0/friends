"""063/102 GRPO. Exercise refill, sample weights and recovery without a GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from route2_grpo import retriever_dynamic as dynamic
from route2_grpo.history28.preflight import save, rows


def action(word):
    return dict(query=word, valid=word is not None, input_tokens=1, output_tokens=1)


class DynamicTest(unittest.TestCase):
    def setUp(self):
        self.items = [dict(id=str(i), episode="S01E01", context=["Hi"], target="Ada: Hi.") for i in range(9)]
        ballot = dict(primary="joy", secondary=[])
        votes = {r["id"]: dict(history=dict(sol=ballot, gemini=ballot), sources=[]) for r in self.items}
        def retrieve(row, query):
            return [], [] if query != "card" else [dict(id="a", season_end=0, text="Ada likes music.")]
        self.corpus = SimpleNamespace(train=self.items, votes=votes, labels=["joy", "sadness"],
                                      search=SimpleNamespace(retrieve=retrieve))
        self.calls = []

    def batch(self, inputs):
        self.calls.extend(inputs)
        return [dict(id=uid, receipt=text, pred=int("background:" not in text),
                     probs=[0.9, 0.1] if "background:" in text else [0.1, 0.9])
                for uid, text in inputs]

    def sample(self, chunk):
        records = []
        for r in chunk:
            words = {"0": ["x", "x", "y", "y"], "1": [None, None, "x", None]}.get(
                r["id"], ["x", "card", "card", None])
            records.extend(action(word) for word in words)
        return [SimpleNamespace(response=[0])] * len(records), records

    def test_screen_refill_and_weights(self):
        _, groups, audit = dynamic.collect(self.items, 0, 4, self.sample, dynamic.Feedback(self.corpus, self))
        self.assertEqual([d["id"] for d in audit], list("012345"))
        self.assertEqual([d.get("skipped") for d in audit[:2]], ["identical", "insufficient"])
        self.assertEqual({k for k, _ in self.calls}, set("2345"))
        active, log = dynamic.credit(groups, audit, 1)
        self.assertEqual(len(log), 24)
        self.assertEqual(len(active), 12)
        self.assertAlmostEqual(sum(w for _, _, w in active), 1)
        self.assertTrue(all(i >= 8 and i % 4 != 3 for i, _, _ in active))
        _, _, tail = dynamic.collect(self.items, 6, 4, self.sample, dynamic.Feedback(self.corpus, self))
        self.assertEqual(len(tail), 3)

    def test_resume_and_cap(self):
        self.run_with_resume(None)

    def test_same_order_after_resume(self):
        self.run_with_resume(self.items[::-1])

    def run_with_resume(self, order):
        import torch
        from route2_grpo.emotion_memory import actors, optimize
        def make(*args, **kwargs):
            model = torch.nn.Module()
            model.lora_weight = torch.nn.Parameter(torch.tensor(0.5))
            model.save_pretrained = lambda *a, **kw: None
            return model

        def gen(model, tok, role, prompts, *args, **kwargs):
            return self.sample(prompts[::4])

        def backward(model, *args, **kwargs):
            model.lora_weight.backward()
            return 0.5

        with TemporaryDirectory() as tmp, patch.object(actors, "generate_rows", gen), \
                patch.object(actors, "prompt", lambda tok, role, r: r), \
                patch.object(optimize, "_backward", backward), \
                patch.object(torch.cuda, "get_rng_state", torch.get_rng_state), \
                patch.object(torch.cuda, "set_rng_state", torch.set_rng_state):
            root = Path(tmp)
            for name in dynamic.EXTRA.values():
                (root / name).mkdir()
                save(root / name / "batch.json", dict(micro=1, batch=8))
            pipe = SimpleNamespace(main=root, make=make, tok=None, corpus=self.corpus, reader=self,
                                   progress=lambda *a, **kw: None)
            dest = root / "dynamic_grpo"
            dest.mkdir()
            with patch.object(pipe, "progress", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    dynamic.train(pipe, dest, order=order)
            feedback = dynamic.Feedback(self.corpus, self)
            with patch.object(dynamic, "Feedback", side_effect=AssertionError("Reward override lost")):
                stats = dynamic.train(pipe, dest, feedback=feedback, order=order)
            self.assertFalse(stats["target_reached"])
            self.assertEqual(stats["groups"], 9)
            self.assertEqual(stats["active_groups"], 7)
            self.assertEqual(stats["updates"], 2)
            self.assertEqual(len(rows(dest / "steps.jsonl")), 2)
            self.assertEqual(len(rows(dest / "rollouts.jsonl")), 36)
            ids = [r["id"] for r in rows(dest / "credit.jsonl")]
            self.assertEqual(len(set(ids)), 9)
            if order is not None:
                self.assertEqual(ids, [r["id"] for r in order])
                original = root / "retriever_grpo"
                with patch.object(optimize, "generate_rows", gen), \
                        patch.object(optimize, "prompt", lambda tok, role, r: r):
                    def run(report):
                        optimize.optimize("retriever", make(), make(), None, order, feedback, original,
                                          ordered=True, steps=2, micro=1, batch=8, patience=8, report=report)
                    with patch.object(pipe, "progress", side_effect=InterruptedError):
                        with self.assertRaises(InterruptedError):
                            run(pipe.progress)
                    run(pipe.progress)
                self.assertEqual([r["id"] for r in rows(original / "credit.jsonl")], ids[:8])


if __name__ == "__main__":
    unittest.main()
