import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from route2_grpo.history28.retrieval import Index
from route2_grpo.history28.rewards import RetrievalReward, WriterReward


def search(word):
    return {"action": "search_memory", "people": [], "keywords": [word]}


SKIP = {"action": "SKIP"}
BANK = {
    "old": "Airport counter.", "mid": "Airport exit.", "other": "Airport desk.",
    "source": "Airport ticket.", "twin": "SKIP", "held": "SKIP", "current": "Airport!",
}
SCENES = {sid: dict(id=sid, order=i, episode="test" if sid == "held" else "train")
          for i, sid in enumerate(BANK)}
A = dict(id="a", episode="train", order=6, context=[], target="Sam: Where is it?")
B = dict(id="b", episode="train", order=7, context=[], target="Pat: I found it.")
TARGETS = {"a": 4, "b": 8}
QUERIES = {"a": search("airport"), "b": search("passport")}
GOOD = "Airport passport."
BAD = "Airport problem."


class TableReader:
    """No language model. All non-gold columns carry a sentinel score."""

    def __init__(self):
        self.model = torch.nn.Linear(1, 1)
        self.head = torch.nn.Linear(1, 1)
        self.calls = []

    def freeze(self):
        self.model.eval().requires_grad_(False)
        self.head.eval().requires_grad_(False)
        return self

    def logprobs(self, rows, memories):
        assert not torch.is_grad_enabled()
        self.calls.append((rows, memories))
        scores = torch.full((len(rows), 28), -99.0)
        for i, (row, cards) in enumerate(zip(rows, memories, strict=True)):
            body = [card["text"] for card in cards]
            if GOOD in body:
                score = -1 if row["id"] == "a" else -6
            elif BAD in body:
                score = -6
            elif "Airport ticket." in body:
                score = -2
            else:
                score = -4
            scores[i, TARGETS[row["id"]]] = score
        return scores


class TestHistoryRewards(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "audit.jsonl"
        self.reader = TableReader()
        self.index = Index(list(SCENES.values()), BANK)

    def writer(self, pairs, queries=QUERIES):
        return WriterReward(self.reader, self.index, TARGETS, self.path,
                            pairs=pairs, queries=queries, train_episodes={"train"})

    def audit(self):
        return list(map(json.loads, self.path.read_text(encoding="utf-8").splitlines()))

    def test_retriever_scores_the_question_and_actual_hits_once(self):
        reward = RetrievalReward(self.reader, self.index, TARGETS, self.path)
        actions = [[search("airport"), SKIP, search("AIRPORT"), search("missing")], [SKIP]]
        self.assertEqual(reward([A, B], actions), [[-2, -4, -2, -4], [-4]])
        for module in (self.reader.model, self.reader.head):
            self.assertFalse(module.training)
            self.assertFalse(any(p.requires_grad for p in module.parameters()))
        (rows, memories), = self.reader.calls
        self.assertEqual(rows, [A, A, B])
        self.assertEqual([[c["id"] for c in cards] for cards in memories],
                         [["source", "other", "mid"], [], []])
        first, second = self.audit()
        self.assertEqual(first["queries"], actions[0])
        self.assertEqual([v["reader_input"] for v in first["candidates"]], [0, 1, 0, 1])
        self.assertEqual(second["candidates"][0]["reader_input"], 2)
        reward([B], [[SKIP]])
        self.assertEqual([g["batch"] for g in self.audit()], [1, 1, 2])
        RetrievalReward(self.reader, self.index, TARGETS, self.path)
        self.assertEqual(self.audit(), [])

    def test_writer_reranks_against_skip_and_averages_all_future_questions(self):
        pairs = {"source": [A, B], "twin": [B]}
        queries = {"a": search("airport"), "b": search("passport")}
        reward = self.writer(pairs, queries)
        # Changes in the caller's scratch data cannot change the scoring set.
        queries["a"]["keywords"].clear()
        pairs["source"].clear()
        choices = [GOOD, "SKIP", BAD, "Dinner.", GOOD]
        values = reward([SCENES["source"], SCENES["twin"]], [choices, [GOOD, "SKIP"]])
        self.assertEqual(values, [[0.5, 0, -1, 0, 0.5], [-2, 0]])
        (rows, _), = self.reader.calls
        # Three distinct inputs for A and two for B, even across source scenes.
        self.assertEqual(len(rows), 5)
        source, twin = self.audit()
        a, b = source["questions"]
        self.assertEqual(a["skip"]["retrieved"], ["other", "mid", "old"])
        self.assertEqual(a["candidates"][0]["retrieved"], ["source", "other", "mid"])
        self.assertEqual(a["delta_logp"], [3, 0, -2, 0, 3])
        self.assertEqual(b["delta_logp"], [-2, 0, 0, 0, -2])
        self.assertEqual([a["query"], b["query"]], [QUERIES["a"], QUERIES["b"]])
        repeated = twin["questions"][0]["candidates"][0]
        self.assertEqual(repeated["retrieved"], ["twin"])
        self.assertEqual(repeated["reader_input"], b["candidates"][0]["reader_input"])
        # The active SFT index survives all counterfactual substitutions.
        self.assertEqual(self.index.search(A, QUERIES["a"])[0]["text"], BANK["source"])

    def test_writer_rejects_nontraining_sources_or_invalid_pairs(self):
        for sid, rows in [
            ("held", [A]), ("current", [A]), ("current", [dict(A, order=5)]),
            ("source", [dict(A, id="test")]), ("source", [dict(A, episode="test")]),
            ("source", []), ("source", [A, A]),
        ]:
            with self.subTest(sid=sid, rows=rows), self.assertRaises(ValueError):
                self.writer({sid: rows})
        with self.assertRaises(ValueError):
            self.writer({"source": [A]}, queries={"b": SKIP})
        reward = self.writer({"source": [A]})
        with self.assertRaises(ValueError):
            reward([dict(SCENES["source"], episode="test")], [["SKIP"]])
        self.assertFalse(self.reader.calls)

    def test_rejects_held_out_questions_and_chronology_violations_before_scoring(self):
        reward = RetrievalReward(self.reader, self.index, TARGETS, self.path)
        with self.assertRaises(ValueError):
            reward([dict(A, id="test")], [[SKIP]])
        for order in (A["order"], A["order"] + 1):
            hit = dict(id="wrong", order=order, text="Airport.")
            with patch.object(self.index, "search", return_value=[hit]), self.assertRaises(ValueError):
                reward([A], [[QUERIES["a"]]])
        self.assertFalse(self.reader.calls)
        self.assertEqual(self.audit(), [])
