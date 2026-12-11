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
    """Column zero is a competing emotion whose score depends on the memory."""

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
            scores[i, 0] = -1 if "Airport ticket." in body else -3
            scores[i, 1] = -4
        return scores


class TestHistoryRewards(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "audit.jsonl"
        self.reader = TableReader()
        self.index = Index(list(SCENES.values()), BANK)

    def writer(self, pairs, queries=QUERIES, **kwargs):
        return WriterReward(self.reader, self.index, TARGETS, self.path,
                            pairs=pairs, queries=queries, train_episodes={"train"}, **kwargs)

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

    def test_retriever_penalizes_the_competitor_under_each_candidate_including_skip(self):
        actions = [[search("airport"), SKIP]]
        for weight, expected in [(0, [-2, -4]), (0.5, [-2.5, -4.5]), (1, [-3, -5])]:
            with self.subTest(weight=weight):
                reward = RetrievalReward(self.reader, self.index, TARGETS, self.path,
                                         local_targets={"a": 0}, contrast_lambda=weight)
                self.assertEqual(reward([A], actions), [expected])
                record, = self.audit()
                self.assertEqual(record["contrast_lambda"], weight)
                views = record["candidates"]
                self.assertEqual([c["local_logp"] for c in views], [-1, -3])
                self.assertEqual([c["penalty"] for c in views], [weight, weight])
                self.assertEqual([c["reward"] for c in views], expected)
        self.assertEqual(len(self.reader.calls), 3)

    def test_missing_abstaining_same_tied_and_lower_local_votes_have_zero_penalty(self):
        # On SKIP column 1 ties the target and column 2 is lower.
        for local in ({}, {"a": None}, {"a": TARGETS["a"]}, {"a": 1}, {"a": 2}):
            with self.subTest(local=local):
                reward = RetrievalReward(self.reader, self.index, TARGETS, self.path, local_targets=local)
                self.assertEqual(reward([A], [[SKIP]]), [[-4]])
                view = self.audit()[0]["candidates"][0]
                self.assertEqual(view["penalty"], 0)
                self.assertEqual(view["local_logp"] is None, local.get("a") is None)

    def test_writer_applies_contrast_before_subtraction_and_averaging(self):
        pairs = {"source": [A, B]}
        choices = [[GOOD, BAD, "SKIP"]]
        reward = self.writer(pairs, local_targets={"a": 0, "b": None})
        self.assertEqual(reward([SCENES["source"]], choices), [[1, -2, 0]])
        a, b = self.audit()[0]["questions"]
        self.assertEqual(a["skip"]["reward"], -5)
        self.assertEqual([c["penalty"] for c in a["candidates"]], [0, 3, 1])
        self.assertEqual(a["delta_logp"], [3, -2, 0])
        self.assertEqual(a["delta_reward"], [4, -4, 0])
        self.assertEqual(b["delta_reward"], [-2, 0, 0])
        plain = self.writer(pairs, local_targets={"a": 0, "b": None}, contrast_lambda=0)
        self.assertEqual(plain([SCENES["source"]], choices), [[0.5, -1, 0]])

    def test_reward_rejects_invalid_weights_labels_and_held_out_votes(self):
        for weight in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                RetrievalReward(self.reader, self.index, TARGETS, self.path, contrast_lambda=weight)
        for local in ({"a": 28}, {"a": -1}, {"a": True}, {"test": 0}):
            with self.assertRaises(ValueError):
                self.writer({"source": [A]}, local_targets=local)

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
