"""The 063 supplement must only infer genuinely new visible inputs."""
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from route2_grpo import retriever_nocards as nc


def answer(uid, text):
    digest = sha256(json.dumps(["frozen", uid, text]).encode()).hexdigest()
    return dict(id=uid, receipt=digest, pred="joy", probs=[1., 0.], input_tokens=9,
                thinking_tokens=4, forced_close=False)


class NoCardsTest(unittest.TestCase):
    identity = "frozen"

    def batch(self, keys):
        self.calls.extend(keys)
        return [answer(*k) for k in keys]

    def test_shared_answers_keep_policy_metadata(self):
        self.calls = []
        saved = dict(answer("1", "past"), query="other", cards=["Ada"], query_tokens=11)
        cache = {}
        nc.remember(cache, self.identity, ("1", "past"), saved)
        plans = {k: [dict(id=str(i), text="past", query=k, query_tokens=n, cards=[])
                     for i in (1, 2)] for n, k in enumerate(nc.WITHOUT[:2])}
        todo = nc.missing(plans, cache)
        self.assertEqual(todo, [("2", "past")])
        with TemporaryDirectory() as tmp:
            nc.infer(self, self.identity, todo, cache, plans, Path(tmp))
            self.assertEqual(self.calls, todo)
            for name, plan in plans.items():
                actual = nc.rows(Path(tmp) / f"{name}.jsonl")
                self.assertEqual(actual, [{**r, **answer(*nc.key(r))} for r in plan])

    def test_rejects_wrong_cache_or_pair(self):
        cached = answer("1", "past")
        cache = {}
        nc.remember(cache, self.identity, ("1", "past"), cached)
        with self.assertRaisesRegex(ValueError, "receipt"):
            nc.remember(cache, self.identity, ("1", "other"), cached)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            nc.remember(cache, self.identity, ("1", "past"), dict(cached, pred="sadness"))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            nc.verify_row(dict(id="1", cards=[]), dict(id="1", cards=["Ada"]))
        with self.assertRaisesRegex(ValueError, "A3B"):
            nc.infer(self, "changed", [], cache, {}, None)


if __name__ == "__main__":
    unittest.main()
