"""Exercise the 061 writer and query swaps without loading a model."""
from copy import deepcopy
import unittest

from route2_grpo.emotion_memory.evaluation import select
from route2_grpo.evaluation.astra_cross import conditions, digest, reuse, SCORE
from route2_grpo.history28.retrieval import Index


class AstraCrossTest(unittest.TestCase):
    def setUp(self):
        self.scenes = [dict(id=str(k), episode="x", order=k) for k in range(6)]
        self.student = dict(enumerate(["Alice ring", "Bob", "Alice job", "Bob job",
                                      "Alice ring job", "Alice ring job"]))
        self.student = {str(k): v for k, v in self.student.items()}
        self.teacher = {"0": "Alice ring gift", "1": "Bob met Alice", "2": "SKIP",
                        "3": "Alice job offer", "5": "Bob job offer"}
        self.test = [dict(id="t", episode="x", order=5, target="Alice: Ah.", context=[])]
        self.old = dict(action="search_memory", people=["Alice"], keywords=["ring"])
        self.new = dict(action="search_memory", people=["Bob"], keywords=["job"])

    def groups(self, valid=True, corrupt=False):
        base = dict(query=self.old if valid else None, valid=valid, input_tokens=34)
        row = select(self.test[0], Index(self.scenes, self.student), base)
        if corrupt:
            row["text"] += "unexpected"
        return {name: group[0] for name,group in conditions(
            self.test, self.scenes, self.student, self.teacher, {"t": self.new}, [row]).items()}

    def test_swap_and_coverage(self):
        g = self.groups()
        self.assertEqual(g["AstraWriter"]["query"], self.old)
        self.assertIn("gift", g["AstraWriter"]["text"])
        self.assertEqual(g["Keywords"]["query"], {**self.old, "keywords": ["job"]})
        self.assertEqual(g["AstraKeywords"]["query"], g["Keywords"]["query"])
        self.assertEqual(g["AstraBoth"]["query"], self.new)
        self.assertEqual(g["AstraQuery"]["query"], self.new)
        self.assertIn("4", g["Keywords"]["retrieved"])
        self.assertIn("2", g["MatchedD"]["retrieved"])  # Teacher SKIP is still a covered scene.
        for name, row in g.items():
            self.assertNotIn("5", row["retrieved"])
            if name.startswith("Matched") or name in ("AstraBoth", "AstraWriter", "AstraKeywords"):
                self.assertNotIn("4", row["retrieved"])
        with self.assertRaisesRegex(ValueError, "reproduce"):
            self.groups(corrupt=True)

    def test_invalid_query(self):
        g = self.groups(valid=False)
        for name in ("Keywords", "AstraWriter", "AstraKeywords", "MatchedD", "MatchedKeywords"):
            self.assertFalse(g[name]["valid"])
            self.assertEqual(g[name]["retrieved"], [])
        self.assertTrue(g["AstraQuery"]["valid"])

    def test_identical_prompts_only(self):
        row = {**dict.fromkeys(SCORE, 0), "id": "t", "text": "test"}
        row["receipt"] = digest("model", row)
        other = deepcopy(row)
        other["query"] = self.new
        self.assertEqual(len(reuse({"a": [row], "b": [other]}, "model")), 1)
        for field, value in [("pred", "different"), ("text", "changed"), ("id", "u")]:
            with self.assertRaises(ValueError):
                reuse({"a": [row], "b": [{**other, field: value}]}, "model")


if __name__ == "__main__":
    unittest.main()
