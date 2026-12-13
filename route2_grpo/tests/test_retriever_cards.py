"""063 training and paired evaluation contracts. No external data or servers."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from route2_grpo.history28.preflight import rows
from route2_grpo.retriever_cards.data import Search, visible_text
from route2_grpo.retriever_cards.evaluation import infer, verify, write_rows
from route2_grpo.retriever_cards.reader import Feedback


def request(people, keywords):
    return dict(action="search_memory", people=people, keywords=keywords)


def prediction(uid, query):
    return dict(id=uid, query=query, valid=query is not None, input_tokens=9, output_tokens=2)


class Reader:
    def batch(self, inputs):
        out = []
        for uid, text in inputs:
            positive = "Character background:" in text
            out.append(dict(id=uid, receipt=sha256(text.encode()).hexdigest(),
                            probs=[0.9, 0.1] if positive else [0.2, 0.8],
                            pred="joy" if positive else "sadness"))
        return out


class CardsTest(unittest.TestCase):
    def setUp(self):
        scenes = [dict(id=str(i), episode="S02E01" if i < 3 else "S03E01", order=i)
                  for i in range(10)]
        bank = {str(i): "Ada left for a piano lesson." if i < 3 or i >= 8 else "Ada stayed home."
                for i in range(10)}
        bank["7"] = "Piano arrived for tomorrow's lesson."
        self.cards = [dict(id=f"{i}:Ada", character="Ada", aliases=["A."], season_end=i,
                           text=f"# {i}:Ada\nAda likes music in year {i}.") for i in (1, 2, 3)]
        self.search = Search(scenes, bank, self.cards)
        self.row = dict(id="u", episode="S03E01", order=8, context=["Come in."], target="Ada: Hi.")
        self.call = request(["Ada"], ["piano lesson"])
        self.corpus = SimpleNamespace(search=self.search)

    def test_card_has_its_own_slot_and_cannot_see_the_current_season(self):
        scenes, cards = self.search.retrieve(self.row, self.call)
        self.assertEqual([s["id"] for s in scenes], ["6", "5", "4", "2", "1", "0"])
        self.assertEqual(cards, [self.cards[1]])
        plain = visible_text(self.row, scenes, [])
        rich = visible_text(self.row, scenes, cards)
        self.assertTrue(rich.endswith(plain))
        self.assertNotIn("year 3", rich)
        with self.assertRaises(ValueError):
            visible_text(self.row, [], [self.cards[2]])
        _, first = self.search.retrieve(dict(self.row, episode="S01E01", order=0), self.call)
        self.assertEqual(first, [])

    def test_names_are_terms_but_only_people_select_cards(self):
        scenes, cards = self.search.retrieve(self.row, request(["Ada"], []))
        self.assertEqual([s["id"] for s in scenes], ["6", "5", "4"])
        self.assertEqual(len(cards), 1)
        self.assertEqual(self.search.retrieve(self.row, request([], ["Ada"])), (scenes, []))
        self.assertEqual(self.search.retrieve(self.row, request(["ada", "A."], []))[1], cards)
        self.assertEqual(self.search.retrieve(self.row, request(["A."], [])), ([], cards))

    def test_only_whole_phrases_score_and_names_have_equal_weight(self):
        hits, _ = self.search.retrieve(self.row, request([], ["piano lesson"]))
        self.assertEqual([s["id"] for s in hits], ["2", "1", "0"])
        hits, _ = self.search.retrieve(self.row, request(["Ada"], ["arrived"]))
        self.assertEqual([s["id"] for s in hits], ["7", "6", "5"])
        hits, _ = self.search.retrieve(self.row, request(["Ada"], ["left"]))
        self.assertEqual([s["id"] for s in hits], ["6", "5", "4", "2", "1", "0"])
        self.assertEqual(self.search.retrieve(self.row, None), ([], []))
        with self.assertRaises(ValueError):
            self.search.retrieve(self.row, {"action": "SKIP"})

    def test_downstream_utility_and_invalid_rollout(self):
        ballot = dict(primary="joy", secondary=[])
        self.corpus.votes = {"u": dict(history=dict(sol=ballot, gemini=ballot), sources=["6"])}
        self.corpus.labels = ["joy", "sadness"]
        feedback = Feedback(self.corpus, Reader())
        action = [prediction("u", q) for q in (self.call, request([], ["Ada"]), None)]
        audit, = feedback([self.row], [action])
        self.assertEqual(audit["rewards"], [0.9, 0.2, None])
        self.assertEqual(audit["active"], [0, 1])
        self.assertTrue(all(v["source_hit"] for v in audit["candidates"][:2]))

    def test_pair_audit_detects_scene_and_prediction_changes(self):
        test = [self.row, dict(self.row, id="b"), dict(self.row, id="c")]
        queries = {r["id"]: prediction(r["id"], q) for r, q in
                   zip(test, (self.call, request([], ["Ada"]), None))}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            infer(self.corpus, Reader(), test, queries, folder)
            arms = verify(self.corpus, test, folder)
            for name in arms:
                self.assertEqual(arms[name][2]["retrieved"], [])
            self.assertEqual(arms["WithCards"][1:], arms["NoCards"][1:])
            path = folder / "WithCards.jsonl"
            for index, change in ((0, dict(retrieved=[])), (1, dict(pred="joy"))):
                bad = rows(path)
                bad[index].update(change)
                write_rows(path, bad)
                with self.assertRaises(ValueError):
                    verify(self.corpus, test, folder)
                write_rows(path, arms["WithCards"])


if __name__ == "__main__":
    unittest.main()
