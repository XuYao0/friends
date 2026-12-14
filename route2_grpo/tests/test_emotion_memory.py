"""061 pure contracts, no models, network, training or real evaluation."""
from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from route2_grpo.emotion_memory.dataset import (
    expected_score, make_pairs, reader_text, shift, utilities, writer_views,
)
from route2_grpo.emotion_memory.rewards import active_indices, Feedback
from route2_grpo.emotion_memory.reader import FrozenReader
from route2_grpo.emotion_memory.pipeline import parse_args, release
from route2_grpo.history28.retrieval import Index


def ballot(a,b,c,d):
    def cast(primary):
        return dict(primary=primary, secondary=[])
    return dict(id="example", sources=["old"], local=dict(sol=cast(a), gemini=cast(b)),
                history=dict(sol=cast(c), gemini=cast(d)))


class LaunchOptions(unittest.TestCase):
    def test_release_after_file_only_stage(self):
        torch = Mock()
        with patch.dict("sys.modules", {"torch": torch}), \
                patch("route2_grpo.emotion_memory.pipeline.release_cuda") as cleanup:
            torch.cuda.is_initialized.return_value = False
            release()
            cleanup.assert_not_called()
            torch.cuda.is_initialized.return_value = True
            release()
            cleanup.assert_called_once_with()

    def test_writer_reuse_is_default(self):
        args = ["train", "--experiment", "061", "--out", "result", "--model", "Qwen3-4B",
                "--url", "http://127.0.0.1:8061", "--sync"]
        self.assertFalse(parse_args(args).fresh_writer)
        self.assertTrue(parse_args(args + ["--fresh-writer"]).fresh_writer)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.scenes = [dict(id="old", order=0, episode="x"), dict(id="other", order=1, episode="x"),
                       dict(id="now", order=2, episode="x"), dict(id="future", order=3, episode="x")]
        self.train = [dict(id=i, episode="x", order=2, context=["a"], target="b") for i in ("a","b","c")]
        self.votes = {"a":ballot("x","x","y","y"), "b":ballot("x","x","x","x"),
                      "c":ballot("abstain","x","y","x")}
        self.index = Index(self.scenes, {"old":"alpha beta", "other":"alpha",
                                         "now":"alpha beta", "future":"alpha beta"})
        self.query = dict(action="search_memory", people=[], keywords=["alpha","beta"])

    def test_groups_and_time(self):
        self.assertFalse(shift(ballot("x","y","y","x")))
        for row in self.votes.values():
            row["sources"].extend(["now","future"])
        self.assertEqual(make_pairs(self.scenes,self.train,self.votes), {"old":["a","b"]})
        self.assertEqual(set(make_pairs(self.scenes,self.train,self.votes,random_pairs=True)["old"]), {"a","b"})
        with self.assertRaises(ValueError):
            reader_text(self.train[0],[self.scenes[-1]])

    def test_expected_rank(self):
        v = ballot("x","x","x","y")
        v["history"]["sol"]["secondary"] = ["y","z"]
        u = utilities(v,["x","y","z"])
        self.assertEqual(u,[.5,.75,1/6])
        self.assertAlmostEqual(expected_score([0.,1.,0.],u),.75)
        v["history"]["gemini"]["primary"] = "abstain"
        self.assertEqual(utilities(v,["x","y","z"]),[1.,.5,1/3])
        self.assertEqual(active_indices([None,.6,.60001]),[])
        self.assertEqual(active_indices([None,.6,.9]),[1,2])

    def test_scoring_boundary(self):
        class Spy:
            def batch(self,requests):
                self.requests = requests
                return [dict(id=uid,probs=[0.,1.] if "new summary" in text else [1.,0.])
                        for uid,text in requests]
        reader = Spy()
        bg = {q["id"]: dict(query=self.query) for q in self.train}
        fb = Feedback(reader,["x","y"],self.train,self.votes,self.index,
                      pairs={"old":["a","b"]},background=bg)
        scores, = fb(self.scenes[:1],[[dict(summary="new summary",valid=True),
                                        dict(summary="SKIP",valid=True),
                                        dict(summary="SKIP",valid=False)]])
        self.assertEqual(scores["rewards"],[.5,.5,None])
        self.assertEqual(scores["active"],[])
        for _,text in reader.requests:
            self.assertIn("alpha",text)
            self.assertNotIn("alpha beta",text)
            self.assertNotIn("sources",text)
        real = Feedback(reader,["x","y"],self.train,self.votes,self.index)
        row, = real(self.train[:1],[[dict(query=self.query,valid=True),dict(query=None,valid=False)]])
        self.assertEqual(row["candidates"][0]["retrieved"],["old","other"])
        self.assertIsNone(row["rewards"][1])

    def test_ordered_slot(self):
        hist = self.index.search(self.train[0],self.query)
        a,b = writer_views(self.scenes[0],self.train[0],["new","SKIP"],hist)
        text = reader_text(self.train[0],a)
        self.assertLess(text.index("new"),text.index("alpha"))
        self.assertEqual([x["id"] for x in b],["other"])

    def test_paired_writer_without_retrieval(self):
        reader = Mock()
        reader.batch.side_effect = lambda reqs: [dict(id=uid, probs=[1., 0.]) for uid, _ in reqs]
        feedback = Feedback(reader, ["x", "y"], self.train, self.votes, None, pairs={"old": ["a", "b"]})
        group = [dict(summary="candidate only", valid=True), dict(summary="SKIP", valid=True),
                 dict(summary="invalid", valid=False)]
        result, = feedback(self.scenes[:1], [group])
        requests = reader.batch.call_args.args[0]
        self.assertEqual(result["rewards"], [.5, .5, None])
        self.assertEqual(len(requests), 6)
        for i, q in enumerate(self.train[:2]):
            local = reader_text(q, [])
            self.assertEqual(requests[3*i:3*i+3], [(q["id"], local),
                             (q["id"], "Earlier scenes:\ncandidate only\n\n" + local),
                             (q["id"], local)])

    def test_a3b_receipt_and_cache(self):
        name = "route2_grpo.emotion_memory.reader."
        calls = Counter()
        def local(url, endpoint, payload=None, **kwargs):
            calls[endpoint] += 1
            if endpoint == "/props":
                return dict(model_path="Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf")
            if endpoint == "/tokenize":
                return dict(tokens=[1000])
            if payload["n_predict"] > 1:
                return dict(tokens=[2,1000], stop_type="word", stopping_word="</think>",
                            tokens_evaluated=12, content="fixture")
            probs = [dict(id=i,prob=1. if i==4 else 0.) for i in range(28)]
            return dict(completion_probabilities=[dict(top_probs=probs)])
        with TemporaryDirectory() as directory, patch(name+"call",local), \
                patch(name+"answer_tokens",return_value=list(range(28))), \
                patch(name+"render",return_value="synthetic"):
            reader = FrozenReader("http://127.0.0.1:8061",[str(i) for i in range(28)],Path(directory),2)
            x,y = reader.batch([("q","local")]*2)
            self.assertEqual(x,y)
            self.assertEqual(reader.batch([("q","local")])[0],x)
            self.assertEqual(calls["/completion"],2)
            with gzip.open(next(Path(directory).rglob("*.json.gz")),"rt") as stream:
                record=json.load(stream)
            self.assertEqual(record["thinking"]["response"]["content"],"fixture")
            self.assertEqual(record["codebook"][4],x["pred"])
