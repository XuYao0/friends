"""Offline checks for the two reader turns and the frozen reader's writer reward."""

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

AVAILABLE = all(find_spec(name) for name in ("torch", "transformers", "safetensors"))
if AVAILABLE:
    import torch

    from route2_grpo.history28.reader import Reader, Turn, action_batch
    from route2_grpo.history28.retrieval import Index
    from route2_grpo.history28.training import WriterReward


ROW = dict(id="target", order=7, context=["Pat: Ready?"], target="Kim: Finally!")
SCENE = dict(id="source", order=5, lines=["Pat: The cello is here! ^"])


class Tokenizer:
    pad_token_id, bos_token_id, eos_token_id, unk_token_id = 0, 1, 2, None

    def encode(self, text, add_special_tokens=False):
        return [3] if text == "</think>" else list(map(ord, text))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if not skip_special_tokens or i > 3)

    def apply_chat_template(self, messages, *, enable_thinking, **kwargs):
        return [1] + self.encode(messages[0]["content"])


class ScriptedModel:
    """A deterministic decoder with observable query, reasoning and scoring calls."""

    config = SimpleNamespace(hidden_size=2)

    def __init__(self):
        self.calls = []

    def parameters(self):
        yield torch.zeros(1)

    def eval(self):
        self.training = False
        return self

    def generate(self, input_ids, attention_mask, generation_config, **kwargs):
        query = generation_config.eos_token_id == [2]
        self.calls.append((query, len(input_ids), generation_config.do_sample))
        # Simulate a batch whose early stop is followed by padding.
        tokens = list(map(ord, "cello secret")) + [2, 0] if query else [ord("x"), 2, 0]
        return torch.cat([input_ids, torch.tensor([tokens] * len(input_ids))], dim=1)

    def model(self, input_ids, **kwargs):
        # The first feature identifies the classification token. The second
        # counts a marker which appears only in the relevant memory.
        features = torch.stack((input_ids, input_ids.eq(ord("^")).cumsum(1)), dim=-1)
        return SimpleNamespace(last_hidden_state=features.float())


@unittest.skipUnless(AVAILABLE, "requires the training environment")
class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.reader = Reader(ScriptedModel(), Tokenizer(), ["one", "two"])
        with torch.no_grad():
            self.reader.head.weight.copy_(torch.eye(2))
            self.reader.head.bias.zero_()

    def test_only_sampled_tokens_receive_credit(self):
        reader = self.reader
        card = dict(id="past", order=5, text=SCENE["lines"][0])
        row = dict(ROW, rationale="hidden_metadata", sol="hidden_label")
        trace, = reader.traces([row], Index([card]), "query", True, sample=True)
        self.assertEqual(trace.query, "cello secret")
        prompt = reader.tok.decode(trace.reasoning.prompt)
        self.assertIn(card["text"], prompt)
        self.assertIn(row["target"], prompt)
        self.assertNotIn("secret", prompt)
        for turn in (trace.search, trace.reasoning):
            self.assertNotIn("hidden_", reader.tok.decode(turn.prompt))
        self.assertEqual(trace.sequence, trace.reasoning.prompt + [ord("x"), 3])
        self.assertTrue(reader.record(trace)["forced_close"])
        ids, attention, actions = action_batch([trace.search, trace.reasoning], 0, "cpu")
        self.assertEqual(ids[0, actions[0]].tolist(), reader.encode("cello secret") + [2])
        self.assertEqual(ids[1, actions[1]].tolist(), [ord("x"), 2])
        self.assertFalse(actions[~attention.bool()].any())
        self.assertTrue((~attention.bool()).any())

    def test_classifier_reads_one_closing_token_even_after_eos_or_truncation(self):
        reader = self.reader
        prompt = reader.reasoning_prompt(ROW, [])
        responses = [[77, 3], [77, 78, 2], [77, 78, 79], []]
        traces = [reader.trace(ROW, "", None, [], Turn(prompt, tokens)) for tokens in responses]
        self.assertEqual([t.closed for t in traces], [True, False, False, False])
        for trace, body in zip(traces, [[77], [77, 78], [77, 78, 79], []]):
            self.assertEqual(trace.sequence, prompt + body + [3])
        ids, _, actions = action_batch([t.reasoning for t in traces], 0, "cpu")
        self.assertEqual([row[mask].tolist() for row, mask in zip(ids, actions)], responses)
        torch.testing.assert_close(reader.logits(traces), torch.tensor([[3., 0.]] * 4))

    def test_rejects_same_scene_and_future_hits(self):
        index = Mock()
        for order in (7, 8):
            index.search.return_value = [dict(id="illegal", order=order, text="cello")]
            with self.subTest(order=order), self.assertRaises(ValueError):
                self.reader.traces([ROW], index, "fixed", False)

    def test_skip_removes_existing_card_and_reuses_query(self):
        cards = [dict(id="source", order=5, text="cello ^ stale"),
                 dict(id="future", order=8, text="cello ^ future")]
        with TemporaryDirectory() as tmp:
            audit = Path(tmp) / "audit.jsonl"
            reward = WriterReward(self.reader, cards, {"target": 1}, audit)
            values = reward(SCENE, [-1, 0, 0], [ROW])
            self.assertEqual(values[0], 0.)
            self.assertEqual(values[1], values[2])
            expected = torch.tensor([[3., 0.], [3., 1.]]).log_softmax(1)[:, 1]
            self.assertAlmostEqual(values[1], (expected[1] - expected[0]).item())
            log = json.loads(audit.read_text())
            self.assertEqual(log["retrieved"], {"-1": [[]], "0": [["source"]]})
            self.assertEqual(reward(SCENE, [0], [ROW]), values[1:2])
            self.assertEqual(self.reader.model.calls, [(True, 1, False), (False, 2, False),
                                                       (False, 2, False)])

    def test_identical_visible_inputs_scored_once_even_if_ids_change(self):
        # Reordering cards with one, two and three identical lines changes
        # the card boundaries but preserves the joined prompt byte for byte.
        repeated = ["\n".join(["cello"] * n) for n in (3, 2, 1)]
        for text, cards in [
            (repeated[0], [dict(id=str(i), order=i, text=card) for i, card in enumerate(repeated)]),
            ("No match.", []),
            (SCENE["lines"][0], [dict(id=str(i), order=i, text=SCENE["lines"][0]) for i in range(3)]),
        ]:
            with self.subTest(text=text), TemporaryDirectory() as tmp:
                audit = Path(tmp) / "audit.jsonl"
                reward = WriterReward(self.reader, cards, {"target": 1}, audit)
                self.reader.model.calls.clear()
                self.assertEqual(reward(dict(SCENE, lines=[text]), [0, -1], [ROW]), [0., 0.])
                if cards:
                    hits = json.loads(audit.read_text())["retrieved"]
                    self.assertNotEqual(hits["-1"], hits["0"])
                    lookup = {c["id"]: c for c in cards}
                    lookup["source"] = {"text": text}
                    prompts = [self.reader.reasoning_prompt(ROW, [lookup[i] for i in ids[0]])
                               for ids in (hits["-1"], hits["0"])]
                    self.assertEqual(*prompts)
                self.assertEqual(self.reader.model.calls, [(True, 1, False), (False, 1, False)])

    def test_writer_requires_later_training_rows_and_eval_mode(self):
        with TemporaryDirectory() as tmp:
            reward = WriterReward(self.reader, [], {"target": 1}, Path(tmp) / "audit.jsonl")
            for rows in ([], [dict(ROW, order=4)], [dict(ROW, order=5)], [dict(ROW, id="test")]):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    reward(SCENE, [0], rows)
            self.reader.model.training = True
            with self.assertRaises(ValueError):
                reward(SCENE, [0], [ROW])
            self.assertFalse(self.reader.model.calls)

    def test_reachable_checks_visible_replacement_without_gold(self):
        cards = [dict(id=f"s{i}", order=i, text=f"cello {i}") for i in range(1, 5)]
        cards.append(dict(id="source", order=5, text="cello"))
        other = dict(id="other", order=6, lines=["Pat: A violin"])
        with TemporaryDirectory() as tmp:
            reward = WriterReward(self.reader, cards, {}, Path(tmp) / "audit.jsonl")
            with patch("route2_grpo.history28.training.future_groups",
                       return_value={"source": [ROW], "other": [ROW]}):
                groups = reward.reachable([SCENE, other], [ROW], Path(tmp) / "pairs.json")
            self.assertEqual(groups, {"source": [ROW]})
            self.assertEqual([c["id"] for c in reward._shortlist(SCENE, ROW, "cello")],
                             ["s4", "s3", "s2"])
            self.assertEqual(self.reader.model.calls, [(True, 1, False)])

    def test_greedy_matches_argmax_despite_model_sampling_defaults(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=128, hidden_size=16, intermediate_size=32, head_dim=8,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            pad_token_id=0, eos_token_id=2, bos_token_id=1, sliding_window=None,
        ))
        model.generation_config.do_sample = True
        model.generation_config.temperature = 0.7
        model.generation_config.top_p = 0.8
        reader = Reader(model, Tokenizer(), ["one", "two"])
        prompts = [[1, 11, 19], [1, 9]]
        with torch.no_grad():
            expected = [model(torch.tensor([p])).logits[0, -1].argmax().item() for p in prompts]
        turns = reader.generate(prompts, sample=False, limit=1, stop=[2])
        self.assertEqual([t.prompt for t in turns], prompts)
        self.assertEqual([t.response for t in turns], [[token] for token in expected])


if __name__ == "__main__":
    unittest.main()
