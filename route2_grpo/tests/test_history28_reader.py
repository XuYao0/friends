"""Reader input isolation, supervised gradients and frozen scoring with local stubs."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

AVAILABLE = all(find_spec(name) for name in ("torch", "safetensors"))
if AVAILABLE:
    import torch

    from route2_grpo.history28.reader import Reader


LABELS = [f"label_{i}" for i in range(28)]
ROW = dict(id="target-id", order=7, context=["Pat: Ready?"], target="Kim: Finally!")
CARD = dict(id="source-id", order=5, text="Pat: The cello is here! ^")


class Tokenizer:
    pad_token_id = 0

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return [1, *map(ord, messages[0]["content"]), 2]


if AVAILABLE:
    class Decoder(torch.nn.Module):
        config = SimpleNamespace(hidden_size=2)

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))
            self.calls = []
            self.save_pretrained = Mock()

        def generate(self, *args, **kwargs):
            raise AssertionError("The reader must never generate tokens")

        def model(self, input_ids, attention_mask, **kwargs):
            self.calls.append((input_ids, attention_mask, torch.is_grad_enabled()))
            # Last real token is 2. Each retrieved marker adds one to the second feature.
            features = torch.stack((input_ids, input_ids.eq(ord("^")).cumsum(1)), dim=-1)
            return SimpleNamespace(last_hidden_state=features.float() * self.scale)


@unittest.skipUnless(AVAILABLE, "requires torch and safetensors")
class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.reader = Reader(Decoder(), Tokenizer(), LABELS, batch=2)
        with torch.no_grad():
            self.reader.head.weight.zero_()
            self.reader.head.bias.zero_()
            self.reader.head.weight[0, 0] = 1.
            self.reader.head.weight[1, 1] = 3.

    def test_only_retrieved_text_and_local_input_are_visible(self):
        row = dict(ROW, query="hidden query", rationale="hidden reason", sol=LABELS[0],
                   gemini=LABELS[1], sol_local=LABELS[2], episode="hidden episode")
        card = dict(CARD, query="hidden query", score="hidden score", label=LABELS[3])
        other = dict(id="other-id", order=3, text="Kim: I ordered it.")
        tokens = self.reader.encode(row, [card, other])
        self.assertEqual(tokens, self.reader.encode(ROW, [CARD, other]))
        messages, options = self.reader.tok.calls[0]
        self.assertEqual(options, dict(tokenize=True, truncation=False, add_generation_prompt=False,
                                       enable_thinking=False))
        self.assertEqual([m["role"] for m in messages], ["user"])
        text = messages[0]["content"]
        self.assertIn(CARD["text"] + "\n" + other["text"], text)
        self.assertIn(ROW["context"][0], text)
        self.assertTrue(text.endswith(ROW["target"]))
        for secret in ("hidden", "label_", ROW["id"], CARD["id"], other["id"], "<think>"):
            self.assertNotIn(secret, text)
        self.assertNotEqual(tokens, self.reader.encode(ROW, []))

    def test_same_scene_and_future_are_rejected_before_encoding(self):
        for order in (7, 8):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, ROW["id"]):
                self.reader.encode(ROW, [CARD, dict(CARD, order=order)])
        self.assertFalse(self.reader.tok.calls)

    def test_length_cap_counts_template_and_never_truncates(self):
        ids = self.reader.encode(ROW, [CARD])
        self.reader.max_length = len(ids)
        self.assertEqual(ids, self.reader.encode(ROW, [CARD]))
        self.reader.max_length -= 1
        with self.assertRaisesRegex(ValueError, ROW["id"]):
            self.reader.logprobs([ROW], [[CARD]])
        self.assertFalse(self.reader.model.calls)

    def test_right_padding_and_cross_entropy_gradients(self):
        logits = self.reader.logits([ROW, ROW], [[], [CARD]])
        self.assertEqual(logits.shape, (2, 28))
        torch.testing.assert_close(logits[:, :2], torch.tensor([[2., 0.], [2., 3.]]))
        ids, mask, grad = self.reader.model.calls[0]
        self.assertTrue(grad)
        self.assertEqual(mask[:, -1].tolist(), [0, 1])
        self.assertTrue((ids[~mask.bool()] == 0).all())
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        self.assertGreater(self.reader.head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.reader.model.scale.grad.abs().item(), 0)

    def test_scoring_restores_order_and_reports_unpadded_lengths(self):
        rows = [dict(ROW, id=str(i)) for i in range(3)]
        memories = [[dict(CARD, text="long " * 10 + "^^")], [], [CARD]]
        lengths = [len(self.reader.encode(row, hits)) for row, hits in zip(rows, memories)]
        self.reader.tok.calls.clear()
        scores = self.reader.logprobs(rows, memories)
        self.assertFalse(scores.requires_grad)
        self.assertEqual([len(ids) for ids, _, _ in self.reader.model.calls], [2, 1])
        self.assertFalse(any(grad for _, _, grad in self.reader.model.calls))
        expected = torch.zeros(3, 28)
        expected[:, 0] = 2.
        expected[:, 1] = torch.tensor([6., 0., 3.])
        torch.testing.assert_close(scores, expected.log_softmax(-1))
        preds = self.reader.predict(rows, memories)
        self.assertEqual(len(self.reader.tok.calls), 2 * len(rows))
        self.assertEqual([p["id"] for p in preds], ["0", "1", "2"])
        self.assertEqual([p["pred"] for p in preds], [LABELS[1], LABELS[0], LABELS[1]])
        self.assertEqual([p["input_tokens"] for p in preds], lengths)
        torch.testing.assert_close(torch.tensor([p["probs"] for p in preds]), scores.exp())

    def test_freeze_and_head_round_trip(self):
        self.assertIs(self.reader.freeze(), self.reader)
        for module in (self.reader.model, self.reader.head):
            self.assertFalse(module.training)
            self.assertFalse(any(p.requires_grad for p in module.parameters()))
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "adapter"
            self.reader.save(dest)
            self.reader.model.save_pretrained.assert_called_once_with(dest, safe_serialization=True)
            restored = Reader(Decoder(), Tokenizer(), LABELS, head_path=dest / "head.safetensors")
            torch.testing.assert_close(restored.head.state_dict(), self.reader.head.state_dict())

    def test_token_budget_counts_padding_and_allows_oversized_singletons(self):
        n = len(self.reader.encode(ROW, []))
        budget = 2 * n + 1
        reader = Reader(Decoder(), Tokenizer(), LABELS, batch=8, token_budget=budget).freeze()
        # Lengths n and n+1 fit by raw sum, but not after padding both to n+1.
        longer = dict(ROW, target=ROW["target"] + "!")
        oversized = dict(ROW, target=ROW["target"] + "!" * budget)
        reader.logprobs([oversized, ROW, longer, ROW, ROW], [[]] * 5)
        shapes = [tuple(ids.shape) for ids, _, _ in reader.model.calls]
        self.assertEqual(shapes, [(2, n), (1, n), (1, n + 1), (1, n + budget)])

    def test_empty_batches_and_alignment(self):
        self.assertEqual(self.reader.logprobs([], []).shape, (0, 28))
        self.assertEqual(self.reader.predict([], []), [])
        for method in (self.reader.logits, self.reader.logprobs, self.reader.predict):
            for rows, memories in (([ROW], []), ([], [[CARD]])):
                with self.subTest(method=method.__name__, rows=rows), self.assertRaises(ValueError):
                    method(rows, memories)
        self.assertFalse(self.reader.model.calls)


if __name__ == "__main__":
    unittest.main()
