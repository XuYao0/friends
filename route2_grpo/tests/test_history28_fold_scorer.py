"""Regression coverage for interleaved questions and LoRA/head switching."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call

import torch
from safetensors.torch import save_file

from route2_grpo.history28.fold_scorer import FoldScorer
from route2_grpo.history28.reader import Reader


class FoldScorerTests(unittest.TestCase):
    def test_uses_matching_head_and_adapter_and_restores_input_order(self):
        head = torch.nn.Linear(1, 28, bias=False)
        model = torch.nn.Linear(1, 1)
        model.load_adapter = Mock()
        selected = []

        def select(name):
            selected.append(name)
            model.requires_grad_(True)

        model.set_adapter = select
        reader = Mock(model=model, head=head, device=torch.device("cpu"), labels=list(range(28)))
        reader.freeze.side_effect = lambda: Reader.freeze(reader)

        def score(rows, memories):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertFalse(head.training)
            bias = {"default": 10, "B": 20, "C": 30}[selected[-1]]
            return torch.stack([head(torch.ones(1)) + bias + cards[0]["n"] for cards in memories])

        reader.logprobs.side_effect = score
        with TemporaryDirectory() as tmp:
            paths = {f: Path(tmp) / f for f in "ABC"}
            for n, path in enumerate(paths.values(), 1):
                path.mkdir()
                save_file({"weight": torch.full_like(head.weight, n)}, str(path / "head.safetensors"))
            scorer = FoldScorer(reader, paths, dict(x="B", y="A", z="C"))
            result = scorer.logprobs([{"id": q} for q in ("x", "y", "x", "z")],
                                     [[{"n": i}] for i in range(4)])
            self.assertEqual(result[:, 0].tolist(), [22, 12, 24, 36])
            self.assertEqual(scorer.logprobs([{"id": "y"}], [[{"n": 0}]])[0, 0].item(), 11)
            self.assertEqual(selected, ["B", "default", "C", "default"])
            self.assertEqual(model.load_adapter.call_args_list, [
                call(str(paths[f]), adapter_name=f, is_trainable=False,
                     torch_device="cpu", local_files_only=True) for f in ("B", "C")
            ])
            with self.assertRaisesRegex(ValueError, "No held-out Reader"):
                scorer.logprobs([{"id": "auxiliary"}], [[]])
