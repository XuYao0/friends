"""Supervised emotion classifier, shared unchanged by reward scoring and evaluation."""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn.utils.rnn import pad_sequence

from .policy import head_logits


class Reader:
    """The caller supplies the reader's own Qwen3 LoRA model and ordered labels."""

    def __init__(self, model, tok, labels, *, batch=8, head_path=None, max_length=8192,
                 token_budget=16384):
        if len(labels) != 28 or len(set(labels)) != 28:
            raise ValueError("Expected 28 distinct emotion labels")
        if min(batch, max_length, token_budget) < 1 or tok.pad_token_id is None:
            raise ValueError("Reader needs a pad token and positive batch, length and token limits")
        self.model, self.tok, self.labels = model, tok, list(labels)
        self.device = next(model.parameters()).device
        self.head = torch.nn.Linear(model.config.hidden_size, len(labels)).to(self.device)
        if head_path is not None:
            self.head.load_state_dict(load_file(str(head_path)))
        self.batch, self.max_length, self.token_budget = batch, max_length, token_budget

    def save(self, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(dest, safe_serialization=True)
        save_file(self.head.state_dict(), str(dest / "head.safetensors"))

    def freeze(self) -> Reader:
        for module in (self.model, self.head):
            module.eval().requires_grad_(False)
        return self

    def encode(self, row: dict, cards: list[dict]) -> list[int]:
        if any(card["order"] >= row["order"] for card in cards):
            raise ValueError(f"Future or same scene returned for {row['id']}")
        # Whitelist the visible strings. Query text, rationales, votes and source
        # metadata never enter the classifier, even if present in the records.
        memory = "\n".join(card["text"] for card in cards) or "(none)"
        dialogue = "\n".join(row["context"])
        text = (
            "Identify the speaker's primary emotion at the target utterance. "
            "Earlier excerpts may be unrelated.\n"
            f"Earlier excerpts:\n{memory}\nDialogue:\n{dialogue}\nTarget:\n{row['target']}"
        )
        ids = self.tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, truncation=False,
            add_generation_prompt=False, enable_thinking=False,
        )
        if len(ids) > self.max_length:
            raise ValueError(f"Reader input for {row['id']} has {len(ids)} tokens, cap is {self.max_length}")
        return ids

    def _forward(self, sequences: list[list[int]]) -> torch.Tensor:
        if not sequences:
            return self.head.weight.new_empty((0, len(self.labels)))
        # Use actual lengths rather than treating every occurrence of pad_id as padding.
        inputs = pad_sequence([torch.tensor(seq, dtype=torch.long) for seq in sequences],
                              batch_first=True, padding_value=self.tok.pad_token_id).to(self.device)
        lengths = torch.tensor([len(seq) for seq in sequences], device=self.device)
        mask = torch.arange(inputs.size(1), device=self.device) < lengths[:, None]
        return head_logits(self.model, self.head, inputs, mask.long())

    def logits(self, rows: list[dict], memories: list[list[dict]]) -> torch.Tensor:
        """Differentiable scores for one supervised cross-entropy minibatch."""
        return self._forward([self.encode(r, cards) for r, cards in zip(rows, memories, strict=True)])

    @torch.no_grad()
    def _score(self, rows, memories):
        sequences = [self.encode(r, cards) for r, cards in zip(rows, memories, strict=True)]
        lengths = list(map(len, sequences))
        # Group similar lengths to limit padding, then restore the caller's row order.
        order = sorted(range(len(rows)), key=lengths.__getitem__)
        scores = self.head.weight.new_empty((len(rows), len(self.labels)), dtype=torch.float32)
        start = 0
        while start < len(order):
            # The longest row sets the padded width. A single valid row always fits
            # its own batch even when the batching budget is below max_length.
            end = start + 1
            while end < min(start + self.batch, len(order)):
                if lengths[order[end]] * (end - start + 1) > self.token_budget:
                    break
                end += 1
            indices = order[start:end]
            logits = self._forward([sequences[i] for i in indices])
            scores[indices] = logits.log_softmax(-1)
            start = end
        return scores, lengths

    def logprobs(self, rows: list[dict], memories: list[list[dict]]) -> torch.Tensor:
        """Return all 28 log probabilities per row without constructing a gradient graph."""
        return self._score(rows, memories)[0]

    def predict(self, rows: list[dict], memories: list[list[dict]]) -> list[dict]:
        scores, lengths = self._score(rows, memories)
        return [
            dict(id=row["id"], pred=self.labels[i], probs=probs, input_tokens=n)
            for row, i, probs, n in zip(rows, scores.argmax(-1).tolist(), scores.exp().tolist(),
                                        lengths, strict=True)
        ]
