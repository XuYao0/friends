"""Use the Reader that held out each GRPO question's episode."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from .reader import Reader


class FoldScorer:
    """One frozen base with three independent LoRAs and classification heads.

    The supplied Reader already has fold A's checkpoint loaded as PEFT's default
    adapter. A fold name identifies the questions excluded from that Reader's SFT.
    """

    def __init__(self, reader: Reader, adapters: dict[str, Path], fold_by_id: dict[str, str]):
        if set(adapters) != {"A", "B", "C"} or set(fold_by_id.values()) - adapters.keys():
            raise ValueError("Expected A/B/C Reader checkpoints and a known fold for every question")
        self.reader = reader
        self.model, self.head, self.device = reader.model, reader.head, reader.device
        self.fold_by_id = dict(fold_by_id)
        self.head_states = {}
        self.active_fold = None
        for fold, path in adapters.items():
            if fold != "A":
                self.model.load_adapter(str(path), adapter_name=fold, is_trainable=False,
                                        torch_device=str(self.device), local_files_only=True)
            self.head_states[fold] = load_file(str(path / "head.safetensors"), device=str(self.device))
        self.freeze()

    def freeze(self) -> FoldScorer:
        self.reader.freeze()
        return self

    def _select(self, fold: str) -> None:
        if self.active_fold == fold:
            return
        self.model.set_adapter("default" if fold == "A" else fold)
        # PEFT may re-enable gradients on a selected adapter.
        self.freeze()
        self.head.load_state_dict(self.head_states[fold])
        self.active_fold = fold

    @torch.no_grad()
    def logprobs(self, rows: list[dict], memories: list[list[dict]]) -> torch.Tensor:
        if len(rows) != len(memories):
            raise ValueError("Expected one memory input per Reader question")
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            uid = row["id"]
            if uid not in self.fold_by_id:
                raise ValueError(f"No held-out Reader assigned to question {uid}")
            groups[self.fold_by_id[uid]].append(i)
        scores = torch.empty((len(rows), len(self.reader.labels)), device=self.device, dtype=torch.float32)
        for fold, positions in groups.items():
            self._select(fold)
            scores[positions] = self.reader.logprobs([rows[i] for i in positions],
                                                     [memories[i] for i in positions])
        return scores
