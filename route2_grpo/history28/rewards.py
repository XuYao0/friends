"""Emotion contrastive rewards from the same frozen Reader distribution per memory."""
from __future__ import annotations

from copy import deepcopy
import json
from math import fsum, isfinite
from pathlib import Path

import torch


class _ReaderBatch:
    """Share scores across a whole policy batch, preserving each retrieval for audit."""

    def __init__(self):
        self.unique = {}
        self.views = []

    def add(self, row, cards):
        if any(c["order"] >= row["order"] for c in cards):
            raise ValueError(f"Same or future scene returned for {row['id']}")
        # Match Reader.encode exactly. Different queries, scene IDs and even card
        # boundaries can yield the same visible text.
        memory = "\n".join(c["text"] for c in cards) or "(none)"
        key = (row["id"], row["target"], tuple(row["context"]), memory)
        if key not in self.unique:
            self.unique[key] = (len(self.unique), row, cards)
        view = dict(reader_input=self.unique[key][0], retrieved=[c["id"] for c in cards])
        self.views.append(view)
        return view

    @torch.no_grad()
    def score(self, reader, targets, local_targets, contrast_lambda):
        if not self.unique:
            return
        if reader.model.training or reader.head.training:
            raise ValueError("Reader and classification head must remain in eval mode")
        rows = [row for _, row, _ in self.unique.values()]
        memories = [cards for _, _, cards in self.unique.values()]
        logp = reader.logprobs(rows, memories)
        if logp.shape != (len(rows), 28):
            raise ValueError("Expected one 28-class Reader output per unique input")
        # Reader.logprobs already applies log_softmax. The local vote selects
        # a second column in the same distribution, even when the action is SKIP.
        history = [targets[row["id"]] for row in rows]
        local = [local_targets.get(row["id"]) for row in rows]
        columns = [(gold, gold if rival is None else rival)
                   for gold, rival in zip(history, local, strict=True)]
        selected = logp.gather(1, torch.tensor(columns, device=logp.device)).tolist()
        scores = []
        for label, (log_h, log_l) in zip(local, selected, strict=True):
            # Gathering the history column twice gives zero margin for a missing vote.
            penalty = contrast_lambda * max(0.0, log_l - log_h)
            reward = log_h - penalty
            if not all(map(isfinite, (log_h, log_l, reward))):
                raise ValueError("Nonfinite Reader reward")
            scores.append(dict(logp=log_h, local_logp=None if label is None else log_l,
                               penalty=penalty, reward=reward))
        for view in self.views:
            view.update(scores[view["reader_input"]])


class _Reward:
    def __init__(self, reader, index, targets: dict[str, int], audit_path: Path, *,
                 local_targets: dict[str, int | None] | None = None, contrast_lambda: float = 1.0):
        if any(type(y) is not int or not 0 <= y < 28 for y in targets.values()):
            raise ValueError("Training targets must be integer class IDs in [0, 28)")
        self.local_targets = dict(local_targets or {})
        if not self.local_targets.keys() <= targets.keys():
            raise ValueError("Local votes must belong to training questions")
        if any(y is not None and (type(y) is not int or not 0 <= y < 28)
               for y in self.local_targets.values()):
            raise ValueError("Local votes must be integer class IDs in [0, 28) or None")
        if not isfinite(contrast_lambda) or contrast_lambda < 0:
            raise ValueError("contrast_lambda must be finite and nonnegative")
        self.contrast_lambda = contrast_lambda
        self.reader = reader.freeze()
        self.index = index
        self.targets = dict(targets)
        self.audit_path = audit_path
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.write_text("", encoding="utf-8")
        self.calls = 0

    def _question(self, uid):
        record = {"id": uid}
        if hasattr(self.reader, "fold_by_id"):
            record["reader_fold"] = self.reader.fold_by_id[uid]
        return record

    def _record(self, groups):
        self.calls += 1
        with self.audit_path.open("a", encoding="utf-8") as log:
            for group in groups:
                record = dict(batch=self.calls, contrast_lambda=self.contrast_lambda, **group)
                print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=log)
        return [g["rewards"] for g in groups]


class RetrievalReward(_Reward):
    """Score actual hits, including an empty result, without sending policy text to Reader."""

    def __call__(self, items: list[dict], actions: list[list[dict]]) -> list[list[float]]:
        batch, groups = _ReaderBatch(), []
        for row, queries in zip(items, actions, strict=True):
            uid = row["id"]
            if uid not in self.targets or not queries:
                raise ValueError(f"Expected a training question and nonempty action group: {uid}")
            candidates = [batch.add(row, self.index.search(row, query)) for query in queries]
            groups.append(dict(self._question(uid), queries=queries, candidates=candidates))
        batch.score(self.reader, self.targets, self.local_targets, self.contrast_lambda)
        for group in groups:
            group["rewards"] = [c["reward"] for c in group["candidates"]]
        return self._record(groups)


class WriterReward(_Reward):
    """Replace one SFT summary at a time and compare against omitting that scene."""

    def __init__(self, reader, index, targets: dict[str, int], audit_path: Path, *,
                 pairs: dict[str, list[dict]], queries: dict[str, dict], train_episodes: set[str],
                 local_targets: dict[str, int | None] | None = None, contrast_lambda: float = 1.0):
        if not queries.keys() <= targets.keys():
            raise ValueError("Cached queries must belong to training questions")
        for sid, future in pairs.items():
            scene = index.scenes.get(sid)
            if scene is None or scene["episode"] not in train_episodes:
                raise ValueError(f"Writer source must be a training scene: {sid}")
            if not future or len({r["id"] for r in future}) != len(future):
                raise ValueError(f"Expected distinct, nonempty future questions for {sid}")
            for row in future:
                if (row["id"] not in queries or row["episode"] not in train_episodes
                        or row["order"] <= scene["order"]):
                    raise ValueError(f"Expected a later training question with cached query: {sid}, {row['id']}")
        super().__init__(reader, index, targets, audit_path, local_targets=local_targets,
                         contrast_lambda=contrast_lambda)
        self.pairs = deepcopy(pairs)
        self.queries = deepcopy(queries)

    def __call__(self, items: list[dict], actions: list[list[str]]) -> list[list[float]]:
        batch, groups = _ReaderBatch(), []
        for scene, summaries in zip(items, actions, strict=True):
            sid = scene["id"]
            if (sid not in self.pairs or not summaries or
                    any(scene[k] != self.index.scenes[sid][k] for k in ("order", "episode"))):
                raise ValueError(f"Expected a paired training scene and nonempty action group: {sid}")
            questions = []
            for row in self.pairs[sid]:
                query = self.queries[row["id"]]
                # The cached query and all other SFT summaries stay identical.
                # SKIP still allows other scenes to move up into the top three.
                views = {}
                for text in dict.fromkeys(["SKIP", *summaries]):
                    hits = self.index.search(row, query, replace=(sid, text))
                    views[text] = batch.add(row, hits)
                questions.append(dict(self._question(row["id"]), query=query, skip=views["SKIP"],
                                      candidates=[views[text] for text in summaries]))
            groups.append(dict(scene_id=sid, summaries=summaries, questions=questions))
        batch.score(self.reader, self.targets, self.local_targets, self.contrast_lambda)
        for group in groups:
            questions = group["questions"]
            for q in questions:
                q["delta_logp"] = [c["logp"] - q["skip"]["logp"] for c in q["candidates"]]
                q["delta_reward"] = [c["reward"] - q["skip"]["reward"] for c in q["candidates"]]
            group["rewards"] = [fsum(column) / len(questions)
                                for column in zip(*(q["delta_reward"] for q in questions), strict=True)]
        return self._record(groups)
