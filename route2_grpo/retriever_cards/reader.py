"""The same card-aware retrieval and anonymous Reader input for learning and deployment."""
from __future__ import annotations

from ..emotion_memory.dataset import expected_score, utilities
from ..emotion_memory.rewards import active_indices
from .data import visible_text


def view(row, scenes, cards):
    return dict(id=row["id"], retrieved=[s["id"] for s in scenes], cards=[c["id"] for c in cards],
                text=visible_text(row, scenes, cards))


def read(reader, views):
    if not views:
        return
    results = reader.batch([(v["id"], v["text"]) for v in views])
    for v, result in zip(views, results, strict=True):
        if result["id"] != v["id"]:
            raise ValueError("Reader result for a different question")
        v.update(result)


class Feedback:
    """Optimize the same emotion utility as 061. Keep source hits for diagnosis only."""

    def __init__(self, corpus, reader):
        self.corpus, self.reader = corpus, reader
        self.utility = {uid: utilities(v, corpus.labels) for uid, v in corpus.votes.items()}

    def __call__(self, rows, groups):
        audit, views = [], []
        for row, group in zip(rows, groups, strict=True):
            candidates = []
            for rec in group:
                if not rec["valid"]:
                    candidates.append(None)
                    continue
                hit = view(row, *self.corpus.search.retrieve(row, rec["query"]))
                views.append(hit)
                candidates.append(hit)
            audit.append(dict(id=row["id"], candidates=candidates))
        read(self.reader, views)
        for v in views:
            del v["text"]  # Archived in the full local Reader receipt.
            v["score"] = expected_score(v["probs"], self.utility[v["id"]])
            v["source_hit"] = bool(set(v["retrieved"]) & set(self.corpus.votes[v["id"]]["sources"]))
        for record in audit:
            values = [c["score"] if c else None for c in record["candidates"]]
            record.update(rewards=values, active=active_indices(values))
        return audit
