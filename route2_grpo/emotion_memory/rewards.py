"""One bounded downstream score, with different interventions on writing and search."""
from __future__ import annotations

from statistics import fmean

from .dataset import GAP, expected_score, reader_text, shift, utilities, writer_views


def active_indices(values, gap=GAP):
    positions = [i for i, v in enumerate(values) if v is not None]
    if len(positions) < 2:
        return []
    scores = [values[i] for i in positions]
    return positions if max(scores) - min(scores) >= gap else []


class Feedback:
    def __init__(self, reader, labels, train, votes, index, *, pairs=None, background=None):
        self.reader = reader
        self.questions = {q["id"]: q for q in train}
        self.utilities = {uid: utilities(votes[uid], labels) for uid in self.questions}
        self.shift = {uid: shift(votes[uid]) for uid in self.questions}
        self.index, self.pairs, self.background = index, pairs, background

    def __call__(self, rows, groups):
        requests, targets, audit = [], [], []

        def add(q, hits):
            # Labels and source annotations are kept outside the Reader request.
            requests.append((q["id"], reader_text(q, hits)))
            view = {"retrieved": [m["id"] for m in hits]}
            targets.append(view)
            return view

        for row, group in zip(rows, groups, strict=True):
            uid = row["id"]
            if self.pairs is None:
                candidates = [add(row, self.index.search(row, a["query"])) if a["valid"] else None
                              for a in group]
                audit.append(dict(id=uid, candidates=candidates))
            else:
                questions = []
                for qid in self.pairs[uid]:
                    q = self.questions[qid]
                    # In 101 the pairing directly supplies the only candidate scene.
                    if self.index is None and self.background is None:
                        other = []
                    else:
                        query = self.background[qid]["query"]
                        other = self.index.search(q, query) if query is not None else []
                    views = writer_views(row, q, ["SKIP"] + [a["summary"] for a in group], other)
                    skip = add(q, views[0])
                    candidates = [add(q, v) if a["valid"] else None
                                  for v, a in zip(views[1:], group, strict=True)]
                    questions.append(dict(id=qid, changed=self.shift[qid], skip=skip,
                                          candidates=candidates))
                audit.append(dict(id=uid, questions=questions))

        for (uid, _), view, result in zip(requests, targets, self.reader.batch(requests), strict=True):
            if result["id"] != uid:
                raise ValueError("Reader returned an unrelated question")
            view.update(result, score=expected_score(result["probs"], self.utilities[uid]))

        for record in audit:
            if self.pairs is None:
                values = [c["score"] if c else None for c in record["candidates"]]
            else:
                qs = record["questions"]
                # SKIP is an audit baseline. It is never injected as a sampled policy action.
                for q in qs:
                    q["delta"] = [None if c is None else c["score"] - q["skip"]["score"]
                                  for c in q["candidates"]]
                values = [fmean(c["score"] for c in column) if all(column) else None
                          for column in zip(*(q["candidates"] for q in qs), strict=True)]
            record["rewards"] = values
            record["active"] = active_indices(values)
        return audit
