"""Extractive scene memories and literal, strictly earlier-scene retrieval."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from heapq import nlargest
from random import Random
import re


_WORD = re.compile(r"\b[A-Za-z]+\b")
_STOP = frozenset("""
    a an and any all as at but by for from if in into of on or out so than that the
    then this these those to up with about just too more much very how what when
    where which who why there here now again well really right like even still
    am are be been being can could did do does don got get had has have is isn
    may might must should was were will would won ll re ve didn doesn wouldn
    he her hers him his it its me my our she their them they us we you your
    know say said think go going gonna want wanna look see come tell mean
    ah hey hi huh no oh ok okay uh um yeah yes sir mr ms mrs skip
""".split())


def _informative(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) > 1 and w not in _STOP]


def blocks(scene: dict) -> list[str]:
    """Center windows on evenly spaced nonempty lines, including both ends."""
    lines = scene["lines"]
    anchors = [i for i, line in enumerate(lines) if line.strip()]
    if len(anchors) > 8:
        anchors = [anchors[round(j * (len(anchors) - 1) / 7)] for j in range(8)]
    result = []
    for i in anchors:
        start, end = i, i + 1
        if i and len(lines[i - 1]) + 1 + len(lines[i]) <= 420:
            start -= 1
        if end < len(lines) and len("\n".join(lines[start:end + 1])) <= 420:
            end += 1
        # A single oversized line remains a literal prefix of the source.
        text = "\n".join(lines[start:end]).strip()[:420]
        if text not in result:
            result.append(text)
    return result


def _best(options: list[str]) -> int:
    return max(range(len(options)), key=lambda i: len(set(_informative(options[i]))), default=-1)


def static_choice(scene: dict) -> int:
    return _best(blocks(scene))


def _validate_unique(rows: list[dict]) -> None:
    for field in ("id", "order"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"duplicate scene {field}")


def cards_from_choices(scenes: list[dict], choices: dict[str, int] | None = None) -> list[dict]:
    _validate_unique(scenes)
    if choices is not None and choices.keys() != {s["id"] for s in scenes}:
        raise ValueError("choices must cover exactly the source scene ids")
    cards = []
    for scene in scenes:
        sid = scene["id"]
        options = blocks(scene)
        index = _best(options) if choices is None else choices[sid]
        if type(index) is not int or not -1 <= index < len(options):
            raise ValueError(f"invalid choice {index!r} for {sid}")
        if index != -1:
            cards.append({"id": sid, "order": scene["order"], "text": options[index]})
    return cards


def fixed_query(row: dict) -> str:
    """Use target terms first, then frequent local terms, breaking ties by recency."""
    terms = _informative(row["target"])
    local = Counter(w for line in reversed(row["context"]) for w in _informative(line))
    terms.extend(w for w, _ in local.most_common())
    return " ".join(list(dict.fromkeys(terms))[:6])


def parse_query(raw: str) -> str:
    """Only accept a plain list of English words separated by spaces or commas."""
    if not isinstance(raw, str) or len(raw) > 512:
        return ""
    raw = raw.strip()
    if not re.fullmatch(r"[A-Za-z]+(?:[ ,\t]+[A-Za-z]+)*", raw):
        return ""
    words = dict.fromkeys(_WORD.findall(raw.lower()))
    return "" if "skip" in words else " ".join(list(words)[:6])


class Index:
    """Rank by distinct word overlap, then by recency. No corpus-level weights."""

    def __init__(self, cards: list[dict]):
        _validate_unique(cards)
        self._cards = {c["order"]: c for c in cards}
        self._orders = sorted(self._cards)
        self._postings = defaultdict(list)
        for order in self._orders:
            for word in set(_WORD.findall(self._cards[order]["text"].lower())):
                self._postings[word].append(order)

    def search(self, row: dict, query: str, k: int = 3) -> list[dict]:
        scores = Counter()
        for word in parse_query(query).split():
            orders = self._postings.get(word, ())
            scores.update(orders[:bisect_left(orders, row["order"])])
        ranked = nlargest(k, scores, key=lambda order: (scores[order], order))
        return [self._cards[o] for o in ranked]

    def recent(self, row: dict, k: int = 3) -> list[dict]:
        end = bisect_left(self._orders, row["order"])
        return [self._cards[o] for o in reversed(self._orders[max(0, end - k):end])]

    def random(self, row: dict, k: int = 3, seed: int = 42) -> list[dict]:
        end = bisect_left(self._orders, row["order"])
        rng = Random(f"{seed}:{row.get('id', row['order'])}")
        positions = rng.sample(range(end), min(max(k, 0), end))
        return [self._cards[self._orders[i]] for i in positions]


def future_groups(scenes: list[dict], train: list[dict], *, limit: int = 2,
                  seed: int = 42) -> dict[str, list[dict]]:
    """Mine possible reward targets blind to labels, only within training episodes.

    Search the union of options so the initial writer cannot hide alternatives.
    Absence from this sample supplies no supervision.
    """
    if limit <= 0:
        return {}
    episodes = {row["episode"] for row in train}
    index = Index([{"id": s["id"], "order": s["order"], "text": "\n".join(blocks(s))}
                   for s in scenes if s["episode"] in episodes])
    matches = defaultdict(list)
    for row in sorted(train, key=lambda r: r["id"]):
        for card in index.search(row, fixed_query(row)):
            matches[card["id"]].append(row)
    return {sid: Random(f"{seed}:{sid}").sample(rows, min(limit, len(rows)))
            for sid, rows in matches.items()}
