"""059 search actions, literal retrieval over earlier memories and writer pairing."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from heapq import nlargest
import json
from random import Random
import re
from unicodedata import name


_CONTROL = re.compile(r"<\||\|>|<\s*/?\s*(?:think|tool_call|tool_response)\b|"
                      r"</?[a-zA-Z_][^>]*>|[\x00-\x08\x0b\x0c\x0e-\x1f]|```", re.I)
_SKIP = re.compile(r"\bSKIP\b|(?im:^\s*s\s*k\s*i\s*p\s*[:.!?\-]*\s*$)")


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field in search action")
    return obj


def _search_action(obj: dict) -> dict:
    if (not isinstance(obj, dict) or obj.keys() != {"action", "people", "keywords"}
            or obj["action"] != "search_memory"):
        raise ValueError("Expected the 059 search_memory action")
    result = {"action": "search_memory"}
    for key, limit in (("people", 4), ("keywords", 6)):
        values = obj[key]
        if (not isinstance(values, list) or len(values) > limit
                or any(not isinstance(v, str) or not v.strip() or _CONTROL.search(v) for v in values)):
            raise ValueError(f"Expected at most {limit} nonempty strings in {key}")
        result[key] = [v.strip() for v in values]
    if not result["people"] and not result["keywords"]:
        raise ValueError("A search must specify at least one person or keyword")
    return result


def parse_query(text: str) -> dict:
    """Parse recall_sft_train.jsonl output. Only the bare token SKIP bypasses search."""
    if not isinstance(text, str):
        raise ValueError("Expected a text action")
    if text.strip() == "SKIP":
        return {"action": "SKIP"}
    return _search_action(json.loads(text, object_pairs_hook=_unique_fields))


def parse_summary(text: str) -> str:
    """Keep free English prose intact. A skip must be the entire response."""
    if not isinstance(text, str) or not (text := text.strip()):
        raise ValueError("Expected a nonempty summary or SKIP")
    if text == "SKIP":
        return text
    if (_CONTROL.search(text) or _SKIP.search(text) or text.startswith(("{", "["))
            or not re.search("[A-Za-z]", text)
            or any(c.isalpha() and "LATIN" not in name(c, "") for c in text)):
        raise ValueError("Expected free English summary text or bare SKIP")
    return text


_WORD = re.compile(r"\w+")
_PART = re.compile(r"\w+(?:'\w+)*")
# Only fallback fragments are filtered. Preserve explicit phrases, words and names.
_FUNCTION_WORDS = frozenset("""
    a an the this that these those it its he him his she her hers they them their
    theirs we us our you your i me my who whose whom when where which what how why
    in of for on at to with from by about into as and or but if is are was were be
    been being do does did has have had would should could will can
""".split())


def _normalize(text: str) -> str:
    return " ".join(text.casefold().replace("’", "'").split())


def _terms(query: dict) -> tuple[frozenset[str], ...]:
    """Use only generated text. A multiword keyword can also match in parts."""
    action = _search_action(query)
    keywords = frozenset(map(_normalize, action["keywords"]))
    parts = frozenset(w for k in keywords if " " in k for w in _PART.findall(k)
                      if w not in _FUNCTION_WORDS)
    return keywords, parts, frozenset(map(_normalize, action["people"]))


@lru_cache(maxsize=4096)
def _literal(term: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")


def _rank(counts, order):
    # Count distinct terms, never occurrences. No corpus statistics enter the score.
    complete, parts, people = counts
    return complete, parts + people, people, order


class Index:
    """Immutable scene bank. Order is globally unique and resolves every score tie."""

    def __init__(self, scenes: list[dict], bank: dict[str, str], *, _script=False):
        self.scenes = {s["id"]: {k: s[k] for k in ("id", "episode", "order")} for s in scenes}
        self._meta = {s["order"]: s for s in self.scenes.values()}
        if len(self.scenes) != len(scenes) or len(self._meta) != len(scenes):
            raise ValueError("Duplicate scene id or order")
        if bank.keys() != self.scenes.keys():
            raise ValueError("Memory bank must cover exactly the source scene ids")
        self._texts = {}
        self._normalized = {}
        self._postings = defaultdict(list)
        for order in sorted(self._meta):
            text = bank[self._meta[order]["id"]]
            if not _script:
                text = parse_summary(text)
                if text == "SKIP":
                    continue
            self._texts[order] = text
            body = self._normalized[order] = _normalize(text)
            for word in set(_WORD.findall(body)):
                self._postings[word].append(order)
        self._written = sorted(self._texts)
        self._cached_top = lru_cache(maxsize=2048)(self._top)

    @classmethod
    def from_scenes(cls, scenes: list[dict]) -> Index:
        """Pairing only. Full screenplay text is data, never a writer response."""
        return cls(scenes, {s["id"]: "\n".join(s["lines"]) for s in scenes}, _script=True)

    def _matching(self, term, before, episode):
        # A literal hit must contain each of its words. Start at the shortest
        # eligible posting list and check the complete, escaped expression.
        lists = (self._postings.get(w, ()) for w in _WORD.findall(term))
        orders = min(lists, key=lambda xs: bisect_left(xs, before), default=self._written)
        pattern = None if _WORD.fullmatch(term) else _literal(term)
        for order in orders[:bisect_left(orders, before)]:
            if episode is not None and self._meta[order]["episode"] != episode:
                continue
            if pattern is None or pattern.search(self._normalized[order]):
                yield order

    def _top(self, terms, before, episode, count):
        scores = defaultdict(lambda: [0, 0, 0])
        for slot, group in enumerate(terms):
            for term in group:
                for order in self._matching(term, before, episode):
                    scores[order][slot] += 1
        return nlargest(count, (_rank(counts, order) for order, counts in scores.items()))

    def search(self, row: dict, query: dict, k: int = 3, *, same_episode: bool = False,
               replace: tuple[str, str] | None = None) -> list[dict]:
        if query == {"action": "SKIP"} or k <= 0:
            return []
        terms = _terms(query)
        before = row["order"]
        episode = row["episode"] if same_episode else None
        # Changing one card can promote at most one unchanged card from outside
        # the original top k. Reuse k+1 and score only the new text.
        ranked = self._cached_top(terms, before, episode, k + 1)
        changed, text = None, None
        if replace is not None:
            sid, summary = replace
            if sid not in self.scenes:
                raise ValueError(f"Unknown replacement scene: {sid}")
            changed = self.scenes[sid]["order"]
            if changed < before and (episode is None or self._meta[changed]["episode"] == episode):
                ranked = [rank for rank in ranked if rank[-1] != changed]
                text = parse_summary(summary)
                if text != "SKIP":
                    body = _normalize(text)
                    counts = [sum(bool(_literal(t).search(body)) for t in group) for group in terms]
                    if any(counts):
                        ranked.append(_rank(counts, changed))
                        ranked.sort(reverse=True)
        return [dict(self._meta[o], text=text if o == changed else self._texts[o])
                for *_, o in ranked[:k]]


def future_groups(scenes: list[dict], train: list[dict], queries: dict[str, dict],
                  limit: int = 2, seed: int = 42) -> dict[str, list[dict]]:
    """Match frozen training queries against earlier full training scenes.

    A broader pool than the reader's top three lets an unwritten scene earn
    credit. A pair only nominates a question for scoring, never a gold memory.
    """
    if limit <= 0 or not train:
        return {}
    ids = {r["id"] for r in train}
    if len(ids) != len(train) or queries.keys() != ids:
        raise ValueError("Expected one frozen query per distinct training row")
    episodes = {r["episode"] for r in train}
    index = Index.from_scenes([s for s in scenes if s["episode"] in episodes])
    matches = defaultdict(list)
    for row in sorted(train, key=lambda r: r["id"]):
        question = {k: row[k] for k in ("id", "episode", "order", "context", "target")}
        for hit in index.search(question, queries[row["id"]], k=12):
            matches[hit["id"]].append(question)
    return {sid: Random(f"{seed}:{sid}").sample(rows, min(limit, len(rows)))
            for sid, rows in matches.items()}
