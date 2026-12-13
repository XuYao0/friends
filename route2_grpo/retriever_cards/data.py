"""Frozen 058 questions, 062 tool calls, 061 final Writer and 023 anonymous cards."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from ..emotion_memory.dataset import reader_text
from ..history28.preflight import load, rows, sha
from ..history28.retrieval import Index, _normalize, _search_action, parse_query

BANK = "b926b458990a007d4dbd28f5f3aef3704f8779969cd6d5f5ecb77afda283a0ba"
CARDS = "55f57f997ad3ca7f3d3c46af64f4831dd5acf609d514fbb0a3c36d80dce2925b"
TEACHERS = "02f50142964a96ea87dce611008d76177a5118ece1815ea23bd60966778eff95"


class Search(Index):
    def __init__(self, scenes, bank, cards):
        super().__init__(scenes, bank)
        self.cards = {c["id"]: c for c in cards}
        if len(cards) != len(self.cards):
            raise ValueError("Repeated character card ID")

    @lru_cache(maxsize=10)
    def _visible(self, season):
        # Resolve aliases only after selecting the most recent past card per person.
        latest = {}
        for c in sorted(self.cards.values(), key=lambda c: c["season_end"]):
            if c["season_end"] < season:
                latest[_normalize(c["character"])] = c
        names = {name: c["id"] for name, c in latest.items()}
        aliases = defaultdict(set)
        for c in latest.values():
            for alias in c["aliases"]:
                aliases[_normalize(alias)].add(c["id"])
        for name, ids in aliases.items():
            if len(ids) == 1:
                names.setdefault(name, next(iter(ids)))
        return names

    def retrieve(self, row, query):
        if query is None:
            return [], []
        action = _search_action(query)
        people = set(map(_normalize, action["people"]))
        terms = people.union(map(_normalize, action["keywords"]))
        # Two independent top-3 lists. An overlap is displayed once, without backfill.
        ranks = (self._top((terms, (), ()), row["order"], scope, 3)
                 for scope in (row["episode"], None))
        orders = dict.fromkeys(rank[-1] for group in ranks for rank in group)
        scenes = [dict(self._meta[o], text=self._texts[o]) for o in orders]
        visible = self._visible(int(row["episode"][1:3]))
        ids = sorted({visible[p] for p in people if p in visible})
        return scenes, [self.cards[cid] for cid in ids]


def visible_text(row, scenes, cards):
    text = reader_text(row, scenes)
    if not cards:
        return text
    season = int(row["episode"][1:3])
    if any(c["season_end"] >= season for c in cards):
        raise ValueError("Character card from an unfinished season")
    # Omit the archive heading. Retain the season and all human-readable fields.
    body = "\n\n".join(c["text"].split("\n", 1)[-1] for c in cards)
    return f"Character background:\n{body}\n\n{text}"


class Corpus:
    """Loading the training inputs never opens test questions, answers or votes."""

    def __init__(self, experiment):
        root = experiment.parent
        self.data = next(root.glob("058_Friends*/data"))
        new = next(root.glob("062_Friends*/"))
        bank = next(root.glob("061_Friends*/server_result/main/bank/memories.json"))
        manifest = load(self.data / "manifest.json")
        teachers = load(new / "teachers.json")
        key = "Friends_history_051_057/train/votes.jsonl"
        self.hashes = {}

        def verify(path, digest):
            if sha(path) != digest:
                raise ValueError(f"063 input mismatch: {path}")
            self.hashes[str(path.relative_to(root))] = digest

        for name in ("train.jsonl", "scenes.jsonl", "labels.json"):
            verify(self.data / name, manifest["output_sha256"][name])
        if (teachers["train_sha256"] != manifest["output_sha256"]["train.jsonl"]
                or teachers["output_sha256"]["retriever_sft.jsonl"] != TEACHERS):
            raise ValueError("062 teachers belong to a different training set")
        verify(root / key, manifest["source_sha256"][key])
        verify(new / "retriever_sft.jsonl", TEACHERS)
        verify(bank, BANK)
        verify(experiment / "cards.json", CARDS)
        self.labels = load(self.data / "labels.json")
        self.train = rows(self.data / "train.jsonl")
        self.votes = {v["id"]: v for v in rows(root / key)}
        demos = rows(new / "retriever_sft.jsonl")
        self.teachers = {r["id"]: r for r in demos}
        if (len(self.train) != 1353 or len(self.votes) != len(self.train)
                or self.votes.keys() != {r["id"] for r in self.train}
                or [r["id"] for r in demos] != [r["id"] for r in self.train]
                or any(parse_query(r["final"])["action"] != "search_memory" for r in demos)):
            raise ValueError("Expected one 062 search per training question in source order")
        memories = {sid: m["summary"] for sid, m in load(bank).items()}
        self.search = Search(rows(self.data / "scenes.jsonl"), memories, load(experiment / "cards.json"))
        print("063 training", len(self.train), "tool calls,", len(self.search._texts),
              "frozen scenes,", len(self.search.cards), "frozen cards", flush=True)


def replay(corpus):
    """Exercise all teachers through the deployment search before reserving GPU time."""
    covered = total = hits = 0
    for row in corpus.train:
        uid = row["id"]
        query = parse_query(corpus.teachers[uid]["final"])
        scenes, cards = corpus.search.retrieve(row, query)
        visible_text(row, scenes, cards)
        hits += bool({s["id"] for s in scenes}.intersection(corpus.votes[uid]["sources"]))
        covered += bool(cards)
        total += len(cards)
    stats = dict(source_hits=hits, questions_with_cards=covered, cards=total)
    print("063 teacher replay", stats, flush=True)
    return stats
