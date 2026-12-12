"""Shared data and scoring rules. Training does not open test targets or test ballots."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isfinite
from random import Random
from statistics import fmean

from ..history28.preflight import load, rows, sha
from ..history28.retrieval import parse_query
from ..history28.supervision import load_teachers

SEED = 42
GAP = 0.01
JUDGES = ("sol", "gemini")


def shift(vote):
    """Compare the two primary-vote multisets. Swapping voters is no change."""
    local, history = ([vote[mode][judge]["primary"] for judge in JUDGES]
                      for mode in ("local", "history"))
    if "abstain" in local + history:
        return None
    return sorted(local) != sorted(history)


def utilities(vote, labels):
    """One reciprocal rank per voter, averaged over the valid history ballots."""
    scores = []
    for judge in JUDGES:
        ballot = vote["history"][judge]
        if ballot["primary"] == "abstain":
            continue
        ranked = [ballot["primary"], *ballot["secondary"]]
        if len(set(ranked)) != len(ranked) or not set(ranked) <= set(labels):
            raise ValueError(f"Invalid ballot {vote['id']} {judge}")
        scores.append({label: 1 / rank for rank, label in enumerate(ranked, start=1)})
    if not scores:
        raise ValueError(f"Missing history votes for {vote['id']}")
    return [fmean(s.get(y, 0.) for s in scores) for y in labels]


def expected_score(probs, utility):
    if any(not isfinite(p) or not 0 <= p <= 1 for p in probs) or abs(fsum(probs) - 1) > 1e-5:
        raise ValueError("Invalid Reader probabilities")
    return fsum(p * v for p, v in zip(probs, utility, strict=True))


def make_pairs(scenes, questions, votes, *, random_pairs=False):
    """Use sources solely as training edges, never as a returned memory."""
    by_id = {s["id"]: s for s in scenes}
    train_episodes = {r["episode"] for r in questions}
    groups = defaultdict(lambda: {True: [], False: []})
    for row in questions:
        uid = row["id"]
        moved = shift(votes[uid])
        if moved is None:
            continue
        for sid in set(votes[uid]["sources"]):
            s = by_id.get(sid)
            if s and s["episode"] in train_episodes and s["order"] < row["order"]:
                groups[sid][moved].append(uid)
    pairs = {}
    for sid in sorted(groups):
        g = groups[sid]
        if not (g[True] and g[False]):
            continue
        rng = Random(f"061/{SEED}/{sid}")
        pairs[sid] = (rng.sample(sorted(g[True] + g[False]), 2) if random_pairs else
                      [rng.choice(sorted(g[True])), rng.choice(sorted(g[False]))])
    return pairs


def inputs(data, *, random_pairs=False):
    manifest = load(data / "manifest.json")
    hashes = {}
    for file in ("train.jsonl", "labels.json", "scenes.jsonl", "writer_sft.jsonl", "retriever_sft.jsonl"):
        hashes[file] = sha(data / file)
        source = load(data / "teachers.json") if "_sft." in file else manifest
        if hashes[file] != source["output_sha256"][file]:
            raise ValueError(f"058 checksum mismatch: {file}")
    key = "Friends_history_051_057/train/votes.jsonl"
    path = data.parent.parent / key
    hashes[key] = sha(path)
    if hashes[key] != manifest["source_sha256"][key]:
        raise ValueError("Training ballots differ from frozen 058 split")
    labels = load(data / "labels.json")
    scenes = rows(data / "scenes.jsonl")
    train = rows(data / "train.jsonl")
    votes = {v["id"]: v for v in rows(path)}
    if (len(set(labels)) != len(labels) or len(labels) != 28 or
            len(scenes) != 3820 or len({s["id"] for s in scenes}) != len(scenes) or
            any(s["order"] != i for i, s in enumerate(scenes)) or
            len(train) != 1353 or len(votes) != len(train) or votes.keys() != {q["id"] for q in train}):
        raise ValueError("Unexpected training corpus")
    teachers = {role: load_teachers(data, role) for role in ("writer", "retriever")}
    teachers["retriever"] = {uid: t for uid, t in teachers["retriever"].items()
                             if parse_query(t["final"])["action"] == "search_memory"}
    pairs = make_pairs(scenes, train, votes, random_pairs=random_pairs)
    if (len(teachers["writer"]), len(teachers["retriever"]), len(pairs)) != (2837, 816, 384):
        raise ValueError("Unexpected teacher counts or scene pairing")
    print("061 training:", len(train), "questions, shifts", dict(Counter(map(shift, votes.values()))),
          "writer pairs", len(pairs), "search demonstrations", len(teachers["retriever"]), flush=True)
    return labels, scenes, train, teachers, votes, pairs, hashes


def reader_text(row, memories):
    """Anonymous past only. No questions, votes or source IDs from other examples."""
    if any(m["order"] >= row["order"] for m in memories):
        raise ValueError("Non-past memory")
    if len({m["id"] for m in memories}) != len(memories):
        raise ValueError("Duplicate scene")
    accounts = "\n\n".join(m["text"] for m in sorted(memories, key=lambda x: x["order"]))
    prefix = f"Earlier scenes:\n{accounts}\n\n" if accounts else ""
    return (prefix + "Dialogue before the target:\n" + "\n".join(row["context"])
            + "\n\nTarget utterance:\n" + row["target"])


def writer_views(scene, row, summaries, background):
    """Reserve one position for the same scene across candidates, holding all else fixed."""
    if scene["order"] >= row["order"]:
        raise ValueError("Writer needs a later utterance")
    fixed = [m for m in background if m["id"] != scene["id"]][:2]
    return [fixed if text == "SKIP" else
            [*fixed, {"id": scene["id"], "order": scene["order"], "text": text}]
            for text in summaries]
