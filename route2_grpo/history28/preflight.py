"""Teacher and split checks. No model, generation or scoring in this module."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

from .actions import sft_tokens
from .data import INVENTORY, read_votes
from .supervision import ROLES, load_teachers


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(data: Path):
    frozen = load(data / "manifest.json")["output_sha256"]
    files = {k: frozen[k] for k in ("scenes.jsonl", "train.jsonl", "train_labels.jsonl",
                                     "labels.json", "test.jsonl", "test_labels.jsonl")}
    files.update(load(data / "teachers.json")["output_sha256"])
    for name, digest in files.items():
        if sha(data / name) != digest:
            raise ValueError(f"Input changed: {name}")
    files["manifest.json"] = sha(data / "manifest.json")
    return files, {role: load_teachers(data, role) for role in ROLES}


def local_targets(data, votes, labels):
    """Join the frozen 058 training IDs to the original ballots when needed."""
    # The original 058 export only projected sol_local for test. Read the pinned
    # training ballots in place, without rebuilding the split or opening test votes.
    if not any("sol_local" in r for r in votes):
        relative = INVENTORY / "train" / "votes.jsonl"
        path = data.parent.parent / relative
        if sha(path) != load(data / "manifest.json")["source_sha256"][str(relative)]:
            raise ValueError("Training ballot checksum mismatch")
        source = read_votes(path, labels)
        if source.keys() != {r["id"] for r in votes} or any(
                source[r["id"]]["sol"] != r["sol"] for r in votes):
            raise ValueError("Training ballot IDs or Sol history labels differ from 058")
        votes = source.values()
    return {r["id"]: None if r.get("sol_local") in (None, "abstain")
            else labels.index(r["sol_local"]) for r in votes}


def training_data(data):
    labels = load(data / "labels.json")
    if len(labels) != 28 or len(set(labels)) != 28:
        raise ValueError("Expected the frozen 28-label set")
    scenes = rows(data / "scenes.jsonl")
    train = rows(data / "train.jsonl")
    votes = rows(data / "train_labels.jsonl")
    targets = {r["id"]: labels.index(r["sol"]) for r in votes}
    if (len(scenes) != 3820 or any(s["order"] != i for i, s in enumerate(scenes))
            or len(train) != 1353 or len(votes) != len(train) or len(targets) != len(train)
            or len({r["episode"] for r in train}) != 181
            or targets.keys() != {r["id"] for r in train}):
        raise ValueError("Unexpected scene order, training split or supervision")
    return labels, scenes, train, targets, local_targets(data, votes, labels)


def reward_folds(train, seed=42) -> dict[str, str]:
    """Assign intact policy-training episodes to three folds balanced by question count."""
    episode_by_id = {r["id"]: r["episode"] for r in train}
    if len(episode_by_id) != len(train):
        raise ValueError("Duplicate policy question ID")
    sizes = Counter(episode_by_id.values())
    if len(sizes) < 3:
        raise ValueError("Three reward folds require at least three distinct episodes")
    episodes = sorted(sizes)
    # Fix the tie order before processing the largest episodes first.
    Random(seed).shuffle(episodes)
    loads = dict.fromkeys(("A", "B", "C"), 0)
    fold_by_episode = {}
    for episode in sorted(episodes, key=sizes.__getitem__, reverse=True):
        fold = min(loads, key=loads.__getitem__)
        fold_by_episode[episode] = fold
        loads[fold] += sizes[episode]
    return {uid: fold_by_episode[episode_by_id[uid]] for uid in sorted(episode_by_id)}


def load_reader_aux(data, labels, train):
    """Load the original 339 questions for Reader SFT, using only Sol's history vote."""
    visible = ("id", "episode", "order", "context", "target")
    aux = [{field: r[field] for field in visible} for r in rows(data / "test.jsonl")]
    votes = rows(data / "test_labels.jsonl")
    targets = {r["id"]: labels.index(r["sol"]) for r in votes}
    ids = {r["id"] for r in aux}
    episodes = {r["episode"] for r in aux}
    if (len(aux) != 339 or len(ids) != 339 or len(episodes) != 45
            or len(votes) != len(targets) or ids != targets.keys()
            or any(r["id"].partition("_")[0] != r["episode"] for r in aux)
            or ids.intersection(r["id"] for r in train)
            or episodes.intersection(r["episode"] for r in train)):
        raise ValueError("Unexpected Reader auxiliary IDs, episode split or supervision")
    return aux, targets


def encode_teachers(tok, teachers, scenes, train, limits, context):
    """Check that only final action tokens and one EOS are supervised."""
    from .generation import Turn

    examples, audit = {}, {}
    for role, source in (("writer", scenes), ("retriever", train)):
        by_id = {r["id"]: r for r in source}
        turns = []
        for uid, target in teachers[role].items():
            try:
                prompt, response = sft_tokens(tok, role, by_id[uid], target["final"])
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{role} {uid}: {exc}") from exc
            if len(prompt) + max(len(response), limits[role]) > context:
                raise ValueError(f"Context overflow for {role} {uid}. The scene will not be truncated.")
            if len(response) > limits[role]:
                raise ValueError(f"{uid}: teacher requires {len(response)} tokens; raise --{role}-tokens")
            turns.append(Turn(prompt, response))
        examples[role] = turns
        audit[role] = dict(rows=len(turns), thinking=False, supervised_reasons=0,
                           max_prompt=max(len(t.prompt) for t in turns),
                           max_response=max(len(t.response) for t in turns))
    return examples, audit
