"""Teacher and split checks. No model, generation or scoring in this module."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .actions import THINKING, sft_tokens
from .supplement import ROLES, load_teachers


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
                                     "labels.json", "test.jsonl")}
    files.update(load(data / "teachers.json")["output_sha256"])
    for name, digest in files.items():
        if sha(data / name) != digest:
            raise ValueError(f"Input changed: {name}")
    # Check teacher actions and required Retriever reasons before loading a tokenizer.
    teachers, problems = {}, []
    for role in ROLES:
        try:
            teachers[role] = load_teachers(data, role)
        except (ValueError, KeyError, OSError) as exc:
            problems.append(f"{role}: {exc}")
            continue
        path = data / f"{role}_reasons.jsonl"
        if THINKING[role] and path.exists():
            files[path.name] = sha(path)
    if problems:
        raise ValueError("Teacher data incomplete. See 补标.md\n" + "\n".join(problems))
    return files, teachers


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
    return labels, scenes, train, targets


def encode_teachers(tok, teachers, scenes, train, limits, context):
    """The token-level boundary and reason round trip are checked on every SFT example."""
    from .generation import Turn

    examples, audit = {}, {}
    for role, source in (("writer", scenes), ("retriever", train)):
        by_id = {r["id"]: r for r in source}
        turns = []
        for uid, target in teachers[role].items():
            try:
                prompt, response = sft_tokens(tok, role, by_id[uid], target["reason"], target["final"])
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{role} {uid}: {exc}") from exc
            if len(prompt) + max(len(response), limits[role]) > context:
                raise ValueError(f"Context overflow for {role} {uid}. The scene will not be truncated.")
            if len(response) > limits[role]:
                raise ValueError(f"{uid}: teacher requires {len(response)} tokens; raise --{role}-tokens")
            turns.append(Turn(prompt, response))
        examples[role] = turns
        audit[role] = dict(rows=len(turns), thinking=THINKING[role],
                           supervised_reasons=len(turns) if THINKING[role] else 0,
                           max_prompt=max(len(t.prompt) for t in turns),
                           max_response=max(len(t.response) for t in turns))
    return examples, audit
