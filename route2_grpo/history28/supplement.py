"""Load both action datasets and manage Retriever-only reason supplements."""

from __future__ import annotations

import argparse
import json
import secrets
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .actions import THINKING, validate_reason
from .retrieval import parse_query, parse_summary


ROLES = ("writer", "retriever")
ANSWER = {"qid", "action", "reason"}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _rows(path, fields, *, key="id", manifest=None):
    raw = path.read_bytes()
    if manifest:
        hashes = json.loads(manifest.read_bytes(), object_pairs_hook=_unique)["output_sha256"]
        if sha256(raw).hexdigest() != hashes.get(path.name):
            raise ValueError(f"SHA-256 mismatch for {path.name}")
    rows = {}
    for n, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line, object_pairs_hook=_unique)
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError(f"{path.name}:{n} expected only {sorted(fields)}")
        uid = row[key]
        if not isinstance(uid, str) or not uid.strip() or uid in rows:
            raise ValueError(f"{path.name}:{n} duplicate or invalid {key}")
        rows[uid] = row
    return rows


def _write(path, rows):
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _sources(data, role):
    if role not in ROLES:
        raise ValueError(f"Unknown role {role}")
    train = _rows(data / "train.jsonl", {"id", "episode", "order", "context", "target"},
                  manifest=data / "manifest.json")
    teachers = _rows(data / f"{role}_sft.jsonl", {"id", "final", "reason"},
                     manifest=data / "teachers.json")
    if not teachers or any(uid.partition("_")[0] != r["episode"] for uid, r in train.items()):
        raise ValueError("Empty teachers or inconsistent training episode")
    if role == "writer":
        scenes = _rows(data / "scenes.jsonl", {"id", "episode", "order", "lines"},
                       manifest=data / "manifest.json")
        episodes = {r["episode"] for r in train.values()}
        if any(uid not in scenes or uid.partition("_")[0] != scenes[uid]["episode"]
               or scenes[uid]["episode"] not in episodes for uid in teachers):
            raise ValueError("Writer teacher outside training scenes")
        inputs = {uid: {"lines": scenes[uid]["lines"]} for uid in teachers}
    else:
        if teachers.keys() != train.keys():
            raise ValueError("Retriever teachers must cover exactly the training IDs")
        inputs = {uid: {"context": r["context"], "target": r["target"]} for uid, r in train.items()}
    for uid, row in teachers.items():
        visible = inputs[uid]
        lines = visible["lines" if role == "writer" else "context"]
        if (not isinstance(lines, list) or not all(map(_text, lines))
                or (role == "writer" and not lines)
                or (role == "retriever" and not _text(visible["target"]))):
            raise ValueError(f"{uid}: expected only dialogue and stage directions as text")
        try:
            (parse_summary if role == "writer" else parse_query)(row["final"])
            if THINKING[role] and row["reason"] is not None:
                validate_reason(row["reason"])
        except ValueError as exc:
            raise ValueError(f"{uid}: invalid {role} teacher: {exc}") from exc
    return teachers, inputs


def _question(role, qid, teacher, visible):
    if role != "retriever":
        raise ValueError("Only Retriever uses supplemental reasons")
    action = "SEARCH"
    if teacher["final"].strip() == "SKIP":
        action = "SKIP"
    return {"qid": qid, "action": action, **visible}


def _digest(role, teacher, question, answer=None):
    content = json.dumps([role, teacher, question, answer], sort_keys=True, ensure_ascii=False)
    return sha256(content.encode()).hexdigest()


def _pending(teachers):
    return {uid for uid, row in teachers.items() if row["reason"] is None}


def export(data: Path, role: str, work: Path) -> int:
    """Only individual lines of questions.jsonl may be given to the annotator."""
    if role != "retriever":
        raise ValueError("Only Retriever uses supplemental reasons")
    teachers, inputs = _sources(data, role)
    if (data / f"{role}_reasons.jsonl").exists():
        raise FileExistsError(f"Existing {role} supplements. Use check.")
    questions, private = [], []
    for uid in _pending(teachers):
        qid = "q" + secrets.token_hex(12)
        question = _question(role, qid, teachers[uid], inputs[uid])
        questions.append(question)
        private.append({"id": uid, "qid": qid, "sha256": _digest(role, teachers[uid], question)})
    work.mkdir(parents=True, exist_ok=False)
    _write(work / "private.jsonl", private)
    _write(work / "questions.jsonl", sorted(questions, key=lambda r: r["qid"]))
    return len(questions)


def _join(role, teachers, inputs, supplements):
    pending = _pending(teachers)
    if supplements.keys() != pending:
        raise ValueError(f"{role}: {len(pending - supplements.keys())} missing reasons, "
                         f"{len(supplements.keys() - pending)} unknown IDs or existing reasons")
    seen = set()
    merged = teachers.copy()
    for uid, row in supplements.items():
        qid = row["qid"]
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise ValueError(f"{role}: duplicate or invalid qid for {uid}")
        seen.add(qid)
        question = _question(role, qid, teachers[uid], inputs[uid])
        if row["action"] != question["action"]:
            raise ValueError(f"{qid}: wrong action")
        reason = validate_reason(row["reason"])
        answer = {k: row[k] for k in ANSWER}
        if row["sha256"] != _digest(role, teachers[uid], question, answer):
            raise ValueError(f"{qid}: supplement SHA-256 mismatch")
        merged[uid] = {**teachers[uid], "reason": reason}
    return merged


def load_teachers(data: Path, role: str) -> dict[str, dict]:
    """Return complete teachers in source order or block training."""
    teachers, inputs = _sources(data, role)
    if not THINKING[role]:
        return teachers
    path = data / f"{role}_reasons.jsonl"
    supplements = _rows(path, ANSWER | {"id", "sha256"}) if path.exists() else {}
    return _join(role, teachers, inputs, supplements)


def import_answers(data: Path, role: str, work: Path, answers: Path) -> int:
    if role != "retriever":
        raise ValueError("Only Retriever uses supplemental reasons")
    teachers, inputs = _sources(data, role)
    private = _rows(work / "private.jsonl", {"id", "qid", "sha256"})
    fields = {"context", "target"}
    questions = _rows(work / "questions.jsonl", fields | {"qid", "action"}, key="qid")
    replies = _rows(answers, ANSWER, key="qid")
    if (private.keys() != _pending(teachers) or len(private) != len(questions)
            or questions.keys() != replies.keys()):
        raise ValueError(f"{role}: packet and replies must cover all missing reasons exactly")
    supplements = {}
    for uid in teachers:
        if uid not in private:
            continue
        qid = private[uid]["qid"]
        question = _question(role, qid, teachers[uid], inputs[uid])
        if (not isinstance(qid, str) or questions.get(qid) != question
                or private[uid]["sha256"] != _digest(role, teachers[uid], question)):
            raise ValueError(f"{uid}: stale or modified packet")
        answer = replies[qid]
        supplements[uid] = {"id": uid, **answer, "sha256": _digest(role, teachers[uid], question, answer)}
    _join(role, teachers, inputs, supplements)
    dest = data / f"{role}_reasons.jsonl"
    with TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp) / dest.name
        _write(staged, supplements.values())
        dest.hardlink_to(staged)  # Publish only a complete file, never replace an existing one.
    return len(supplements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "import", "check"):
        sub = commands.add_parser(name)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--role", choices=ROLES if name == "check" else ("retriever",), required=True)
        if name != "check":
            sub.add_argument("--work", type=Path, required=True)
        if name == "import":
            sub.add_argument("--answers", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        count = export(args.data, args.role, args.work)
    elif args.command == "import":
        count = import_answers(args.data, args.role, args.work, args.answers)
    else:
        count = len(load_teachers(args.data, args.role))
    print(f"{args.role} {args.command}: {count} rows")


if __name__ == "__main__":
    main()
