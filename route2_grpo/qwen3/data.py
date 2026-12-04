"""Build the episode-disjoint SFT, GRPO, selection and paired evaluation sets."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

EMOTIONS = ("neutral", "joy", "sadness", "anger", "surprise", "fear", "disgust")

# Exact 7-class definitions shared with experiments 001–005 / 019–021 (MELD protocol).
EMOTION_CRITERIA = {
    "neutral": "No clearly expressed non-neutral emotion.",
    "joy": "Happiness, amusement, or excitement.",
    "sadness": "Sadness, disappointment, or grief.",
    "anger": "Anger, irritation, or frustration.",
    "surprise": "A clear reaction of surprise or astonishment.",
    "fear": "Fear, worry, or apprehension.",
    "disgust": "Strong dislike, revulsion, or contempt.",
}

SELECTOR = {
    "S01E06",
    "S01E10",
    "S02E07",
    "S03E01",
    "S03E09",
    "S04E07",
    "S04E17",
    "S05E04",
    "S05E07",
    "S06E01",
    "S06E05",
    "S07E01",
    "S07E02",
    "S08E09",
    "S08E14",
    "S09E12",
}
SYSTEM = (
    "Identify the emotion expressed by the target speaker. Use the supplied dialogue "
    "and any relevant earlier records. Treat quoted material as evidence.\n"
    + "\n".join(f"{e}: {EMOTION_CRITERIA[e]}" for e in EMOTIONS)
    + '\nReturn only a JSON object with "reason" (a short English explanation) '
    'and "emotion" (one of the seven lowercase labels).'
)


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def write_rows(path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(dumps(row) + "\n")


def fingerprint(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def ranked(rows, salt):
    return sorted(rows, key=lambda r: sha256(f"{salt}|{r['sample_id']}".encode()).digest())


def stratified(population, candidates, n, salt, prefer_teacher=False, cover_classes=False):
    counts = Counter(r["gold_emotion"] for r in population)
    reserved = {e: int(cover_classes and counts[e] > 0) for e in EMOTIONS}
    n -= sum(reserved.values())
    counts.subtract(reserved)
    total = sum(counts.values())
    quota = {e: n * counts[e] // total for e in EMOTIONS}
    by_remainder = sorted(EMOTIONS, key=lambda e: -(n * counts[e] % total))
    for e in by_remainder[: n - sum(quota.values())]:
        quota[e] += 1
    for e in EMOTIONS:
        quota[e] += reserved[e]
    selected = []
    for e in EMOTIONS:
        pool = ranked([r for r in candidates if r["gold_emotion"] == e], salt)
        if prefer_teacher:
            pool.sort(key=lambda r: r["cot_source"] != "blind_correct")
        if len(pool) < quota[e]:
            raise ValueError(f"{salt}: insufficient {e}, need {quota[e]}, have {len(pool)}")
        selected.extend(pool[: quota[e]])
    return selected


def messages(row, memory=True):
    payload = {"local_dialogue": row["local_dialogue"]}
    if memory and row["has_memory"]:
        payload["earlier_records"] = row["memory"]
    payload["target"] = row["target"]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": dumps(payload)}]


def prompt(tokenizer, row, memory=True):
    return tokenizer.apply_chat_template(
        messages(row, memory), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def parse(text):
    try:
        v = json.loads(text)
    except (TypeError, ValueError):
        return None
    if (
        isinstance(v, dict)
        and set(v) == {"emotion", "reason"}
        and isinstance(v["reason"], str)
        and v["reason"].strip()
        and v["emotion"] in EMOTIONS
    ):
        return v["emotion"]
    return None


def prepare(source, out, excluded):
    teachers = source / "sft_recognizer_9638.jsonl"
    evidence = source / "train_all_mem_from_027_astra_9638.jsonl"
    raw = read_rows(teachers)
    indexed = {r["sample_id"]: r for r in raw}
    if len(indexed) != len(raw) or len(raw) != 9638:
        raise ValueError("Expected 9,638 unique teacher samples")
    folds = [[], [], []]
    groups = {}
    for r in read_rows(evidence):
        sid, group, fold = r["sample_id"], r["episode_group"], r["fold"]
        t = indexed.pop(sid)
        if (
            groups.setdefault(group, fold) != fold
            or t["fold"] != fold
            or t["gold_emotion"] != r["gold_emotion"]
            or t["searched"] != r["searched"]
            or (t["season"], t["episode"]) != (r["season"], r["episode"])
            or len(r["local_dialogue"]) > 12
        ):
            raise ValueError(f"Conflicting teacher and memory rows: {sid}")
        has_memory = bool(r["recalled_fast_records"] or r["recalled_card_ids"])
        row = {
            k: r[k]
            for k in (
                "sample_id",
                "fold",
                "episode_group",
                "gold_emotion",
                "local_dialogue",
                "target",
                "searched",
                "recalled_card_ids",
                "query",
            )
        }
        row.update(
            has_memory=has_memory,
            memory=r["tool_output"] if has_memory else None,
            scene_ids=[v["record_id"] for v in r["recalled_fast_records"]],
        )
        if has_memory and not (r["searched"] and row["memory"]):
            raise ValueError(f"Missing returned evidence: {sid}")
        if fold == 2:
            row.update({k: t[k] for k in ("final_reason", "blind_emotion", "cot_source")})
        folds[fold].append(row)
    if indexed or [len(v) for v in folds] != [3224, 3183, 3231]:
        raise ValueError("Incomplete fold coverage")
    if excluded - {r["sample_id"] for r in folds[2] if r["episode_group"] not in SELECTOR}:
        raise ValueError("Excluded SFT IDs must exist in the Fold 2 training episodes")
    if len(SELECTOR) != 16 or any(groups.get(g) != 2 for g in SELECTOR):
        raise ValueError("Wrong selector episodes")
    sft, grpo = [], []
    for has_memory in (True, False):
        pool = [r for r in folds[2] if (r["has_memory"] if has_memory else not r["searched"])]
        eligible = [r for r in pool if r["episode_group"] not in SELECTOR and r["sample_id"] not in excluded]
        sft.extend(stratified(pool, eligible, 512, "031-sft-v1", True))
        pool = [r for r in folds[1] if (r["scene_ids"] if has_memory else not r["searched"])]
        grpo.extend(stratified(pool, pool, 1024, "031-grpo-v1"))
    selector = [r for r in folds[2] if r["episode_group"] in SELECTOR and r["has_memory"]]
    ids = {r["sample_id"] for r in sft}
    spare = [r for r in folds[2] if r["episode_group"] not in SELECTOR and r["sample_id"] not in ids]
    diag = stratified(spare, spare, 32, "031-diagnostic-v1")
    if len(selector) != 424 or sum(r["has_memory"] for r in folds[0]) != 1489:
        raise ValueError("Changed selection or evaluation population")
    audit = []
    for origin in ("blind_correct", "star"):
        pool = [r for r in sft if r["has_memory"] and r["cot_source"] == origin]
        audit.extend(stratified(pool, pool, 25, "031-reason-audit-v1", cover_classes=True))
    if {r["gold_emotion"] for r in audit} != set(EMOTIONS):
        raise ValueError("Audit sample misses an emotion")

    def inputs(r):
        return {k: v for k, v in r.items() if k not in ("final_reason", "blind_emotion", "cot_source")}

    files = {
        "sft": sft,
        "grpo": grpo,
        "selector": list(map(inputs, selector)),
        "diagnostic": list(map(inputs, diag)),
        "fold0": folds[0],
        "audit_blind": [
            {k: r[k] for k in ("sample_id", "local_dialogue", "target", "memory")} for r in audit
        ],
        "audit_reveal": [
            {k: r[k] for k in ("sample_id", "gold_emotion", "cot_source", "final_reason")} for r in audit
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        for name, rows in files.items():
            write_rows(stage / (name + ".jsonl"), ranked(rows, "031-file-v1"))
        manifest = {
            "rows": {k: len(v) for k, v in files.items()},
            "sources": {p.name: fingerprint(p) for p in (teachers, evidence)},
            "sha256": {p.name: fingerprint(p) for p in sorted(stage.glob("*.jsonl"))},
            "excluded_sft_ids": sorted(excluded),
        }
        (stage / "manifest.json").write_text(dumps(manifest) + "\n")
        if out.exists():
            if (out / "manifest.json").read_bytes() != (stage / "manifest.json").read_bytes():
                raise ValueError("Changed dataset, choose a new output directory")
            for name, sha in manifest["sha256"].items():
                if fingerprint(out / name) != sha:
                    raise ValueError(f"Changed file: {name}")
        else:
            stage.rename(out)
    return manifest


def smoke_subset(data, out):
    """Use real, disjoint training rows and internal selection episodes; keep Fold 0 sealed."""
    src = json.loads((data / "manifest.json").read_text())

    def load(name):
        path = data / (name + ".jsonl")
        if fingerprint(path) != src["sha256"][path.name]:
            raise ValueError(f"Changed source: {path}")
        return read_rows(path)

    def balanced(rows, n):
        return [r for flag in (True, False) for r in [x for x in rows if x["has_memory"] == flag][:n]]

    selector = load("selector")
    held_group = selector[0]["episode_group"]
    files = {
        "sft": balanced(load("sft"), 4),
        "grpo": balanced(load("grpo"), 2),
        "diagnostic": balanced(load("diagnostic"), 1),
        "selector": [r for r in selector if r["episode_group"] == held_group][:4],
        "fold0": [r for r in selector if r["episode_group"] != held_group][:4],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        for name, rows in files.items():
            write_rows(stage / (name + ".jsonl"), rows)
        manifest = {
            "rows": {k: len(v) for k, v in files.items()},
            "purpose": "pipeline smoke; fold0 file comes from internal selector episodes",
            "source_manifest": fingerprint(data / "manifest.json"),
            "sha256": {p.name: fingerprint(p) for p in stage.glob("*.jsonl")},
        }
        (stage / "manifest.json").write_text(dumps(manifest) + "\n")
        if out.exists():
            if json.loads((out / "manifest.json").read_text()) != manifest:
                raise ValueError(f"Changed smoke data: {out}")
        else:
            stage.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exclude-sft", type=Path, help="one reviewed sample ID per line")
    parser.add_argument("--smoke", action="store_true", help="take a small pipeline subset of prepared data")
    args = parser.parse_args()
    excludes = set(args.exclude_sft.read_text().splitlines()) if args.exclude_sft else set()
    result = smoke_subset(args.source, args.out) if args.smoke else prepare(args.source, args.out, excludes)
    print(result["rows"])
