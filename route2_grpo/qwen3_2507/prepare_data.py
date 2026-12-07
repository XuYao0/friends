"""Freeze experiment 050 from the audited teacher, memory, fold and half-test artifacts."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from route2_grpo.qwen3.data import SELECTOR, fingerprint, read_rows, write_rows

EXPERIMENT = "050_Qwen3_4B_2507_分布重构_SFT_GRPO"
REASON = dict(neutral=500, joy=350, surprise=300, anger=350, sadness=422, disgust=225, fear=194)
GRPO = dict(neutral=384, joy=164, surprise=136, anger=128, sadness=96, fear=56, disgust=60)
PROBE = dict(neutral=20, joy=25, surprise=25, anger=30, sadness=40, fear=56, disgust=60)
POOL = dict(neutral=2549, joy=927, surprise=675, anger=629, sadness=422, disgust=150, fear=129)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def half_test(path):
    with ZipFile(path) as archive:
        meta = json.loads(archive.read("test/manifest.json"))
        inputs = gzip.decompress(archive.read("test/inputs.jsonl.gz"))
        gold = archive.read("test/gold.jsonl")
    for blob, key in ((inputs, "inputs_sha256"), (gold, "gold_sha256")):
        check(hashlib.sha256(blob).hexdigest() == meta[key], key)
    rows = [json.loads(line) for line in inputs.splitlines()]
    labels = {r["sample_id"]: r["gold_emotion"] for r in map(json.loads, gold.splitlines())}
    check(len(rows) == len(gold.splitlines()) == len(labels) == len(ids(rows)) == 1489, "Half-test IDs")
    check(ids(rows) == labels.keys() and len(episodes(rows)) == 36, "Half-test episodes/gold")
    return [dict(r, gold_emotion=labels[r["sample_id"]]) for r in rows]


def ids(rows):
    return {r["sample_id"] for r in rows}


def episodes(rows):
    return {r["episode_group"] for r in rows}


def ranked(rows, salt):
    return sorted(rows, key=lambda r: hashlib.sha256((salt + "|" + r["sample_id"]).encode()).digest())


def sample(rows, quotas, salt, target_fraction=None):
    selected = []
    for emotion, quota in quotas.items():
        pool = ranked([r for r in rows if r["gold_emotion"] == emotion], salt)
        if quota >= len(pool):
            check(quota <= 2 * len(pool), "Insufficient source examples")
            selected.extend(pool)
            selected.extend(dict(r, sample_copy_index=1) for r in pool[: quota - len(pool)])
            continue
        mem = [r for r in pool if r["has_memory"]]
        bare = [r for r in pool if not r["has_memory"]]
        fraction = len(mem) / len(pool) if target_fraction is None else target_fraction
        count = max(quota - len(bare), min(len(mem), round(fraction * quota)))
        selected.extend(mem[:count] + bare[: quota - count])
    return sorted(selected, key=lambda r: (r["sample_id"], r["sample_copy_index"]))


def distribution(rows):
    def counts(group):
        return dict(
            n=len(group),
            with_memory=sum(r["has_memory"] for r in group),
            no_memory=sum(not r["has_memory"] for r in group),
            cot_source=dict(Counter(r.get("cot_source", "unavailable") for r in group)),
        )

    return dict(
        total=counts(rows), by_label={e: counts([r for r in rows if r["gold_emotion"] == e]) for e in REASON}
    )


def prepare(root, out):
    (source,) = root.glob("027_*")
    teachers = source / "sft_recognizer_9638.jsonl"
    evidence = source / "train_all_mem_from_027_astra_9638.jsonl"
    (protocol,) = root.glob("024_*/protocol_manifest.json")
    (archive,) = root.glob("034_*/qwen3_half_test.pyz")
    folds = json.loads(protocol.read_text())
    teacher_rows = read_rows(teachers)
    check(len(teacher_rows) == 9638, "Duplicated or missing 027 teacher samples")
    teacher = {r["sample_id"]: r for r in teacher_rows}
    check(len(teacher) == 9638 and teacher.keys() == folds["fold_of_sample"].keys(), "024/027 coverage")
    rows = []
    for raw in read_rows(evidence):
        sid = raw["sample_id"]
        t = teacher.pop(sid)
        group = raw["episode_group"]
        original = f"S{raw['season']:02d}E{raw['episode']:02d}"
        check(group == folds["episode_group_aliases"].get(original, original), sid)
        check(raw["fold"] == folds["fold_of_episode"][group] == folds["fold_of_sample"][sid], sid)
        check(
            raw["protocol_sha256"] == folds["protocol_sha256"]
            and all(raw[k] == t[k] for k in ("season", "episode", "gold_emotion", "searched", "fold")),
            sid,
        )
        mem = bool(raw["recalled_fast_records"] or raw["recalled_card_ids"])
        check(not mem or (raw["searched"] and raw["tool_output"]), sid)
        check(len(raw["local_dialogue"]) <= 12 and t["final_reason"].strip(), sid)
        row = {
            k: raw[k]
            for k in ("sample_id", "fold", "episode_group", "gold_emotion", "local_dialogue", "target")
        }
        rows.append(
            dict(
                row,
                has_memory=mem,
                memory=raw["tool_output"] if mem else None,
                sample_copy_index=0,
                **{k: t[k] for k in ("final_reason", "blind_emotion", "cot_source")},
            )
        )
    check(not teacher, "Unmatched teachers")
    zero, one, two = ([r for r in rows if r["fold"] == f] for f in range(3))
    direct = [r for r in two if r["episode_group"] not in SELECTOR]
    selector = [r for r in two if r["episode_group"] in SELECTOR]
    pool = zero + direct
    half = half_test(archive)
    groups = dict(
        fold0=zero, fold2_train=direct, fold2_selector=selector, fold1_grpo=one, half_test_1489=half
    )
    expected = [(3224, 43), (2257, 27), (974, 16), (3183, 43), (1489, 36)]
    check([(len(v), len(episodes(v))) for v in groups.values()] == expected, "Split sizes")
    check(episodes(selector) == SELECTOR and sum(r["has_memory"] for r in selector) == 424, "031 selector")
    overlaps = {}
    for (a, x), (b, y) in combinations(groups.items(), 2):
        common = dict(sample_ids=sorted(ids(x) & ids(y)), episodes=sorted(episodes(x) & episodes(y)))
        check(not any(common.values()), f"Leakage between {a} and {b}")
        overlaps[f"{a}/{b}"] = common
    check(Counter(r["gold_emotion"] for r in pool) == POOL, "Reasoning source labels")
    reason = sample(pool, REASON, "050-sft-reasoning-v1")
    grpo = sample(one, GRPO, "050-grpo-v1", 0.425)
    probe = sample(grpo, PROBE, "050-probe-v1")
    files = dict(
        selector_974=selector, sft_direct=direct, sft_reasoning=reason, grpo_1024=grpo, grpo_probe_256=probe
    )
    for items, quotas in ((reason, REASON), (grpo, GRPO), (probe, PROBE)):
        check(Counter(r["gold_emotion"] for r in items) == quotas, "Quota mismatch")
    check(len(ids(grpo)) == 1024 and len(ids(probe)) == 256 and ids(probe) <= ids(grpo), "GRPO duplicates")
    check(len(ids(reason)) == 2201 and sum(r["sample_copy_index"] for r in reason) == 140, "SFT copies")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        for name, items in files.items():
            write_rows(stage / (name + ".jsonl"), items)
        manifest = dict(
            seed=42,
            episodes={
                k: sorted(episodes(v)) for k, v in (groups | files | {"reasoning_source": pool}).items()
            },
            episode_group_aliases=folds["episode_group_aliases"],
            distinct_ids={k: len(ids(v)) for k, v in files.items()},
            overlaps=overlaps,
            sources={p.name: fingerprint(p) for p in (teachers, evidence, protocol, archive)},
            distributions={
                k: distribution(v) for k, v in (groups | files | {"reasoning_source": pool}).items()
            },
            sha256={p.name: fingerprint(p) for p in sorted(stage.glob("*.jsonl"))},
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        if out.exists():
            check(
                all(
                    (out / p.name).is_file() and fingerprint(out / p.name) == fingerprint(p)
                    for p in stage.iterdir()
                )
                and {p.name for p in stage.iterdir()} == {p.name for p in out.iterdir()},
                "Frozen output changed",
            )
        else:
            stage.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=Path.cwd() / "experiment")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = prepare(args.experiments, args.out or args.experiments / EXPERIMENT / "data")
    print(json.dumps(result["sha256"], indent=2))
