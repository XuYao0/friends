"""Frozen Scheme A episode splits and evaluation-only history annotations."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from .db import MeldTarget, PathLike, load_exp014_flags, load_meld_targets
from .prompts import EMOTIONS
from .store import _atomic_write, _component, _directory_lock

SPLITS = ("train", "dev", "test")
TIERS = ("both", "exp014_only", "deepseek_only", "neither")
SUBSETS = ("train_all", "train_balanced_1to1", "train_union_1to1",
           "dev_all", "dev_balanced_1to1", "test_all", "test_balanced_1to1")


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file_info(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": _file_hash(path)}


def _exp014_info(root: Path) -> dict:
    files = {p.relative_to(root).as_posix(): _file_hash(p)
             for p in sorted(root.glob("*/results/dia*.json"))}
    digest = hashlib.sha256()
    for name, value in files.items():
        digest.update(f"{value}  {name}\n".encode())
    return {"path": str(root.resolve()), "sha256": digest.hexdigest(), "files": files}


def _deepseek_positives(path: Path) -> set[str]:
    selected = set()
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not {"split", "Dialogue_ID", "Utterance_ID", "deepseek_review"} <= set(reader.fieldnames or []):
            raise ValueError(f"missing DeepSeek TSV columns in {path}")
        for row in reader:
            if (row["split"] not in SPLITS or not (row["Dialogue_ID"] or "").isdecimal()
                    or not (row["Utterance_ID"] or "").isdecimal() or not row["deepseek_review"]):
                raise ValueError(f"invalid DeepSeek TSV row {reader.line_num}")
            key = f"MELD:{row['split']}:dia{int(row['Dialogue_ID'])}:utt{int(row['Utterance_ID'])}"
            if key in seen:
                raise ValueError(f"duplicate DeepSeek decision for {key}")
            seen.add(key)
            if row["deepseek_review"] == "selected":
                selected.add(key)
    return selected


def _episode_table(targets: list[MeldTarget]) -> dict:
    seasons = defaultdict(set)
    for target in targets:
        seasons[target.season].add(target.episode)
    table = {}
    for season, episodes in sorted(seasons.items()):
        eps = sorted(episodes)
        n_test = max(1, round(len(eps) * .20))
        n_dev = max(1, round(len(eps) * .10))
        n_train = len(eps) - n_test - n_dev
        if n_train < 1:
            raise ValueError(f"season {season} needs at least three aligned episodes")
        train, dev, test = eps[:n_train], eps[n_train:-n_test], eps[-n_test:]
        if not max(train) < min(dev) <= max(dev) < min(test):
            raise ValueError(f"overlapping or out-of-order episodes in season {season}")
        table[str(season)] = {"train": train, "dev": dev, "test": test}
    return table


def stratified_sample_by_emotion(pool: Iterable[MeldTarget | Mapping], k: int, seed: int) -> set[str]:
    """Sample k unique IDs with integer Hamilton quotas; ties follow EMOTIONS order."""
    classes = {emotion: [] for emotion in EMOTIONS}
    seen = set()
    for row in pool:
        if isinstance(row, MeldTarget):
            key, emotion = row.sample_id, row.evaluation_only["gold_emotion"]
        else:
            key, emotion = row["sample_id"], row["gold_emotion"]
        if key in seen or emotion not in classes:
            raise ValueError(f"duplicate sample or unknown gold emotion: {key}, {emotion}")
        seen.add(key)
        classes[emotion].append(key)
    size = len(seen)
    if not 0 <= k <= size:
        raise ValueError(f"cannot sample {k} negatives from {size}")
    if not k:
        return set()
    quotas, remainder = {}, {}
    for emotion, ids in classes.items():
        quotas[emotion], remainder[emotion] = divmod(k * len(ids), size)
    # k <= size guarantees a nonzero remainder only for classes with room left.
    for emotion in sorted(EMOTIONS, key=remainder.get, reverse=True)[:k - sum(quotas.values())]:
        quotas[emotion] += 1
    rng = random.Random(seed)
    return {key for emotion in EMOTIONS
            for key in rng.sample(sorted(classes[emotion]), quotas[emotion])}


def _tier(exp014: bool, deepseek: bool) -> str:
    if exp014:
        return "both" if deepseek else "exp014_only"
    return "deepseek_only" if deepseek else "neither"


def _balanced(rows: list[dict], positive_tiers: set[str], seed: int) -> set[str]:
    positives = {r["sample_id"] for r in rows if r["history_tier"] in positive_tiers}
    negatives = (r for r in rows if r["history_tier"] not in positive_tiers)
    return positives | stratified_sample_by_emotion(negatives, len(positives), seed)


def build_split(db_path: PathLike, exp014_dir: PathLike, output_dir: PathLike, *,
                deepseek_tsv: PathLike | None = None, name: str = "scheme_a_v1",
                seed: int = 42) -> dict:
    """Build both files and return the manifest. None means no historical selections."""
    _component(name)
    db, exp, output = Path(db_path), Path(exp014_dir), Path(output_dir)
    targets = load_meld_targets(db, only_aligned=True)
    if not targets:
        raise ValueError("no aligned MELD targets")
    flags = load_exp014_flags(exp)
    ds = Path(deepseek_tsv) if deepseek_tsv is not None else None
    selected = _deepseek_positives(ds) if ds is not None else set()
    table = _episode_table(targets)
    assignments = {(int(s), ep): split for s, parts in table.items()
                   for split, eps in parts.items() for ep in eps}
    rows = []
    by_split = {split: [] for split in SPLITS}
    for t in targets:
        if t.sample_id not in flags:
            raise ValueError(f"missing 014 decision for {t.sample_id}")
        if t.evaluation_only["gold_emotion"] not in EMOTIONS:
            raise ValueError(f"unknown gold emotion for {t.sample_id}")
        flag = flags[t.sample_id]
        split = assignments[t.season, t.episode]
        positive, historical = flag["needs_long_history"], t.sample_id in selected
        row = {"sample_id": t.sample_id, "orig_meld_split": t.split, "scheme_a_split": split,
               "season": t.season, "episode": t.episode, "dialogue_id": t.dialogue_id,
               "utterance_id": t.utterance_id, "target_order": t.target_order, "scene_pk": t.scene_pk,
               "gold_emotion": t.evaluation_only["gold_emotion"], "exp014_positive": positive,
               "exp014_type": flag["type"], "deepseek_positive": historical,
               "history_tier": _tier(positive, historical)}
        rows.append(row)
        by_split[split].append(row)

    membership = {}
    for split, group in by_split.items():
        membership[f"{split}_all"] = {r["sample_id"] for r in group}
        membership[f"{split}_balanced_1to1"] = _balanced(group, {"both", "exp014_only"}, seed)
    membership["train_union_1to1"] = _balanced(by_split["train"], set(TIERS) - {"neither"}, seed)
    subsets = {key: [] for key in membership}
    for row in rows:
        for key, ids in membership.items():
            member = row["sample_id"] in ids
            row[key] = member
            if member:
                subsets[key].append(row["sample_id"])

    distributions = {}
    for key in ("train_all", "train_balanced_1to1"):
        counts = Counter(r["gold_emotion"] for r in by_split["train"] if r[key])
        distributions[key] = {e: {"count": counts[e], "fraction": counts[e] / len(subsets[key])
                                  if subsets[key] else 0.0} for e in EMOTIONS}
    samples_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    samples_name = f"{name}_samples.jsonl"
    manifest = {"protocol": "Scheme A", "version": 1, "name": name, "seed": seed,
                "inputs": {"db": _file_info(db), "exp014": _exp014_info(exp),
                           "deepseek": _file_info(ds) if ds is not None else None},
                "samples_file": samples_name,
                "samples_sha256": hashlib.sha256(samples_text.encode()).hexdigest(),
                "episode_table": table, "split_counts": {s: len(by_split[s]) for s in SPLITS},
                "subset_counts": {k: len(ids) for k, ids in subsets.items()},
                "emotion_distribution": distributions, "subsets": subsets}
    _validate_manifest(manifest)
    output.mkdir(parents=True, exist_ok=True)
    with _directory_lock(output, exclusive=True):
        _atomic_write(output / samples_name, samples_text)
        _atomic_write(output / f"{name}.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def get_subset_sample_ids(manifest: dict, subset_name: str) -> set[str]:
    if subset_name not in manifest["subsets"]:
        raise ValueError(f"unknown split subset {subset_name!r}")
    return set(manifest["subsets"][subset_name])


def _validate_manifest(manifest: dict) -> None:
    if not isinstance(manifest, dict) or (manifest.get("protocol"), manifest.get("version")) != ("Scheme A", 1):
        raise ValueError("expected a Scheme A version 1 manifest")
    subsets, counts = manifest.get("subsets"), manifest.get("subset_counts")
    if not isinstance(subsets, dict) or set(subsets) != set(SUBSETS) or not isinstance(counts, dict):
        raise ValueError("invalid Scheme A subsets or counts")
    split_counts = manifest.get("split_counts")
    if not isinstance(split_counts, dict) or set(split_counts) != set(SPLITS):
        raise ValueError("invalid split_counts")
    seen = set()
    for split in SPLITS:
        all_key = f"{split}_all"
        for key in (k for k in SUBSETS if k.startswith(split + "_")):
            ids = subsets[key]
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise ValueError(f"invalid sample list for {key}")
            unique = set(ids)
            if len(unique) != len(ids) or counts.get(key) != len(ids):
                raise ValueError(f"duplicate samples or incorrect count for {key}")
            if key == all_key:
                if seen & unique or split_counts[split] != len(ids):
                    raise ValueError(f"overlapping splits or incorrect count for {split}")
                seen.update(unique)
            elif ids != [i for i in subsets[all_key] if i in unique]:
                raise ValueError(f"out-of-split or out-of-order membership for {key}")


def load_split_manifest(manifest_path: PathLike) -> dict:
    manifest = json.loads(Path(manifest_path).read_bytes())
    _validate_manifest(manifest)
    return manifest


def _sample_annotations(path: Path, manifest: dict | None = None) -> dict:
    """Read one snapshot; verify the bytes that are actually parsed."""
    data = path.read_bytes()
    if manifest is not None and hashlib.sha256(data).hexdigest() != manifest["samples_sha256"]:
        raise ValueError(f"samples SHA-256 mismatch for {path}")
    annotations = {}
    ordered = {name: [] for name in SUBSETS} if manifest is not None else {}
    for line in data.splitlines():
        row = json.loads(line)
        key, tier = row["sample_id"], row["history_tier"]
        exp, ds = row["exp014_positive"], row["deepseek_positive"]
        if (key in annotations or type(exp) is not bool or type(ds) is not bool
                or tier != _tier(exp, ds)):
            raise ValueError(f"invalid or duplicate sample annotation for {key}")
        annotations[key] = (tier, row["exp014_type"])
        for name, ids in ordered.items():
            if type(row.get(name)) is not bool:
                raise ValueError(f"invalid {name} flag for {key}")
            if row[name]:
                ids.append(key)
    if manifest is not None:
        expected = {i for split in SPLITS for i in manifest["subsets"][f"{split}_all"]}
        if ordered != manifest["subsets"]:
            raise ValueError("sample membership differs from manifest subsets")
        if annotations.keys() != expected:
            raise ValueError("samples and manifest cover different targets")
    return annotations


def _samples_path(path: Path, manifest: dict) -> Path:
    name = manifest.get("samples_file")
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".jsonl"):
        raise ValueError("invalid samples_file in manifest")
    return path.with_name(name)


def load_recognition_split(manifest_path: PathLike, db_path: PathLike) -> tuple[dict, dict | None]:
    path = Path(manifest_path)
    with _directory_lock(path.parent, exclusive=False):
        manifest = load_split_manifest(path)
        if _file_hash(Path(db_path)) != manifest["inputs"]["db"]["sha256"]:
            raise ValueError("recognition database SHA-256 differs from the split manifest")
        samples = _samples_path(path, manifest)
        annotations = _sample_annotations(samples, manifest) if samples.exists() else None
    return manifest, annotations


def get_sample_tiers(manifest_or_samples_path: PathLike) -> dict[str, str]:
    """Return sample ID -> tier from a manifest path or its standalone samples JSONL."""
    path = Path(manifest_or_samples_path)
    manifest = None
    if path.suffix != ".jsonl":
        manifest = load_split_manifest(path)
        path = _samples_path(path, manifest)
    return {key: tier for key, (tier, _) in _sample_annotations(path, manifest).items()}
