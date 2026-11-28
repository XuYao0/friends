"""Offline verification of the frozen episode protocol and Stage B's model boundary."""

import csv
import hashlib
import io
import json
import sys
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

FRIENDS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FRIENDS))
from memory_engine import (
    EMOTIONS, MockLLMClient, StageBConfig, build_split, get_local_context, get_sample_tiers,
    get_subset_sample_ids, load_exp014_flags, load_meld_targets, load_split_manifest, run_stage_b,
    stratified_sample_by_emotion,
)
from memory_engine.cli import main

EXPERIMENT = FRIENDS.parent / "experiment"
DB = EXPERIMENT / "MELD_Friends_DB/meld_friends.sqlite3"
EXP = EXPERIMENT / "014_MELD_long_history"
DS = EXP / "analysis/historical_deepseek_vs_014.tsv"
COUNTS = {"train_all": 9638, "train_balanced_1to1": 2876, "train_union_1to1": 5032,
          "dev_all": 899, "dev_balanced_1to1": 230, "test_all": 2977, "test_balanced_1to1": 814}


class SamplingTests(unittest.TestCase):
    def test_empty_full_and_ties_follow_class_order(self):
        sample = stratified_sample_by_emotion
        pool = [{"sample_id": e, "gold_emotion": e} for e in reversed(EMOTIONS)]
        self.assertEqual(sample([], 0, 7), set())
        self.assertEqual(sample(pool, 7, 7), set(EMOTIONS))
        self.assertEqual(sample(pool, 3, 7), set(EMOTIONS[:3]))
        with self.assertRaises(ValueError):
            sample(pool, 8, 7)
        with self.assertRaises(ValueError):
            sample(pool, -1, 7)
        with self.assertRaises(ValueError):
            sample(pool * 2, 1, 7)
        with self.assertRaises(ValueError):
            sample([{"sample_id": "x", "gold_emotion": "unknown"}], 1, 7)

    def test_seed_and_pool_order(self):
        pool = [{"sample_id": str(i), "gold_emotion": EMOTIONS[i % 7]} for i in range(105)]
        selected = stratified_sample_by_emotion(pool, 44, 42)
        self.assertEqual(len(selected), 44)
        self.assertEqual(stratified_sample_by_emotion(reversed(pool), 44, 42), selected)
        self.assertNotEqual(stratified_sample_by_emotion(pool, 44, 43), selected)


class SchemeATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.path = cls.root / "scheme_a_v1.json"
        cls.built = build_split(DB, EXP, cls.root, deepseek_tsv=DS)
        cls.manifest = load_split_manifest(cls.path)
        cls.samples = cls.root / cls.manifest["samples_file"]
        cls.rows = [json.loads(line) for line in cls.samples.read_bytes().splitlines()]
        cls.targets = load_meld_targets(DB, only_aligned=True)

    def test_real_episode_partition_and_chronological_membership(self):
        self.assertEqual([r["sample_id"] for r in self.rows], [t.sample_id for t in self.targets])
        self.assertEqual(len({t.sample_id for t in self.targets}), 13514)
        episodes = {(t.season, t.episode) for t in self.targets}
        self.assertEqual(len(episodes), 183)
        table = self.manifest["episode_table"]
        self.assertEqual(set(table), set(map(str, range(1, 10))))
        for s, parts in table.items():
            train, dev, test = (parts[k] for k in ("train", "dev", "test"))
            eps = sorted(ep for season, ep in episodes if season == int(s))
            self.assertEqual(train + dev + test, eps)
            self.assertEqual(len(test), max(1, round(len(eps) * .20)))
            self.assertEqual(len(dev), max(1, round(len(eps) * .10)))
            self.assertTrue(max(train) < min(dev) <= max(dev) < min(test))
        self.assertEqual(self.manifest["subset_counts"], COUNTS)
        for name, count in COUNTS.items():
            expected = [r["sample_id"] for r in self.rows if r[name]]
            self.assertEqual(self.manifest["subsets"][name], expected)
            self.assertEqual(len(expected), count)
        for t, r in zip(self.targets, self.rows, strict=True):
            self.assertIn(t.episode, table[str(t.season)][r["scheme_a_split"]])
            self.assertTrue(r[r["scheme_a_split"] + "_all"])
            self.assertEqual((t.split, t.season, t.episode, t.dialogue_id, t.utterance_id,
                              t.target_order, t.scene_pk, t.evaluation_only["gold_emotion"]),
                             tuple(r[k] for k in ("orig_meld_split", "season", "episode", "dialogue_id",
                                                  "utterance_id", "target_order", "scene_pk", "gold_emotion")))

    def test_real_tiers_and_proportional_negative_counts(self):
        flags = load_exp014_flags(EXP)
        with DS.open(encoding="utf-8") as stream:
            selected = {f"MELD:{r['split']}:dia{r['Dialogue_ID']}:utt{r['Utterance_ID']}"
                        for r in csv.DictReader(stream, delimiter="\t") if r["deepseek_review"] == "selected"}
        tier = {(True, True): "both", (True, False): "exp014_only",
                (False, True): "deepseek_only", (False, False): "neither"}
        for row in self.rows:
            key = row["sample_id"]
            flag = flags[key]
            pair = flag["needs_long_history"], key in selected
            self.assertEqual((row["exp014_positive"], row["deepseek_positive"]), pair)
            self.assertEqual(row["history_tier"], tier[pair])
            self.assertEqual(row["exp014_type"], flag["type"])
        for name in ("train_balanced_1to1", "train_union_1to1", "dev_balanced_1to1", "test_balanced_1to1"):
            group = [r for r in self.rows if r["scheme_a_split"] == name.split("_")[0]]
            positive = {r["sample_id"] for r in group if r["exp014_positive"] or
                        (name == "train_union_1to1" and r["deepseek_positive"])}
            pool = [r for r in group if r["sample_id"] not in positive]
            subset = get_subset_sample_ids(self.manifest, name)
            self.assertTrue(positive <= subset)
            self.assertEqual(len(subset), 2 * len(positive))
            available = Counter(r["gold_emotion"] for r in pool)
            actual = Counter(r["gold_emotion"] for r in pool if r["sample_id"] in subset)
            for e in EMOTIONS:
                self.assertLess(abs(actual[e] - available[e] * len(positive) / len(pool)), 1)
        for name, dist in self.manifest["emotion_distribution"].items():
            counts = Counter(r["gold_emotion"] for r in self.rows if r[name])
            for e in EMOTIONS:
                self.assertEqual(dist[e]["count"], counts[e])
                self.assertEqual(dist[e]["fraction"], counts[e] / COUNTS[name])

    def test_round_trip_hashes_and_byte_reproduction_with_cli(self):
        self.assertEqual(self.built, self.manifest)
        inputs = self.manifest["inputs"]
        for key, path in (("db", DB), ("deepseek", DS)):
            with path.open("rb") as stream:
                self.assertEqual(inputs[key], {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
        files = inputs["exp014"]["files"]
        self.assertEqual(set(files), {p.relative_to(EXP).as_posix() for p in EXP.glob("*/results/dia*.json")})
        digest = hashlib.sha256()
        for name in sorted(files):
            h = hashlib.sha256((EXP / name).read_bytes()).hexdigest()
            self.assertEqual(files[name], h)
            digest.update(f"{h}  {name}\n".encode())
        self.assertEqual(digest.hexdigest(), inputs["exp014"]["sha256"])
        tiers = {r["sample_id"]: r["history_tier"] for r in self.rows}
        self.assertEqual(get_sample_tiers(self.path), tiers)
        self.assertEqual(get_sample_tiers(self.samples), tiers)
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            self.assertEqual(main(["build-split", "--output-dir", temp]), 0)
            for path in (self.path, self.samples):
                self.assertEqual(path.read_bytes(), (Path(temp) / path.name).read_bytes())

    def test_no_historical_input_and_custom_name(self):
        with TemporaryDirectory() as temp:
            manifest = build_split(DB, EXP, temp, name="local", seed=9)
            self.assertIsNone(manifest["inputs"]["deepseek"])
            self.assertEqual(manifest["subsets"]["train_union_1to1"], manifest["subsets"]["train_balanced_1to1"])
            self.assertEqual(set(get_sample_tiers(Path(temp) / "local.json").values()), {"neither", "exp014_only"})

    def test_invalid_inputs_and_incomplete_season(self):
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "missing 014"):
                build_split(DB, temp, temp)
            with self.assertRaisesRegex(ValueError, "three aligned episodes"), \
                 patch("memory_engine.splits.load_meld_targets", return_value=self.targets[:1]):
                build_split(DB, EXP, temp)
            bad = Path(temp) / "bad.tsv"
            bad.write_text("bad header\n")
            with self.assertRaisesRegex(ValueError, "TSV columns"):
                build_split(DB, EXP, temp, deepseek_tsv=bad)
            bad.write_text("split\tDialogue_ID\tUtterance_ID\tdeepseek_review\n" + "train\t0\t0\tselected\n" * 2)
            with self.assertRaisesRegex(ValueError, "duplicate DeepSeek"):
                build_split(DB, EXP, temp, deepseek_tsv=bad)
            self.assertEqual(list(Path(temp).iterdir()), [bad])

    def test_invalid_manifest_subset_and_mismatched_companion(self):
        with self.assertRaisesRegex(ValueError, "unknown split subset"):
            get_subset_sample_ids(self.manifest, "validation")
        with TemporaryDirectory() as temp:
            path = Path(temp) / self.path.name
            broken = dict(self.manifest, version=2)
            path.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError, "version"):
                load_split_manifest(path)
            broken = json.loads(self.path.read_bytes())
            broken["subsets"]["train_balanced_1to1"][1] = broken["subsets"]["train_balanced_1to1"][0]
            path.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_split_manifest(path)
            path.write_bytes(self.path.read_bytes())
            (path.parent / self.samples.name).write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                get_sample_tiers(path)

    def test_conflicting_filters_and_wrong_database(self):
        for options in ({"split_subset": "dev_all"},
                        {"split_manifest": self.path, "splits": ["dev"]},
                        {"split_manifest": self.path, "split_subset": "dev_all", "subset": "014_positive"}):
            with self.assertRaisesRegex(ValueError, "split_"):
                StageBConfig(DB, self.root / "store", self.root / "out", **options)
        config = StageBConfig(DS, self.root / "store", self.root / "out", split_manifest=self.path)
        with self.assertRaisesRegex(ValueError, "database SHA-256"):
            run_stage_b(MockLLMClient(), config)

    def test_cli_filtered_runs_and_no_evaluation_metadata_in_requests(self):
        targets = {t.sample_id: t for t in self.targets}
        for subset in ("dev_balanced_1to1", "test_all"):
            # Pick a later episode containing a both-positive to exercise nonempty metrics.
            first = next(r for r in self.rows if r[subset] and r["season"] > 1 and r["history_tier"] == "both")
            s, ep = first["season"], first["episode"]
            eligible = [r for r in self.rows if r[subset] and (r["season"], r["episode"]) == (s, ep)]
            limit = eligible.index(first) + 2
            expected = eligible[:limit]
            with self.subTest(subset=subset), TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
                out = Path(temp) / "out"
                args = ["recognize", "--split-manifest", str(self.path), "--split-subset", subset,
                        "--store-dir", str(Path(temp) / "store"), "--output-dir", str(out),
                        "--seasons", str(s), "--episodes", str(ep), "--limit", str(limit),
                        "--client", "mock", "--mock-mode", "direct"]
                self.assertEqual(main(args), 0)
                records = [json.loads(line) for line in (out / "predictions.jsonl").read_bytes().splitlines()]
                self.assertEqual([r["sample_id"] for r in records], [r["sample_id"] for r in expected])
                for row, sample in zip(records, expected, strict=True):
                    self.assertEqual(row["history_tier"], sample["history_tier"])
                    self.assertEqual(row["gold_emotion"], sample["gold_emotion"])
                    target = targets[row["sample_id"]]
                    context = get_local_context(DB, target, window=None)
                    messages = row["final_messages"]
                    self.assertEqual(json.loads(messages[1]["content"]), {
                        "local_dialogue": [{"speaker": u.speaker, "text": u.text} for u in context],
                        "target": {"speaker": target.speaker, "text": target.text}})
                    for field in ("history_tier", "gold_emotion", "exp014", "deepseek"):
                        self.assertNotIn(field, str(messages))
                summary = json.loads((out / "summary.json").read_bytes())
                counts = summary["breakdown"]
                self.assertEqual(summary["total_targets"], len(expected))
                positives = sum(r["exp014_positive"] for r in expected)
                self.assertEqual(counts["exp014_positive"]["completed"], positives)
                self.assertEqual(counts["exp014_negative"]["completed"], len(expected) - positives)
                self.assertEqual(counts["both_positive"]["completed"], sum(r["history_tier"] == "both" for r in expected))
                self.assertEqual(main(args), 0)
                resumed = json.loads((out / "summary.json").read_bytes())
                self.assertEqual(resumed["resumed_existing"], len(expected))
                self.assertEqual(resumed["breakdown"], counts)
