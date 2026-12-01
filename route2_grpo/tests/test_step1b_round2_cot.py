from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_engine.db import load_scenes
from memory_engine.prompts import build_fast_writer_messages, scene_record_id
from memory_engine.schema import parse_fast_markdown
from memory_engine.stage_a import scene_metadata
from route2_grpo.data import blind_queries, round2_cot as cot, writer_sft_data as writer
from route2_grpo.protocol import episode_manifest as ep


class Step1bTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        targets = ep.load_train_targets(with_gold=True)
        cls.vault = ep.GoldLabelVault({t.sample_id: dict(gold_emotion=t.evaluation_only["gold_emotion"],
                                                        fold=0) for t in targets})
        # Use actual Step 1a serialization, including the absent direct reader payload.
        cls.sample = [next(t for t in targets if t.season == s) for s in (1, 2, 3, 4)]
        cls.store = ep.load_composite_store()
        cls.replay = []
        for i, target in enumerate(cls.sample):
            if i < 2:
                decision = dict(action="search_memory", people=["PrivateQueryName"], keywords=["private-anchor"])
            else:
                decision = dict(action="direct", emotion="disgust", reason="Private prior prediction.")
            row = blind_queries.replay_one(target, 0, "step1a_v2", dict(sample_id=target.sample_id, **decision),
                                           cls.store)
            cls.replay.append(row)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.path = self.root / "replay.jsonl"
        self.path.write_text("".join(cot.encode(r) + "\n" for r in self.replay), encoding="utf-8")
        self.vault.save(self.root / "train_gold_vault.json")

    def run_stage(self, stage="all", runner=None, **kwargs):
        return cot.run_pipeline(self.out, self.path, stage=stage, runner=runner or self.runner, **kwargs)

    def runner(self, system, prompt, **options):
        self.assertIsNone(options["shared_run_dir"])
        self.assertEqual(options["min_launch_interval_s"], 7.0)
        self.assertEqual(options["timeout_s"], 180)
        batch = json.loads(prompt)
        episodes = {t.file_id for t in self.sample if t.sample_id in {item["sample_id"] for item in batch}}
        self.assertEqual(len(episodes), len(batch))
        answers = []
        for item in batch:
            sid = item["sample_id"]
            label = self.vault.get_gold(sid)
            row = dict(sample_id=sid, reason="The words\x85leave the speaker's intent open.")
            if system == cot.PASS_B_SYSTEM_PROMPT:
                if sid in (self.sample[1].sample_id, self.sample[3].sample_id):
                    label = next(e for e in cot.EMOTIONS if e != label)
                row["emotion"] = label
            elif system == cot.PASS_C_SYSTEM_PROMPT:
                self.assertEqual(item["target_emotion"], label)
                row.update(reason="The phrasing clarifies the reaction.", emotion=label)
            else:
                self.assertEqual(system, cot.PASS_A_SYSTEM_PROMPT)
            answers.append(row)
        text = "```json\n" + cot.encode(list(reversed(answers))) + "\n```"
        return dict(returncode=0, timed_out=False, text=text, raw_events=[{"event": "raw\x85event"}],
                    usage={"output_tokens": 42}, stdout="full\x85output", stderr="full stderr",
                    response_model="fixture")

    def test_projection_and_blind_stage_independence(self):
        with patch.object(ep.GoldLabelVault, "load", side_effect=AssertionError("blind pass opened vault")):
            self.run_stage("pass_a")
            self.run_stage("pass_b")
        for stage in ("pass_a", "pass_b"):
            seen = set()
            calls = ep.jsonl_rows(self.out / f"raw_codex_calls_step1b_{stage}.jsonl")
            for call in calls:
                prompt = call["system_prompt"] + call["user_prompt"]
                self.assertNotRegex(prompt, r'(?i)gold_emotion|target_emotion|PrivateQueryName|private-anchor|'
                                            r'Private prior prediction|"people"|"keywords"|<think>|[\u4e00-\u9fff]')
                if stage == "pass_a":
                    self.assertNotRegex(prompt, r"tool_output|014|S\d{2}E\d{2}")
                for item in json.loads(call["user_prompt"]):
                    sid = item["sample_id"]
                    target = next(t for t in self.sample if t.sample_id == sid)
                    expected = blind_queries.blind_input(target)
                    source = next(r for r in self.replay if r["sample_id"] == sid)
                    if stage == "pass_b" and source["searched"]:
                        expected["tool_output"] = source["tool_output"]
                    self.assertEqual(item, expected)
                    seen.add(sid)
            self.assertEqual(seen, {r["sample_id"] for r in self.replay if stage == "pass_b" or r["searched"]})

    def test_validate_reason_and_strict_json(self):
        for text in (None, [], "", " \n", "<THINK>internal</THINK>", "A </think> tag.", "target_emotion",
                     "Gold LABEL", "the Ground Truth", "Annotators agree.", "DATASET", "provided emotion",
                     "Given label", "word " * 221, "Sentence. " * 9):
            with self.subTest(text=text), self.assertRaises(ValueError):
                cot.validate_reason(text)
        for valid in ("Short.", "word " * 220, "Really?! " * 8):
            self.assertEqual(cot.validate_reason(valid), valid.strip())
        for text in ('[{"sample_id":"s","emotion":"joy","reason":"Fine."}]',
                     '[{"sample_id":"s","reason":"One.","reason":"Two.","emotion":"joy"}]',
                     '[{"sample_id":"t","reason":"Fine.","emotion":"joy"}]',
                     '[{"sample_id":"s","reason":"Fine.","emotion":"happy"}]'):
            with self.assertRaises(ValueError):
                cot.parse_answers("pass_b", text, ["s"])

    def test_merge_resume_and_journal_recovery(self):
        self.run_stage("pass_b", limit=2)
        self.run_stage("pass_b")
        self.assertEqual(self.run_stage("pass_c")["total"], 2)
        with self.assertRaisesRegex(ValueError, "pass_a incomplete"):
            self.run_stage("merge")
        self.assertFalse(list(self.out.glob("sft*")))
        report = self.run_stage()
        path = self.out / "sft_recognizer_4.jsonl"
        self.assertEqual(report["sha256"], ep.file_hash(path))
        self.assertEqual(report, json.loads((self.out / "sft_recognizer_4_summary.json").read_text()),
                         "summary must match the published JSON")
        self.assertEqual(report["blind_accuracy"], .5)
        self.assertEqual(report["cot_source"], {"blind_correct": 2, "star": 2})
        for key in ("searched", "direct"):
            self.assertEqual(report["by_search"][key], dict(total=2, correct=1, accuracy=.5))
        self.assertEqual(set(report["by_emotion"]), set(cot.EMOTIONS))
        self.assertEqual(report["search_reason"]["sentences"]["count"], 2)
        for example, replay in zip(ep.jsonl_rows(path), self.replay, strict=True):
            sid = example["sample_id"]
            self.assertEqual(sid, replay["sample_id"])
            messages = example["messages"]
            self.assertNotIn("<think>", cot.encode(messages))
            self.assertEqual(messages[0], {"role": "system", "content": cot.SFT_SYSTEM_PROMPT})
            for definition in cot.EMOTION_CRITERIA.values():
                self.assertIn(definition, messages[0]["content"])
            self.assertEqual(set(json.loads(messages[1]["content"])), {"target", "local_dialogue"})
            roles = [m["role"] for m in messages]
            if replay["searched"]:
                self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])
                self.assertEqual(json.loads(messages[2]["content"]), {"reason": example["search_reason"]})
                tool, = messages[2]["tool_calls"]
                self.assertEqual(tool["id"], messages[3]["tool_call_id"])
                self.assertEqual(tool["function"]["name"], messages[3]["name"])
                self.assertEqual(json.loads(tool["function"]["arguments"]), replay["query"])
                self.assertEqual(messages[3]["content"], replay["tool_output"])
            else:
                self.assertEqual(roles, ["system", "user", "assistant"])
                self.assertIsNone(example["search_reason"])
            final = json.loads(messages[-1]["content"])
            self.assertEqual(list(final), ["reason", "emotion"])
            self.assertEqual(final["reason"], example["final_reason"])
            self.assertEqual(final["emotion"], self.vault.get_gold(sid))
            self.assertEqual(final["reason"].startswith("The phrasing"), not example["blind_correct"])
        calls = list(ep.jsonl_rows(self.out / "raw_codex_calls_step1b_pass_c.jsonl"))
        self.assertEqual({sid for call in calls for sid in call["sample_ids"]},
                         {self.sample[i].sample_id for i in (1, 3)})
        for call in calls:
            self.assertEqual(call["raw_events"], [{"event": "raw\x85event"}])
            self.assertEqual(call["stdout"], "full\x85output")
            self.assertEqual(call["usage"], {"output_tokens": 42})
        snapshot = {p.name: p.read_bytes() for p in self.out.iterdir()}
        never = Mock(side_effect=AssertionError("already journaled"))
        self.assertEqual(self.run_stage(runner=never), report)
        self.assertEqual(snapshot, {p.name: p.read_bytes() for p in self.out.iterdir()})
        checkpoint = self.out / cot.CHECKPOINTS["pass_c"]
        checkpoint.write_bytes(checkpoint.read_bytes()[:9])
        self.assertEqual(self.run_stage("merge", runner=never), report)
        never.assert_not_called()

    def test_failed_star_retries_and_singleton_recovery(self):
        failed_id = self.sample[1].sample_id

        def wrong(system, prompt, **options):
            result = self.runner(system, prompt, **options)
            if system == cot.PASS_C_SYSTEM_PROMPT:
                answers = json.loads(result["text"].partition("\n")[2].rpartition("\n")[0])
                for answer in answers:
                    if answer["sample_id"] == failed_id:
                        answer["emotion"] = next(e for e in cot.EMOTIONS if e != answer["emotion"])
                result["text"] = cot.encode(answers)
            return result

        with self.assertRaisesRegex(RuntimeError, "STaR emotion mismatch"):
            self.run_stage(runner=wrong)
        self.assertFalse(list(self.out.glob("sft*")))
        calls = list(ep.jsonl_rows(self.out / "raw_codex_calls_step1b_pass_c.jsonl"))
        self.assertEqual([c["attempt"] for c in calls if len(c["sample_ids"]) == 2], [1, 2, 3])
        self.assertTrue(all(not c["accepted"] for c in calls if failed_id in c["sample_ids"]))
        self.assertEqual([r["sample_id"] for r in ep.jsonl_rows(self.out / cot.CHECKPOINTS["pass_c"])],
                         [self.sample[3].sample_id])
        self.assertEqual(self.run_stage()["total"], 4)
        self.assertEqual(list(ep.jsonl_rows(self.out / "raw_codex_calls_step1b_pass_c.jsonl"))[-1]["sample_ids"],
                         [failed_id])

    def test_population_and_option_guards(self):
        with self.assertRaises(ValueError):
            self.run_stage(workers=11)
        self.path.rename(self.root / blind_queries.REPLAY_1TO1)
        with self.assertRaisesRegex(ValueError, "incomplete train_balanced_1to1"):
            cot.run_pipeline(self.root, stage="pass_a", limit=1, runner=self.runner)

    def test_merge_rechecks_the_vault_and_saved_corrections(self):
        for stage in ("pass_a", "pass_b", "pass_c"):
            self.run_stage(stage)
        vault_path = self.root / "train_gold_vault.json"
        ep.write_json(vault_path, {self.sample[0].sample_id: {"fold": 0, "gold_emotion": "joy"}})
        with self.assertRaisesRegex(ValueError, "vault must contain exactly"):
            self.run_stage("merge")
        self.vault.save(vault_path)
        checkpoint = self.out / cot.CHECKPOINTS["pass_c"]
        answers = list(ep.jsonl_rows(checkpoint))
        answers[0]["emotion"] = next(e for e in cot.EMOTIONS if e != answers[0]["emotion"])
        checkpoint.write_text("".join(cot.encode(a) + "\n" for a in answers), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "STaR emotion mismatch"):
            self.run_stage("merge")
        self.assertFalse(list(self.out.glob("sft*")))

    def test_writer_real_population_and_round_trip(self):
        report = writer.build_writer_sft(self.out)
        path = self.out / "sft_writer_train_1892.jsonl"
        records = {r.record_id: r for r in self.store.fast_records}
        scenes = {scene_record_id(s): s for s in load_scenes(ep.ANON_DB_PATH, skip_empty=True)}
        guard = ep.WriterSourceGuard(self.store)
        expected = {sid for sid, source in guard.sources.items() if source == ("train", False)}
        seen = set()
        for row in ep.jsonl_rows(path):
            sid = row["record_id"]
            self.assertNotIn(sid, seen)
            seen.add(sid)
            scene, record = scenes[sid], records[sid]
            msgs = row["messages"]
            self.assertEqual(msgs[:2], [dict(role=m.role, content=m.content)
                                        for m in build_fast_writer_messages(scene)])
            self.assertEqual(msgs[2]["role"], "assistant")
            self.assertEqual(parse_fast_markdown(msgs[2]["content"], scene_metadata(scene, 8)), record)
        self.assertEqual(seen, expected)
        self.assertEqual(report["total"], 1892)
        self.assertEqual(sum(report["by_season"].values()), 1892)
        self.assertEqual(len(seen), 1892)
        self.assertEqual(report["sha256"], ep.file_hash(path))
        self.assertEqual(ep.read_json(self.out / "sft_writer_summary.json")["sha256"], report["sha256"])
        for forbidden in [("dev", False), ("test", False), ("unmapped", False), ("train", True)]:
            sid = next(s for s, source in guard.sources.items() if source == forbidden)
            with self.subTest(source=forbidden), self.assertRaises(PermissionError):
                writer.writer_example(scenes[sid], records[sid], guard)
