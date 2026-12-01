from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from route2_grpo.data import blind_queries as b, codex_clean as clean
from route2_grpo.protocol import episode_manifest as ep


def direct(sid):
    return dict(sample_id=sid, action="direct", emotion="joy", reason="She laughs.")


def search(sid):
    return dict(sample_id=sid, action="search_memory", people=["Nadia"], keywords=["wedding", "breakup"])


def response(rows):
    return dict(returncode=0, timed_out=False, text=json.dumps(rows), raw_events=[{"type":"turn.completed"}],
                usage={"output_tokens":17}, stderr="", stdout="raw stdout")


class BlindQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = ep.load_train_targets()
        cls.store = ep.load_composite_store()
        cls.sample = [next(t for t in cls.targets if t.season == season) for season in [1, 2, 3]]

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_pack_preserves_every_item_and_shared_script(self):
        for size in (1, 8, 300):
            groups = b.pack_zero_same_episode_batches(self.targets, size)
            self.assertEqual(Counter(t.sample_id for group in groups for t in group),
                             Counter(t.sample_id for t in self.targets))
            for group in groups:
                self.assertLessEqual(len(group), size)
                self.assertEqual(len({t.file_id for t in group}), len(group))
                self.assertEqual(len({(t.season,t.episode) for t in group}), len(group))
        with self.assertRaises(ValueError):
            b.pack_zero_same_episode_batches([], 0)

    def test_blind_projection_and_real_twelve_line_context(self):
        t = next(t for t in self.targets if t.utterance_id > 15 and len(b.blind_input(t)["local_dialogue"]) == 12)
        self.assertEqual(t.evaluation_only, {})
        payload = b.blind_input(t)
        self.assertEqual(set(payload), {"sample_id","local_dialogue","target"})
        self.assertEqual(payload["target"], {"speaker":t.speaker, "text":t.text})
        self.assertTrue(all(set(line) == {"speaker","text"} for line in payload["local_dialogue"]))
        for forbidden in ("gold_emotion", "014", "season", "episode"):
            self.assertNotIn(forbidden, b.SYSTEM_PROMPT + json.dumps(payload))
        self.assertNotRegex(b.SYSTEM_PROMPT + json.dumps(payload), r"S\d{2}E\d{2}")
        for definition in b.EMOTION_CRITERIA.values():
            self.assertIn(definition, b.SYSTEM_PROMPT)

    def test_array_response_strict_schema(self):
        a, c = direct("a"), search("c")
        self.assertEqual(b.parse_response(json.dumps([a]), ["a"]), [a])
        self.assertEqual(b.parse_response(json.dumps([c,a]), ["a","c"]), [a,c])
        for bad in (a, [], [a,a], [direct("b")], [a,c], [a|{"emotion":"happy"}],
                    [a|{"reason":" "}], [a|{"episode":2}], [c|{"people":"A"}],
                    [c|{"keywords":[1]}], [c|{"people":[], "keywords":[" "]}],
                    [a|{"action":"skip"}], [None]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                expected = "c" if isinstance(bad, list) and bad and isinstance(bad[0], dict) and bad[0].get("action") == "search_memory" else "a"
                b.parse_response(json.dumps(bad), [expected])
        with self.assertRaises(ValueError):
            b.parse_response('[{"sample_id":"a","sample_id":"b"}]', ["b"])

    def test_retry_split_raw_events_and_resume(self):
        targets = self.sample
        ids = [t.sample_id for t in targets]

        def runner(system, prompt, **kwargs):
            batch = json.loads(prompt)
            if len(batch) > 1:
                return response([]) | {"timed_out":True, "returncode":-124}
            return response([direct(batch[0]["sample_id"])])

        options = dict(allowed_ids=ids, protocol_sha256="fixture", batch_size=3, workers=2)
        rows = b.run_decisions(targets, self.root, **options, runner=runner)
        self.assertEqual(set(rows), set(ids))
        records = list(ep.jsonl_rows(self.root / b.RAW_LOG))
        self.assertEqual([r["attempt"] for r in records[:3]], [1,2,3])
        self.assertEqual(len(records), 6)
        for r in records:
            self.assertEqual(r["raw_events"], [{"type":"turn.completed"}])
            self.assertEqual(r["usage"]["output_tokens"],17)
            self.assertEqual(r["system_prompt"], b.SYSTEM_PROMPT)
            self.assertEqual(r["stdout"], "raw stdout")
        self.assertTrue(all(r["parent_batch_id"] == records[0]["batch_id"] for r in records[3:]))
        never_call = Mock(side_effect=AssertionError)
        before = (self.root / b.DECISIONS).read_bytes()
        self.assertEqual(b.run_decisions(targets, self.root, **options, runner=never_call), rows)
        self.assertEqual(before, (self.root / b.DECISIONS).read_bytes())
        never_call.assert_not_called()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            b.run_decisions(targets, self.root, **options, model="other", runner=never_call)

    def test_resume_after_interrupted_result_append(self):
        target = self.sample[:1]
        ids = [target[0].sample_id]
        opts = dict(allowed_ids=ids, protocol_sha256="fixture")
        rows = b.run_decisions(target, self.root, runner=lambda *a, **kw: response([direct(ids[0])]), **opts)
        path = self.root / b.DECISIONS
        prefix = path.read_bytes()[:21]
        path.write_bytes(prefix)
        # Simulate a complete raw event with a missing final LF as well.
        raw = self.root / b.RAW_LOG
        raw.write_bytes(raw.read_bytes().rstrip(b"\n"))
        never = Mock(side_effect=AssertionError)
        self.assertEqual(b.run_decisions(target, self.root, runner=never, batch_size=2, **opts), rows)
        self.assertEqual(len(list(ep.jsonl_rows(path))), 1)
        self.assertEqual(list(self.root.glob("*.partial"))[0].read_bytes(), prefix)
        self.assertTrue(raw.read_bytes().endswith(b"\n"))
        never.assert_not_called()

    def test_calibration_separate_arms_and_denominators(self):
        def runner(system, prompt, **kwargs):
            group = json.loads(prompt)
            return response([search(x["sample_id"]) if len(group)>1 or x["sample_id"] == self.sample[0].sample_id
                             else direct(x["sample_id"]) for x in group])
        report = b.calibrate(self.sample, {"v1_skipped_ids":[]}, 3, self.root, batch_size=3,
                             protocol_sha256="fixture", runner=runner)
        self.assertEqual(report["single_search_rate"], 1/3)
        self.assertEqual(report["batch_search_rate"], 1)
        self.assertEqual(report["query_agreement_among_both_searched"], 1)
        self.assertEqual(report["both_searched"], 1)
        self.assertFalse((self.root / b.DECISIONS).exists())
        self.assertEqual(b.stratified_sample(self.targets,set(),17), b.stratified_sample(self.targets[::-1],set(),17))

    def test_jsonl_concurrent_writes_preserve_nel(self):
        path = self.root / "events.jsonl"
        writer = clean.ThreadSafeJsonlWriter(path)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda i: writer.write({"i":i, "text":"a\x85b"}), range(100)))
        rows = list(ep.jsonl_rows(path))
        self.assertEqual(sorted(r["i"] for r in rows), list(range(100)))
        self.assertEqual({r["text"] for r in rows}, {"a\x85b"})

    def test_clean_transport_and_concurrent_roles(self):
        home = self.root / "fake_user"
        (home/".codex").mkdir(parents=True)
        (home/".codex/auth.json").write_text("{}")
        work = self.root / "isolation"
        answer = '{"type":"item.completed","item":{"type":"agent_message","text":"A\x85B"}}\n'
        usage = '{"type":"turn.completed","usage":{"output_tokens":7}}\n'
        process = Mock(returncode=0)
        process.communicate.return_value = (answer+usage, "")
        with patch.object(Path,"home",return_value=home), patch.object(clean.subprocess,"Popen",return_value=process) as popen:
            with ThreadPoolExecutor(8) as pool:
                paths = list(pool.map(lambda s: clean.prepare_shared_clean_env(work,s)[1], ["A","B"]*8))
            self.assertEqual(len(set(paths)),2)
            self.assertEqual({p.read_text() for p in paths},{"A","B"})
            res = clean.run_clean_codex("A","test",shared_run_dir=work)
        args = popen.call_args.args[0]
        env = popen.call_args.kwargs["env"]
        for opt in ("--ephemeral","--strict-config","--ignore-user-config","--ignore-rules","--json"):
            self.assertIn(opt,args)
        self.assertEqual(args[args.index("--sandbox")+1], "read-only")
        for name in clean.FEATURES_OFF:
            self.assertIn(f"features.{name}=false",args)
        self.assertTrue(set(clean.STRIPPED_ENV_KEYS).isdisjoint(env))
        self.assertEqual(env["CODEX_EXEC_SERVER_URL"],"none")
        self.assertEqual((env["HOME"],env["CODEX_HOME"],env["TMPDIR"]),
                         tuple(str(work/s) for s in ("home","codex","tmp")))
        self.assertEqual(res["stdout"],answer+usage)
        self.assertEqual((res["text"],res["usage"],len(res["raw_events"])), ("A\x85B",{"output_tokens":7},2))

    def test_real_replay_both_sources_direct_and_causal_assertions(self):
        for t, source in [(self.sample[0],"step1a_v2"), (self.sample[2],"exp018_reused")]:
            row = b.replay_one(t, 2, source, search(t.sample_id), self.store)
            self.assertEqual(row["query_source"], source)
            self.assertEqual(row["char_len"], len(row["round2_user_payload"]))
            self.assertEqual(json.loads(row["round2_user_payload"])["tool_output"], row["tool_output"])
            self.assertTrue(all(h["end_order"] < t.target_order and h["end_scene_pk"] != t.scene_pk
                                for h in row["recalled_fast_records"]))
            if t.season == 1:
                self.assertEqual(row["recalled_card_ids"], [])
            else:
                self.assertTrue(row["recalled_fast_records"])
                self.assertTrue(row["recalled_card_ids"])
                for cid in row["recalled_card_ids"]:
                    self.assertLess(self.store._cards[cid].season_end,t.season)
        t = self.sample[0]
        with patch.object(b, "retrieve", side_effect=AssertionError):
            row = b.replay_one(t, 1, "step1a_v2", direct(t.sample_id), self.store)
        self.assertEqual(row["round1_direct_prediction"]["emotion"], "joy")
        self.assertIsNone(row["round2_user_payload"])
        hit = Mock(record=Mock(end_order=t.target_order, end_scene_pk=-1))
        for bad in [Mock(fast_records=[hit], character_cards=[]),
                    Mock(fast_records=[Mock(record=Mock(end_order=0,end_scene_pk=t.scene_pk))], character_cards=[]),
                    Mock(fast_records=[], character_cards=[Mock(season_end=t.season)])]:
            with patch.object(b,"retrieve",return_value=bad), self.assertRaises(AssertionError):
                b.replay_one(t,1,"step1a_v2",search(t.sample_id),self.store)

    def test_full_population_publication_and_source_merge(self):
        # Retrieval and payloads are tested on the real store above. Here isolate the
        # expensive inner loop to exercise the production merge and atomic publication.
        audit = ep.audit_exp018_queries()
        decisions = {s: direct(s) for s in audit["pending_ids"]}
        folds = {t.sample_id: i % 3 for i, t in enumerate(self.targets)}
        manifest = dict(protocol_sha256="fixture", fold_of_sample=folds)
        def fake_replay(t, fold, source, decision, store):
            self.assertEqual(decision["sample_id"], t.sample_id)
            return dict(sample_id=t.sample_id, fold=fold, query_source=source,
                        searched=decision["action"] == "search_memory", recalled_fast_records=[],
                        recalled_card_ids=[])
        with patch.object(b, "replay_one", fake_replay):
            summary = b.replay_train_all_queries(self.root, manifest, audit, decisions)
        path = self.root / b.REPLAY
        self.assertEqual((summary["total"], summary["exp018_reused"], summary["step1a_v2"]), (9638,2238,7400))
        self.assertEqual(summary["replay_sha256"], ep.file_hash(path))
        self.assertEqual({r["sample_id"] for r in ep.jsonl_rows(path)}, set(folds))
        self.assertEqual(ep.read_json(self.root / "replay_summary.json"), summary)

    def test_incomplete_replay_never_publishes(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            b.replay_train_all_queries(self.root, {"fold_of_sample":{}}, {"reused_queries":{}, "pending_ids":[]}, {})
        self.assertFalse((self.root / b.REPLAY).exists())
