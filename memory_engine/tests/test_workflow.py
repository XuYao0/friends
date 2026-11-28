"""Offline integration tests. All writable fixtures live in the package directory."""

import io
import json
import sqlite3
import subprocess
import sys
import unittest
from collections import Counter
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from unittest.mock import patch
from urllib.error import HTTPError, URLError

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))
from memory_engine import (
    EMOTIONS, SEARCH_MEMORY_TOOL, CharacterCard, FastMemoryRecord, LLMMessage, MemoryStore,
    MockLLMClient, OpenAIChatClient, OpenAIResponsesClient, StageAConfig, StageBConfig, ToolCall,
    build_fast_memory, build_recognizer_messages, build_slow_cards, classification_metrics,
    get_local_context, load_exp014_flags, load_meld_targets, load_scenes, parse_emotion_prediction,
    run_stage_b, scene_record_id,
)
from memory_engine.db import _connect

DB = PACKAGE.parents[1] / "experiment/MELD_Friends_DB/meld_friends.sqlite3"
FLAGS = PACKAGE.parents[1] / "experiment/014_MELD_long_history"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def snapshot(path):
    return {p.relative_to(path): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in path.rglob("*") if p.is_file()}


class Recorder(MockLLMClient):
    def __init__(self, mode="auto"):
        super().__init__(mode)
        self.calls = []
        self.lock = Lock()

    def complete(self, messages, **kwargs):
        with self.lock:
            self.calls.append((deepcopy(messages), kwargs))
        result = super().complete(messages, **kwargs)
        result.usage = {"total_tokens": 5}
        return result


class DiskTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=PACKAGE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root / "memory"
        self.output = self.root / "predictions"


class InputTests(unittest.TestCase):
    def test_real_exp014_projection(self):
        flags = load_exp014_flags(FLAGS)
        self.assertEqual(len(flags), 13708)
        self.assertEqual(sum(f["needs_long_history"] for f in flags.values()), 2000)
        self.assertEqual(flags["MELD:test:dia0:utt0"], {
            "needs_long_history": False, "type": None,
            "reason": "The unusual numbers on the mugs give Mark an immediate reason to ask about them."})
        self.assertEqual(flags["MELD:test:dia0:utt2"]["type"], "relationship_history")

    def test_all_real_scene_ids_including_double_episodes_and_empty_scenes(self):
        scenes = load_scenes(DB)
        with closing(_connect(DB)) as db:
            n, = db.execute("SELECT count(*) FROM scenes").fetchone()
            nonempty, = db.execute("SELECT count(DISTINCT scene_pk) FROM script_utterances").fetchone()
        self.assertEqual(len({s.file_id for s in scenes}), 227)
        self.assertEqual(len(scenes), n)
        self.assertEqual(len({scene_record_id(s) for s in scenes}), n)
        self.assertEqual(sum(bool(s.utterances) for s in scenes), nonempty)

    def test_full_dialogue_and_scene_modes(self):
        target = next(t for t in load_meld_targets(DB, "train") if t.utterance_id > 20
                      and len(get_local_context(DB, t, window=None)) > 12)
        for mode in ("meld_dialog", "same_scene"):
            full = get_local_context(DB, target, mode, None)
            self.assertEqual(full, get_local_context(DB, target, mode, 10000))
            self.assertEqual(full[-2:], get_local_context(DB, target, mode, 2))
            self.assertTrue(all(u.order < target.target_order or
                                (u.is_same_turn_prefix and u.end_char == target.start_char)
                                for u in full))
        with self.assertRaisesRegex(ValueError, "explicit"):
            get_local_context(DB, target, "script_window", None)

    def test_strict_emotion_json(self):
        for label in EMOTIONS:
            self.assertEqual(parse_emotion_prediction('```json\n' + json.dumps({
                "emotion": label, "reason": "A reason."}) + '\n```')["emotion"], label)
        for invalid in ('{"emotion":"happy","reason":"ok"}', "neutral", "[]", "{}",
                        '{"emotion":"joy","reason":""}', '{"emotion":"joy","reason":12}'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_emotion_prediction(invalid)


class TransportTests(DiskTest):
    def test_http_clients_native_continuation_and_credential_isolation(self):
        target = load_meld_targets(DB)[0]
        empty_output = f"Current position: S{target.season:02d}E{target.episode:02d}\n\nNo matching prior memory."
        label = '{"emotion":"joy","reason":"They celebrate."}'
        args = json.dumps({"people": ["Ross"], "keywords": ["fight"]})
        usage = {"total_tokens": 11}
        native = [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"},
                  {"type": "function_call", "id": "fc_1", "call_id": "call_1",
                   "name": "search_memory", "arguments": args}]
        chat_call = {"id": "call_1", "type": "function",
                     "function": {"name": "search_memory", "arguments": args}}
        for endpoint in ("chat", "responses"):
            with self.subTest(endpoint=endpoint):
                options = dict(model="alias", api_key_env="WORKFLOW_FIXTURE", base_url="https://example.test/v1/",
                               reasoning_effort="low", timeout_s=9)
                if endpoint == "chat":
                    client = OpenAIChatClient(**options, max_token_field="max_tokens")
                    outputs = [{"choices": [{"finish_reason": "tool_calls", "message": {
                        "content": None, "tool_calls": [chat_call], "reasoning_content": "native thought"}}]},
                               {"choices": [{"finish_reason": "stop", "message": {"content": label}}]}]
                else:
                    client = OpenAIResponsesClient(**options, instructions="Protocol preface.")
                    outputs = [{"output": native}, {"output": [{"type": "message", "content": [
                        {"type": "output_text", "text": label}]}]}]
                outputs = [o | {"model": f"actual-version-{i}", "usage": usage} for i, o in enumerate(outputs)]
                requests = []
                credential = "only-for-http-header"

                def http(request, timeout):
                    self.assertEqual(timeout, 9)
                    self.assertEqual(request.get_header("Authorization"), "Bearer " + credential)
                    self.assertTrue(request.full_url.endswith("/chat/completions" if endpoint == "chat"
                                                              else "/responses"))
                    requests.append(json.loads(request.data))
                    return io.BytesIO(json.dumps(outputs[len(requests) - 1]).encode())

                config = StageBConfig(DB, self.store, self.output / endpoint, limit=1)
                with patch("memory_engine.llm.os.environ", {"WORKFLOW_FIXTURE": credential}), \
                     patch("urllib.request.urlopen", side_effect=http):
                    summary = run_stage_b(client, config)
                self.assertEqual(summary["errors"], 0)
                self.assertEqual(summary["usage"], {"total_tokens": 22})
                self.assertEqual(summary["response_models"], ["actual-version-0", "actual-version-1"])
                initial, continuation = requests
                self.assertEqual(initial["tool_choice"], "auto")
                self.assertEqual(initial["model"], "alias")
                self.assertNotIn("tools", continuation)
                if endpoint == "chat":
                    self.assertEqual(initial["max_tokens"], 512)
                    self.assertEqual(initial["reasoning_effort"], "low")
                    self.assertEqual(initial["tools"][0]["function"], asdict(SEARCH_MEMORY_TOOL))
                    assistant, tool = continuation["messages"][-2:]
                    self.assertEqual(assistant["tool_calls"], [chat_call])
                    self.assertEqual(assistant["reasoning_content"], "native thought")
                    self.assertEqual(tool["tool_call_id"], "call_1")
                    self.assertEqual(tool["role"], "tool")
                else:
                    self.assertIn("Protocol preface.", initial["instructions"])
                    self.assertIn("Identify the target speaker", initial["instructions"])
                    self.assertEqual(initial["max_output_tokens"], 512)
                    self.assertEqual(initial["reasoning"], {"effort": "low"})
                    self.assertEqual(initial["tools"], [{"type": "function", **asdict(SEARCH_MEMORY_TOOL)}])
                    self.assertEqual(continuation["input"][-3:-1], native)
                    self.assertEqual(continuation["input"][-1], {"type": "function_call_output",
                                     "call_id": "call_1", "output": empty_output})
                self.assertEqual([r["raw"] for r in rows(config.output_dir / "trace.jsonl")], outputs)
                self.assertEqual(rows(config.output_dir / "predictions.jsonl")[0]["prediction"]["emotion"], "joy")
                self.assertNotIn(credential, repr(client))
                self.assertNotIn(credential, repr(requests))
                for path in config.output_dir.iterdir():
                    self.assertNotIn(credential, path.read_text())

    def test_recognition_preserves_failed_responses_and_http_retries(self):
        client = OpenAIResponsesClient("alias", api_key_env="WORKFLOW_FIXTURE", allow_empty_api_key=True)
        retry = HTTPError("https://example.test", 429, "retry", {}, io.BytesIO(b'{"error":"busy"}'))
        # The service returned a billed response but malformed function arguments.
        raw = {"model": "actual", "usage": {"total_tokens": 9}, "output": [
            {"type": "function_call", "call_id": "call", "name": "search_memory", "arguments": "bad"}]}
        config = StageBConfig(DB, self.store, self.output, limit=1)
        with patch("urllib.request.urlopen", side_effect=[retry, io.BytesIO(json.dumps(raw).encode())]), \
             patch("time.sleep"):
            failed = run_stage_b(client, config)
        event, = rows(self.output / "trace.jsonl")
        self.assertEqual((event["raw"], event["usage"], event["response_model"]), (raw, raw["usage"], "actual"))
        self.assertEqual(event["prior_http_responses"], [{"status_code": 429, "raw": {"error": "busy"}}])
        self.assertEqual(failed["usage"], raw["usage"])
        run_stage_b(MockLLMClient("direct"), replace(config, resume=False))
        self.assertEqual(rows(self.output / "trace.jsonl")[0], event)

    def test_direct_stop_and_local_http_options(self):
        messages = [LLMMessage("user", "Predict")]
        for client, response in [
            (OpenAIChatClient("local"), {"choices": [{"message": {"content": "answer"},
                                                      "finish_reason": "stop"}]}),
            (OpenAIResponsesClient("local"), {"output": [{"type": "output_text", "text": "answer"}]})
        ]:
            client.allow_empty_api_key = True
            raw = response | {"model": "local-release"}
            with patch("memory_engine.llm.os.environ", {}), patch("urllib.request.urlopen",
                       return_value=io.BytesIO(json.dumps(raw).encode())) as http:
                answer = client.complete(messages, temperature=None, response_format={"type": "json_object"})
            request = http.call_args.args[0]
            payload = json.loads(request.data)
            self.assertIsNone(request.get_header("Authorization"))
            self.assertNotIn("temperature", payload)
            if isinstance(client, OpenAIChatClient):
                self.assertEqual(payload["max_completion_tokens"], 1024)
                self.assertEqual(payload["response_format"]["type"], "json_object")
            else:
                self.assertEqual(payload["text"]["format"]["type"], "json_object")
            self.assertEqual((answer.text, answer.finish_reason, answer.tool_calls), ("answer", "stop", []))
            self.assertEqual(answer.raw, raw)

    def test_retry_only_transient_and_require_configured_key(self):
        client = OpenAIChatClient("alias", api_key_env="TEST_FIXTURE_KEY", max_retries=3)
        with patch("memory_engine.llm.os.environ", {}), patch("urllib.request.urlopen") as http:
            with self.assertRaisesRegex(ValueError, "TEST_FIXTURE_KEY"):
                client.complete([])
            http.assert_not_called()
        client.allow_empty_api_key = True
        def failure(code):
            return HTTPError("https://example.test", code, "fixture", {}, None)
        ok = io.BytesIO(b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"model":"m"}')
        with patch("urllib.request.urlopen", side_effect=[failure(429), failure(503), URLError("offline"), ok]), \
             patch("time.sleep") as sleep:
            self.assertEqual(client.complete([]).text, "ok")
            self.assertEqual(sleep.call_count, 3)
        with patch("urllib.request.urlopen", side_effect=failure(401)) as http:
            with self.assertRaisesRegex(RuntimeError, "401"):
                client.complete([])
            self.assertEqual(http.call_count, 1)

    def test_responses_prefers_final_answer_over_commentary(self):
        raw = {
            "model": "m",
            "status": "completed",
            "output": [
                {"type": "message", "phase": "commentary",
                 "content": [{"type": "output_text", "text": '{"draft": true}'}]},
                {"type": "message", "phase": "final_answer",
                 "content": [{"type": "output_text", "text": '{"emotion":"anger","reason":"Clear."}'}]},
            ],
        }
        parsed = OpenAIResponsesClient.parse_response(raw)
        self.assertEqual(parsed.text, '{"emotion":"anger","reason":"Clear."}')
        # Without phase labels, all message output_text chunks are retained.
        plain = {"model": "m", "status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "part1"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "part2"}]},
        ]}
        self.assertEqual(OpenAIResponsesClient.parse_response(plain).text, "part1part2")


class BuilderTests(DiskTest):
    def test_independent_scenes_parallel_skip_failure_resume_and_overwrite(self):
        config = StageAConfig(DB, self.store, seasons=[1], episodes=[1], max_workers=2,
                              max_keywords=1, max_parse_retries=1)
        scenes = load_scenes(DB, [1], [1], skip_empty=True)
        by_id = {scene_record_id(s): s for s in scenes}
        broken = scene_record_id(scenes[1])
        barrier = Barrier(2, timeout=5)
        lock = Lock()
        observed = []

        class Writer(Recorder):
            def complete(self, messages, **kwargs):
                data = messages[1].content
                with lock:
                    observed.append(data)
                    wait = len(observed) <= 2
                if wait:
                    barrier.wait()
                result = super().complete(messages, **kwargs)
                if data.splitlines()[0] == f"Scene: {broken}":
                    result.text = "unparseable"
                return result

        first = build_fast_memory(Writer(), config)
        self.assertEqual(first["errors"], 1)
        self.assertGreater(first["skipped_by_model"], 0)
        self.assertEqual(first["written"] + first["skipped_by_model"] + 1, len(scenes))
        self.assertEqual(first["usage"]["total_tokens"], 5 * (len(scenes) + 1))
        for data in observed:
            scene = by_id[data.splitlines()[0].removeprefix("Scene: ")]
            dialogue = "\n".join(f"{u.speaker}: {u.text}" for u in scene.utterances)
            self.assertEqual(data, f"Scene: {scene_record_id(scene)}\n"
                             f"Present: {', '.join(scene.present_speakers)}\n\nDialogue:\n{dialogue}")
        trace = rows(self.store / "stage_a_fast_trace.jsonl")
        self.assertEqual(len(trace), len(scenes) + 1)
        self.assertTrue(all("latency_s" in r and "response_model" in r and "request_model" in r for r in trace))
        self.assertEqual(build_slow_cards(Recorder(), config)["incomplete_seasons"], [1])
        client = Recorder()
        second = build_fast_memory(client, config)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(second["resumed_existing"], len(scenes) - 1)
        self.assertEqual(second["errors"], 0)
        self.assertEqual(build_fast_memory(client, config)["resumed_existing"], len(scenes))
        self.assertEqual(len(client.calls), 1)
        rebuilt = build_fast_memory(client, replace(config, overwrite=True))
        self.assertEqual(rebuilt["resumed_existing"], 0)
        records = MemoryStore(self.store).fast_records
        self.assertEqual({r.record_id for r in records}, set(by_id))
        for record in records:
            self.assertLessEqual(len(record.keywords), 1)
            self.assertEqual(record.start_scene_pk, record.end_scene_pk)
            self.assertEqual(record.end_order, by_id[record.record_id].end_order)

    def test_colliding_episode_files_keep_stable_ids_across_filters(self):
        db_path = self.root / "collision.sqlite3"
        with closing(sqlite3.connect(db_path)) as db:
            db.executescript("""
                CREATE TABLE script_files(id, filename, season, episode);
                CREATE TABLE episode_coverage(file_id, episode);
                CREATE TABLE scenes(id, file_id, scene_id, description);
                CREATE TABLE script_utterances(id, scene_pk, speaker, text);
                INSERT INTO script_files VALUES (1,'first',1,1),(2,'double',1,1);
                INSERT INTO episode_coverage VALUES (1,1),(2,1),(2,2);
                INSERT INTO scenes VALUES (1,1,1,''),(2,2,1,'');
                INSERT INTO script_utterances VALUES (1,1,'Ross','Hi.'),(2,2,'Rachel','Hello.');
            """)
        config = StageAConfig(db_path, self.store, episodes=[2])
        self.assertEqual(build_fast_memory(Recorder(), config)["skipped_by_model"], 1)
        expanded = build_fast_memory(Recorder(), replace(config, episodes=[1]))
        self.assertEqual(expanded["resumed_existing"], 1)
        self.assertEqual(expanded["skipped_by_model"], 1)
        ids = {r.record_id for r in MemoryStore(self.store).fast_records}
        self.assertEqual(ids, {"S01E01_f1_sc01", "S01E01_f2_sc01"})

    def test_fast_keyword_limit_above_eight_survives_disk_reload(self):
        class ManyKeywords(Recorder):
            def complete(self, messages, **kwargs):
                result = super().complete(messages, **kwargs)
                result.text = result.text.replace("- Keywords: ", "- Keywords: " +
                                                  ", ".join(str(i) for i in range(15)) + ", ")
                return result
        config = StageAConfig(DB, self.store, seasons=[1], episodes=[1], max_keywords=11)
        self.assertEqual(build_fast_memory(ManyKeywords(), config)["errors"], 0)
        records = [r for r in MemoryStore(self.store).fast_records if not r.skipped]
        self.assertTrue(records)
        self.assertTrue(all(len(r.keywords) == 11 for r in records))

    def test_slow_order_previous_card_and_character_specific_evidence(self):
        config = StageAConfig(DB, self.store, seasons=[2, 1], episodes=[1], characters=["Ross"],
                              min_extra_character_scenes=2)
        build_fast_memory(Recorder(), config)
        store = MemoryStore(self.store)
        records = sorted(store.fast_records, key=lambda r: r.start_order)
        for r in [r for r in records if r.season == 1 and not r.skipped][:2]:
            store.save_fast_record(replace(r, mentioned=["Recurring Fixture", "recurring fixture"]))
        records = sorted(store.fast_records, key=lambda r: r.start_order)
        client = Recorder()
        stats = build_slow_cards(client, config)
        self.assertEqual(stats["errors"], 0)
        calls = [json.loads(messages[1].content) for messages, _ in client.calls]
        self.assertEqual([d["season_end"] for d in calls], sorted(d["season_end"] for d in calls))
        self.assertEqual([d["season_end"] for d in calls if d["character"] == "Recurring Fixture"], [1])
        ross = [d for d in calls if d["character"] == "Ross"]
        self.assertEqual(len(ross), 2)
        self.assertIsNone(ross[0]["previous_card"])
        self.assertIn("# S01_end:Ross", ross[1]["previous_card"])
        for d in calls:
            expected = [r.record_id for r in records if r.season == d["season_end"] and not r.skipped
                        and d["character"] in r.present + r.mentioned]
            self.assertEqual([md.splitlines()[0][2:] for md in d["season_memories"]], expected)
        self.assertEqual(build_slow_cards(client, config)["resumed_existing"], len(calls))
        self.assertEqual(len(client.calls), len(calls))
        self.assertEqual(len(MemoryStore(self.store).character_cards), stats["written"])
        self.assertEqual(len(rows(self.store / "stage_a_slow_trace.jsonl")), len(calls))


class RecognitionTests(DiskTest):
    def setUp(self):
        super().setUp()
        self.config = StageBConfig(DB, self.store, self.output, seasons=[2], episodes=[1], limit=1)
        self.target = next(t for t in load_meld_targets(DB, seasons=2) if t.episode == 1)

    def test_direct_one_call_no_label_or_annotation_leakage_and_resume(self):
        target = replace(self.target, evaluation_only={"gold_emotion": "PRIVATE_GOLD_MARKER"})
        flag = {"needs_long_history": True, "type": "other", "reason": "PRIVATE_014_MARKER"}
        client = Recorder("direct")
        config = replace(self.config, exp014_dir=FLAGS)
        with patch("memory_engine.stage_b.load_meld_targets", return_value=[target]), \
             patch("memory_engine.stage_b.load_exp014_flags", return_value={target.sample_id: flag}):
            first = run_stage_b(client, config)
            disk = snapshot(self.output)
            resumed = run_stage_b(client, config)
        self.assertEqual(first["search_trigger_rate"], 0.0)
        self.assertEqual(first["breakdown"]["not_searched"]["completed"], 1)
        self.assertEqual(first["breakdown"]["exp014_positive"]["completed"], 1)
        self.assertEqual(first["breakdown"]["exp014_negative"]["completed"], 0)
        self.assertEqual(resumed["resumed_existing"], 1)
        self.assertEqual(resumed["usage"], first["usage"])
        self.assertEqual(len(client.calls), 1)
        messages, kwargs = client.calls[0]
        self.assertEqual(kwargs["tools"], [SEARCH_MEMORY_TOOL])
        self.assertEqual(kwargs["tool_choice"], "auto")
        self.assertEqual(json.loads(messages[1].content)["target"], target.actor_input())
        self.assertEqual(messages, build_recognizer_messages(self.target, get_local_context(DB, self.target, window=None)))
        self.assertNotIn("PRIVATE", repr(messages))
        record, = rows(self.output / "predictions.jsonl")
        self.assertEqual(record["gold_emotion"], "PRIVATE_GOLD_MARKER")
        self.assertEqual(record["exp014"], flag)
        self.assertEqual(record["final_messages"], [asdict(m) for m in messages])
        self.assertFalse(record["correct"])
        for name in ("predictions.jsonl", "trace.jsonl"):
            self.assertEqual(disk[Path(name)], snapshot(self.output)[Path(name)])

    def _seed_store(self):
        store = MemoryStore(self.store)
        target = self.target
        for i in range(16):
            store.save_fast_record(FastMemoryRecord(
                f"past-{i}", 1, 1, 1, i, i, i, i, i, i, [target.speaker], [],
                ["history" if i < 12 else "unrelated"], "ongoing", "A past encounter.", ["They talked."]))
        example = store.fast_records[0]
        store.save_fast_record(replace(example, record_id="forbidden-future",
                                       end_order=target.target_order))
        store.save_fast_record(replace(example, record_id="forbidden-current-scene",
                                       start_scene_pk=target.scene_pk, end_scene_pk=target.scene_pk))
        for season in (1, 2, 3):
            store.save_character_card(CharacterCard(character=target.speaker, season_end=season,
                card_id=f"card-{season}", traits_habits=[], relationships=[], recent_arcs=[]))
        return store

    def test_native_search_causal_five_plus_two_and_injection(self):
        self._seed_store()
        before = snapshot(self.store)
        target = replace(self.target, evaluation_only={"gold_emotion": "PRIVATE_GOLD_MARKER"})
        # Force a known event query independently of the chosen MELD line's wording.
        class Search(Recorder):
            def complete(self, messages, **kwargs):
                result = super().complete(messages, **kwargs)
                for call in result.tool_calls:
                    call.arguments["keywords"] = ["history"]
                return result
        client = Search("search")
        with patch("memory_engine.stage_b.load_meld_targets", return_value=[target]):
            stats = run_stage_b(client, replace(self.config, inject_present_cards=True))
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(stats["usage"], {"total_tokens": 10})
        self.assertEqual(stats["avg_recalled_fast"], 7.)
        self.assertEqual(stats["avg_recalled_cards"], 1.)
        self.assertEqual(stats["search_trigger_rate"], 1.)
        self.assertEqual(stats["breakdown"]["searched"]["completed"], 1)
        self.assertEqual(client.calls[1][1]["tools"], [])
        record, = rows(self.output / "predictions.jsonl")
        self.assertEqual(record["injected_card_ids"], ["card-1"])
        self.assertEqual(record["recalled_card_ids"], ["card-1"])
        self.assertEqual(len(record["search_calls"]), 1)
        self.assertEqual(Counter(h["slot_source"] for h in record["recalled_fast_records"]),
                         {"bm25": 5, "recent_update": 2})
        messages = client.calls[1][0]
        self.assertEqual([m.role for m in messages], ["system", "user", "assistant", "tool"])
        self.assertEqual(messages[-2].tool_calls[0].id, messages[-1].tool_call_id)
        for marker in ("[BM25 #5 | 1 season earlier]", "[Recent Update #2 | 1 season earlier]",
                       "[Character Card | end of S01, previous season]", "# card-1"):
            self.assertIn(marker, messages[-1].content)
        for marker in ("PRIVATE", "forbidden-", "card-2", "card-3"):
            self.assertNotIn(marker, repr(client.calls))
        self.assertEqual(snapshot(self.store), before)

    def test_recent_updates_without_keyword_hit_and_clean_baseline(self):
        self._seed_store()
        class NoHit(Recorder):
            def complete(self, messages, **kwargs):
                result = super().complete(messages, **kwargs)
                for call in result.tool_calls:
                    call.arguments["keywords"] = ["missing anchor"]
                return result
        self.assertFalse(self.config.require_keyword_hit_for_update)
        client = NoHit("search")
        stats = run_stage_b(client, self.config)
        self.assertEqual(stats["avg_recalled_fast"], 2.)
        client.calls.clear()
        cfg = replace(self.config, inject_present_cards=True, disable_search=True, resume=False)
        stats = run_stage_b(client, cfg)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0][1]["tools"], [])
        self.assertEqual(stats["search_trigger_rate"], 0)
        self.assertNotIn("prior_character_cards", client.calls[0][0][1].content)
        self.assertEqual(rows(self.output / "predictions.jsonl")[0]["injected_card_ids"], [])

    def test_balanced_sampling_seed_filters_and_positive_only(self):
        cfg = replace(self.config, splits=["train"], episodes=None, exp014_dir=FLAGS,
                      subset="balanced_1to1", limit=11, resume=False)
        def sample(config):
            summary = run_stage_b(Recorder("direct"), config)
            data = rows(self.output / "predictions.jsonl")
            self.assertEqual(summary["completed"], len(data))
            self.assertEqual(json.loads((self.output / "summary.json").read_text()), summary)
            self.assertTrue(all(r["split"] == "train" and r["season"] == 2 for r in data))
            return {r["sample_id"] for r in data}, summary["breakdown"]
        ids, breakdown = sample(cfg)
        self.assertEqual([breakdown[k]["completed"] for k in ("exp014_positive", "exp014_negative")], [5, 5])
        self.assertEqual(ids, sample(cfg)[0])
        self.assertNotEqual(ids, sample(replace(cfg, seed=43))[0])
        _, positive = sample(replace(cfg, subset="014_positive"))
        self.assertEqual(positive["exp014_positive"]["completed"], 11)
        self.assertEqual(positive["exp014_negative"]["completed"], 0)

    def test_failed_prediction_retry_repair_and_resume(self):
        class Invalid(Recorder):
            def complete(self, messages, **kwargs):
                response = super().complete(messages, **kwargs)
                response.text = '{"emotion":"wrong","reason":"fixture"}'
                return response
        bad = Invalid("direct")
        failed = run_stage_b(bad, self.config)
        self.assertEqual((failed["completed"], failed["errors"]), (0, 1))
        self.assertEqual(len(bad.calls), 2)
        self.assertEqual(bad.calls[-1][1]["tools"], [])
        path = self.output / "predictions.jsonl"
        self.assertIsNone(rows(path)[0]["prediction"])
        with path.open("ab") as stream:
            stream.write(b'{"sample_id":')
        good = Recorder("direct")
        recovered = run_stage_b(good, self.config)
        self.assertEqual((recovered["errors"], recovered["completed"], recovered["resumed_existing"]), (0, 1, 0))
        self.assertEqual([r["status"] for r in rows(path)], ["error", "success"])
        self.assertEqual(recovered["usage"], {"total_tokens": 15})
        self.assertEqual(run_stage_b(good, self.config)["resumed_existing"], 1)
        self.assertEqual(len(good.calls), 1)

    def test_multiple_calls_per_round_and_final_round_tool_limit(self):
        class Multi(Recorder):
            def complete(self, messages, **kwargs):
                result = super().complete(messages, **kwargs)
                if kwargs["tools"]:
                    round_no = 1 + sum(m.role == "assistant" for m in messages)
                    result.tool_calls = [
                        ToolCall(f"r{round_no}-{p}", "search_memory", {"people": [p], "keywords": []})
                        for p in ("Ross", "Rachel")]
                    result.text = ""
                return result

        client = Multi()
        summary = run_stage_b(client, replace(self.config, max_search_rounds=2))
        self.assertEqual(summary["completed"], 1)
        self.assertEqual([len(args["tools"]) for _, args in client.calls], [1, 1, 0])
        row, = rows(self.output / "predictions.jsonl")
        calls = [s["id"] for s in row["search_calls"]]
        outputs = [m["tool_call_id"] for m in row["final_messages"] if m["role"] == "tool"]
        self.assertEqual(calls, ["r1-Ross", "r1-Rachel", "r2-Ross", "r2-Rachel"])
        self.assertEqual(calls, outputs)
        client.calls.clear()
        zero = run_stage_b(client, replace(self.config, resume=False, max_search_rounds=0))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0][1]["tools"], [])
        self.assertEqual(zero["search_trigger_rate"], 0.)

    def test_hand_calculated_metrics_fixed_seven(self):
        metrics = classification_metrics([("joy", "joy"), ("joy", "neutral"), ("joy", "joy"),
                                         ("neutral", "neutral"), ("anger", "joy")])
        # joy: TP=2, FP=1, FN=1; neutral: TP=1, FP=1, FN=0; anger: TP=0.
        self.assertEqual(metrics["completed"], 5)
        self.assertAlmostEqual(metrics["accuracy"], 3/5)
        self.assertAlmostEqual(metrics["macro_f1"], 4/21)
        self.assertAlmostEqual(metrics["weighted_f1"], 8/15)
        self.assertEqual(metrics["per_class_f1"], {c: 2/3 if c in ("joy", "neutral") else 0 for c in EMOTIONS})
        self.assertEqual(classification_metrics([])["macro_f1"], 0)


class CliTests(DiskTest):
    def test_independent_cli_commands_and_config_overrides(self):
        common = [sys.executable, "-B", "-W", "error", "-m", "memory_engine.cli"]
        source = ["--db-path", str(DB), "--store-dir", str(self.store), "--episodes", "1"]
        def run(command, *flags):
            proc = subprocess.run([*common, command, *source, *flags], cwd=PACKAGE.parent,
                                  capture_output=True, text=True, check=True)
            self.assertEqual(proc.stderr, "")
            return json.loads(proc.stdout)
        fast = run("build-fast", "--seasons", "1", "--max-keywords", "2", "--max-workers", "2")
        self.assertGreater(fast["written"], 0)
        slow = run("build-slow", "--seasons", "1", "--characters", "Ross")
        self.assertEqual(slow["written"], 1)
        summary = run("recognize", "--seasons", "2", "--limit", "2", "--output-dir", str(self.output),
                      "--disable-search", "--local-window", "3", "--temperature", "none",
                      "--bm25-slots", "5", "--people-weight", "1.75", "--no-prefer-people-match",
                      "--no-enable-recency-slot", "--context-mode", "script_window")
        self.assertEqual((summary["errors"], summary["completed"]), (0, 2))
        for key, value in {"context_mode": "script_window", "bm25_slots": 5, "temperature": None,
                           "enable_recency_slot": False, "people_weight": 1.75,
                           "prefer_people_match": False, "local_window": 3}.items():
            self.assertEqual(summary["config"][key], value)

    def test_module_demo_smoke(self):
        command = [sys.executable, "-B", "-W", "error", "-m", "memory_engine.cli", "demo",
                   "--output-dir", str(self.root), "--limit", "3"]
        proc = subprocess.run(command, cwd=PACKAGE.parent, capture_output=True, text=True, check=True)
        self.assertEqual(proc.stderr, "")
        report = json.loads(proc.stdout)
        self.assertEqual(report["recognition"]["completed"], 3)
        self.assertEqual(report["recognition"]["response_models"], ["offline-mock"])
        self.assertEqual(report["recognition"]["search_trigger_rate"], 1)
        self.assertEqual(len(report["artifacts"]), 7)
        self.assertTrue(all(Path(p).is_file() for p in report["artifacts"]))
        self.assertEqual(len(rows(self.root / "recognition/trace.jsonl")), 6)


if __name__ == "__main__":
    unittest.main()
