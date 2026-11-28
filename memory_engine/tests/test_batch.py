"""Stage A integration tests using only local fixtures and synthetic HTTP responses."""

import io
import json
import sqlite3
import sys
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))
from memory_engine import (
    CharacterCard, MemoryStore, MockLLMClient, OpenAIResponsesClient, StageAConfig,
    build_fast_memory, build_fast_writer_messages, build_slow_cards, load_scenes,
    parse_fast_markdown, render_card_markdown,
)
from memory_engine.batch import RESPONSES, batch_status, collect_batch, prepare_fast, submit_batch
from memory_engine.cli import main
from memory_engine.stage_a import scene_metadata

MARKDOWN = """# guessed
- Present: Incorrect
- Mentioned: None
- Keywords: “just a job, ”, “Ameri-can, ”, ‘trust, again’, "lost, then found";, apology;
- Status: resolved

## What Happened
Ari accepts the offer.

## Emotion & Relation
- Ari feels relieved.
"""


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\r\n").encode()


def responses_body(text):
    return {"model": "model-2026-01-01", "usage": {"input_tokens": 5, "output_tokens": 3,
            "input_tokens_details": {"cached_tokens": 2},
            "output_tokens_details": {"reasoning_tokens": 1}},
            "output": [{"type": "reasoning", "opaque": [1, 2]}, {"type": "message", "content": [
                {"type": "output_text", "text": text}]}], "extra": {"unicode": "情绪"}}


def envelope(custom_id, body, status=200):
    return {"custom_id": custom_id, "response": {"body": body, "status_code": status},
            "error": None, "extra_envelope_field": ["keep this"]}


def jsonl(*objects):
    return b"".join(("  " + json.dumps(o, ensure_ascii=False) + " \r\n").encode() for o in objects)


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=PACKAGE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "fixture.sqlite3"
        self.store = self.root / "store"
        self.batch = self.root / "batch"
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript("""
                CREATE TABLE script_files(id, filename, season, episode);
                CREATE TABLE episode_coverage(file_id, episode);
                CREATE TABLE scenes(id, file_id, scene_id, description);
                CREATE TABLE script_utterances(id, scene_pk, speaker, text);
                INSERT INTO script_files VALUES (7,'first',2,3), (8,'other',2,4);
                INSERT INTO episode_coverage VALUES (7,3), (8,4);
                INSERT INTO scenes VALUES (10,7,1,''),(11,7,2,''),(12,7,3,''),(13,7,4,''),
                    (14,7,5,''),(15,7,6,''),(16,7,7,''),(17,8,1,'');
                INSERT INTO script_utterances VALUES
                    (1,10,'Ari','The offer: I accept.'),(2,10,'Lee','Excellent!'),
                    (3,10,'Ari','Thanks.'),(4,11,'Lee','Ok.'),(5,12,'Ari','Bye.'),
                    (6,13,'Ari','Hi.'),(7,14,'Lee','Hello.'),(8,15,'Lee','Later.'),
                    (9,17,'Ari','Right.');
            """)
        self.cfg = StageAConfig(self.db, self.store, seasons=[2], episodes=[3], max_workers=1)
        self.prepare_args = ["--batch-dir", self.batch, "--db-path", self.db, "--store-dir",
                             self.store, "--model", "requested-alias"]
        self.online_args = ["--batch-dir", self.batch, "--api-key-env", "BATCH_FIXTURE_TOKEN"]
        self.key = "synthetic-test-only-123"
        self.env = patch("os.environ", {"BATCH_FIXTURE_TOKEN": self.key})

    def cli(self, *args, code=0):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main([str(a) for a in args]), code)
        return json.loads(out.getvalue())

    def test_parser_prompt_and_compact_mock(self):
        scene = load_scenes(self.db, [2], [3])[0]
        meta = scene_metadata(scene, 8)
        placeholders = ["None", "None by name", "N/A", "NA", "NOBODY", "No One", "nil", "NULL",
                        "-", "—", "–"]
        for value in placeholders + [", ".join(placeholders)]:
            with self.subTest(value=value):
                record = parse_fast_markdown(MARKDOWN.replace("Mentioned: None", "Mentioned: " + value), meta)
                self.assertEqual(record.mentioned, [])
                self.assertEqual(record.keywords, ["just a job", "Ameri-can", "trust, again",
                                                   "lost, then found", "apology"])
        record = parse_fast_markdown(MARKDOWN.replace("Mentioned: None", "Mentioned: None, Nala, Nobody Jr."), meta)
        self.assertEqual(record.mentioned, ["Nala", "Nobody Jr."])
        sys_msg, user = build_fast_writer_messages(scene)
        self.assertEqual(user.content, "Scene: S02E03_sc01\nPresent: Ari, Lee\n\nDialogue:\n"
                         "Ari: The offer: I accept.\nLee: Excellent!\nAri: Thanks.")
        self.assertNotRegex(sys_msg.content.lower(), r"\b(friends|ross|rachel|monica|chandler|joey|phoebe|"
                                                     r"geller|green|bing|tribbiani|buffay)\b|central perk|on a break")
        for rule in ("3–8", "1–3 words", "no quotation marks", "canonical names", "throwaway gags",
                     "not in present", "none by name", "supplied scene", "external knowledge"):
            self.assertIn(rule, sys_msg.content.lower())
        result = MockLLMClient().complete([sys_msg, user])
        self.assertIn("Ari says The offer: I accept.", result.text)

    def test_realtime_traces_preserve_entire_responses_including_retries(self):
        class Fixture(MockLLMClient):
            def __init__(self):
                super().__init__()
                self.raw = []

            def complete(self, *args, **kwargs):
                reply = super().complete(*args, **kwargs)
                if not self.raw:
                    reply.text = "bad markdown"
                reply.raw.update(text=reply.text, opaque=[{"nested": [1, 2]}], usage={"total_tokens": 12})
                self.raw.append(reply.raw)
                return reply

        for layer, build in (("fast", build_fast_memory), ("slow", build_slow_cards)):
            client = Fixture()
            stats = build(client, replace(self.cfg, characters=["Ari"]))
            self.assertEqual(stats["errors"], 0)
            events = rows(self.store / f"stage_a_{layer}_trace.jsonl")
            self.assertEqual([r["raw"] for r in events], client.raw)
            self.assertTrue(events[0]["error"])
            self.assertIsNone(events[1]["error"])

    def test_realtime_http_retry_and_invalid_provider_body(self):
        failure = HTTPError("https://example.test", 429, "busy", {}, io.BytesIO(b'{"retry":"detail"}'))
        malformed = {"model": "actual", "unexpected": [1, 2]}
        client = OpenAIResponsesClient("requested", allow_empty_api_key=True, api_key_env="UNUSED_FIXTURE")
        with patch("urllib.request.urlopen", side_effect=[failure, io.BytesIO(encoded(malformed))]), \
             patch("time.sleep"):
            result = build_fast_memory(client, replace(self.cfg, episodes=[4]))
        self.assertEqual(result["errors"], 1)
        event, = rows(self.store / "stage_a_fast_trace.jsonl")
        self.assertEqual(event["prior_http_responses"], [{"status_code": 429, "raw": {"retry": "detail"}}])
        self.assertEqual(event["raw"], malformed)

    def test_fast_lifecycle_raw_download_errors_offline_and_retry(self):
        args = [*self.prepare_args, "--seasons", 2, "--episodes", 3, "--temperature", "none",
                "--reasoning-effort", "low", "--max-keywords", 3]
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected HTTP")):
            self.assertEqual(self.cli("batch-prepare-fast", *args)["total_in_batch"], 6)
        requests = rows(self.batch / "batch_requests.jsonl")
        ids = [r["custom_id"] for r in requests]
        manifest = read(self.batch / "batch_manifest.json")
        self.assertEqual(ids, [f"S02E03_sc{i:02d}" for i in range(1, 7)])
        self.assertEqual(manifest["request_model"], "requested-alias")
        self.assertEqual(manifest["items"][ids[0]], dict(record_id=ids[0], season=2, episode=3,
            file_id=7, start_scene_pk=10, end_scene_pk=10, start_scene_id=1, end_scene_id=1,
            start_order=1, end_order=3, present=["Ari", "Lee"], max_keywords=3))
        for scene, row in zip(load_scenes(self.db, [2], [3], True), requests, strict=True):
            sys_msg, user = build_fast_writer_messages(scene, 3)
            self.assertEqual(row, {"custom_id": row["custom_id"], "url": RESPONSES, "method": "POST",
                "body": {"model": "requested-alias", "instructions": sys_msg.content,
                         "input": [{"role": "user", "content": user.content}],
                         "reasoning": {"effort": "low"}, "max_output_tokens": 1536}})
        upload = encoded({"id": "file-in", "untouched": ["metadata"]})
        created = {"id": "batch-one", "status": "validating", "created_at": 10}
        running = created | {"status": "in_progress"}
        final = running | {"status": "completed", "output_file_id": "file-out", "error_file_id": "file-err",
                           "request_counts": {"completed": 3, "failed": 2, "total": 6}}
        output = jsonl(envelope(ids[2], responses_body("broken")), envelope(ids[1], responses_body("SKIP")),
                       envelope(ids[0], responses_body(MARKDOWN)),
                       envelope(ids[3], {"error": {"message": "failure", "details": [1]}}, 400))
        errors = jsonl({"custom_id": ids[4], "response": None, "error": {"code": "batch_expired"}})
        protocol = iter([("POST", "/files", upload), ("POST", "/batches", encoded(created)),
                         ("GET", "/batches/batch-one", encoded(running)),
                         ("GET", "/batches/batch-one", encoded(final)),
                         ("GET", "/batches/batch-one", encoded(final)),
                         ("GET", "/files/file-out/content", output), ("GET", "/files/file-err/content", errors)])

        def http(request, timeout):
            method, route, response = next(protocol)
            self.assertEqual(request.full_url, "https://api.openai.com/v1" + route)
            self.assertEqual(request.get_method(), method)
            self.assertEqual(request.get_header("Authorization"), f"Bearer {self.key}")
            if route == "/files":
                mime = BytesParser(policy=policy.default).parsebytes(
                    f'Content-Type: {request.get_header("Content-type")}\r\n\r\n'.encode() + request.data)
                purpose, file = mime.iter_parts()
                self.assertEqual(purpose.get_param("name", header="content-disposition"), "purpose")
                self.assertEqual(purpose.get_payload(decode=True), b"batch")
                self.assertEqual(file.get_filename(), "batch_requests.jsonl")
                self.assertEqual(file.get_param("name", header="content-disposition"), "file")
                self.assertEqual(file.get_payload(decode=True), (self.batch / "batch_requests.jsonl").read_bytes())
            elif route == "/batches":
                self.assertEqual(json.loads(request.data), {"input_file_id": "file-in",
                                 "endpoint": RESPONSES, "completion_window": "24h"})
            return io.BytesIO(response)

        with self.env, patch("urllib.request.urlopen", side_effect=http), patch("time.sleep") as sleep:
            submitted = self.cli("batch-submit", *self.online_args)
            self.assertEqual((submitted["batch_id"], submitted["input_file_id"]), ("batch-one", "file-in"))
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.cli("batch-submit", *self.online_args)
            self.assertEqual(self.cli("batch-status", *self.online_args, "--wait", "--poll-interval-s", 2),
                {k: final[k] for k in ("status", "request_counts", "output_file_id", "error_file_id")} |
                {"batch_id": "batch-one"})
            sleep.assert_called_once_with(2)
            summary = self.cli("batch-collect-fast", *self.online_args, code=1)
        self.assertIsNone(next(protocol, None))
        for name, expected in (("file_upload_raw.json", upload), ("batch_create_raw.json", encoded(created)),
                               ("batch_status_raw.json", encoded(final)), ("batch_output_raw.jsonl", output),
                               ("batch_error_raw.jsonl", errors)):
            self.assertEqual((self.batch / name).read_bytes(), expected)
        self.assertIn(encoded(running), [p.read_bytes() for p in (self.batch / "history").iterdir()])
        self.assertEqual(summary, {"total_in_batch": 6, "written": 1, "skipped_by_model": 1,
            "api_errors": 2, "parse_errors": 1, "missing": 1, "response_models": ["model-2026-01-01"],
            "usage": {"input_tokens": 15, "output_tokens": 9, "cached_tokens": 6, "reasoning_tokens": 3}})
        self.assertEqual(read(self.batch / "batch_collect_summary.json"), summary)
        trace = rows(self.store / "stage_a_fast_trace.jsonl")
        self.assertEqual([r["raw"] for r in trace], (output + errors).decode().splitlines(keepends=True) + [None])
        self.assertEqual([r["custom_id"] for r in trace], [ids[i] for i in (2, 1, 0, 3, 4, 5)])
        self.assertEqual([r["usage"] for r in trace[:3]], [dict(input_tokens=5, output_tokens=3,
                         cached_tokens=2, reasoning_tokens=1)] * 3)
        self.assertEqual({r["custom_id"]: r["outcome"] for r in rows(self.batch / "batch_collect_errors.jsonl")},
                         dict(zip(ids[2:], ("parse_errors", "api_errors", "api_errors", "missing"), strict=True)))
        records = MemoryStore(self.store).fast_records
        self.assertEqual([(r.record_id, r.skipped) for r in records], [(ids[0], False), (ids[1], True)])
        self.assertEqual(records[0].present, ["Ari", "Lee"])
        self.assertEqual(records[0].keywords, ["just a job", "Ameri-can", "trust, again"])
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn(self.key.encode(), path.read_bytes())
        retry = self.root / "retry"
        self.cli("batch-prepare-fast", *args, "--batch-dir", retry)
        self.assertEqual([r["custom_id"] for r in rows(retry / "batch_requests.jsonl")], ids[2:])
        realtime = build_fast_memory(MockLLMClient(), self.cfg)
        self.assertEqual((realtime["resumed_existing"], realtime["skipped_by_model"]), (2, 4))
        self.assertEqual(self.cli("batch-prepare-fast", *args, "--batch-dir", retry)["total_in_batch"], 0)
        self.assertFalse((retry / "batch_requests.jsonl").exists())
        with self.assertRaisesRegex(ValueError, "no pending"):
            submit_batch(retry)
        self.assertEqual(self.cli("batch-prepare-fast", *args, "--batch-dir", retry, "--overwrite")["total_in_batch"], 6)
        self.db.unlink()
        replay = self.root / "replay"
        with patch("os.environ", {}), patch("urllib.request.urlopen", side_effect=AssertionError("offline")):
            self.assertEqual(self.cli("batch-collect-fast", "--batch-dir", self.batch,
                                      "--from-local", "--store-dir", replay, code=1), summary)
        self.assertEqual(MemoryStore(replay).fast_records, records)
        self.assertEqual(rows(replay / "stage_a_fast_trace.jsonl"), trace)

    def test_slow_whole_season_prior_cards_and_chat_batch(self):
        build_fast_memory(MockLLMClient(), self.cfg)
        args = [*self.prepare_args, "--season", 2, "--characters", "Ari", "Lee", "--overwrite",
                "--endpoint", "/v1/chat/completions", "--reasoning-effort", "medium", "--max-tokens", 974]
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as errors:
            self.cli("batch-prepare-slow", *args)
        self.assertIn("S02E04_sc01", errors.getvalue())
        self.assertFalse((self.batch / "batch_requests.jsonl").exists())
        build_fast_memory(MockLLMClient(), replace(self.cfg, episodes=[4]))
        store = MemoryStore(self.store)
        for season in (1, 2, 3):
            store.save_character_card(CharacterCard(character="Ari", season_end=season, traits_habits=[],
                relationships=[], recent_arcs=[f"season marker {season}"], card_id=f"S{season:02d}_end:Ari"))
        self.assertEqual(self.cli("batch-prepare-slow", *args)["total_in_batch"], 2)
        requests = rows(self.batch / "batch_requests.jsonl")
        self.assertEqual([r["custom_id"] for r in requests], ["S02_end:Ari", "S02_end:Lee"])
        for row in requests:
            self.assertEqual(row["url"], "/v1/chat/completions")
            body = row["body"]
            self.assertEqual((body["reasoning_effort"], body["temperature"], body["max_completion_tokens"]),
                             ("medium", 0, 974))
            data = json.loads(body["messages"][1]["content"])
            if data["character"] == "Ari":
                self.assertIn("season marker 1", data["previous_card"])
                self.assertNotIn("season marker 2", data["previous_card"])
                self.assertNotIn("season marker 3", data["previous_card"])
            else:
                self.assertIsNone(data["previous_card"])
            self.assertEqual(len(data["season_memories"]), 1)
            self.assertIn("# S02E03_sc01", data["season_memories"][0])
        card = CharacterCard(character="Ari", season_end=2, traits_habits=["Thoughtful."], relationships=[],
                             recent_arcs=["Accepted."], card_id="S02_end:Ari")
        chat = {"choices": [{"message": {"content": render_card_markdown(card)}, "finish_reason": "stop"}],
                "model": "chat-date", "usage": {"prompt_tokens_details": {"cached_tokens": 5}}}
        output = jsonl(envelope(requests[1]["custom_id"], chat), envelope(card.card_id, chat))
        replies = [encoded({"id": "f"}), encoded({"id": "b", "status": "validating"}),
                   encoded({"id": "b", "status": "completed", "output_file_id": "out"}), output]
        with self.env, patch("urllib.request.urlopen", side_effect=[io.BytesIO(r) for r in replies]) as http:
            self.cli("batch-submit", *self.online_args)
            self.assertEqual(json.loads(http.call_args.args[0].data)["endpoint"], "/v1/chat/completions")
            result = self.cli("batch-collect-slow", *self.online_args, code=1)
        self.assertEqual(result, {"total_in_batch": 2, "written": 1, "skipped_by_model": 0, "api_errors": 0,
                         "parse_errors": 1, "missing": 0, "response_models": ["chat-date"],
                         "usage": {"cached_tokens": 10}})
        self.assertEqual((self.batch / "batch_output_raw.jsonl").read_bytes(), output)
        self.assertEqual([r["raw"] for r in rows(self.store / "stage_a_slow_trace.jsonl")],
                         output.decode().splitlines(keepends=True))
        cards = MemoryStore(self.store).character_cards
        self.assertEqual([c for c in cards if c.season_end == 2], [card])
        with patch("urllib.request.urlopen", side_effect=AssertionError("offline")):
            self.assertEqual(self.cli("batch-collect-slow", "--batch-dir", self.batch, "--from-local", code=1), result)
            self.cli("batch-prepare-slow", *args[:args.index("--overwrite")], "--batch-dir", self.root / "retry")
        self.assertEqual([r["custom_id"] for r in rows(self.root / "retry/batch_requests.jsonl")], ["S02_end:Lee"])

    def test_interrupted_submit_poll_and_force_preserve_raw(self):
        prepare_fast(self.cfg, self.batch, "alias")
        opts = {"api_key_env": "BATCH_FIXTURE_TOKEN"}
        busy = b' { "error": "busy" }'
        def failure():
            return HTTPError("https://example.test", 503, "Unavailable", {}, io.BytesIO(busy))
        with self.env, patch("urllib.request.urlopen", side_effect=[
            io.BytesIO(b'{"id":"f1"}'), failure(), io.BytesIO(b'{"id":"b1","status":"validating"}'),
            io.BytesIO(b'{"id":"b1","status":"in_progress"}'), io.BytesIO(b'{"id":"f2"}'),
            io.BytesIO(b'{"id":"b2","status":"validating"}'),
            io.BytesIO(b'{"id":"b2","status":"expired"}')]) as http:
            with self.assertRaisesRegex(RuntimeError, "503"):
                submit_batch(self.batch, **opts)
            self.assertEqual((self.batch / "batch_create_raw.json.http_error").read_bytes(), busy)
            self.assertEqual(submit_batch(self.batch, **opts)["input_file_id"], "f1")
            self.assertEqual(http.call_count, 3)
            with self.assertRaisesRegex(ValueError, "terminal"):
                collect_batch(self.batch, "fast", **opts)
            self.assertEqual(submit_batch(self.batch, force=True, **opts)["batch_id"], "b2")
            self.assertEqual(batch_status(self.batch, wait=True, **opts)["status"], "expired")
        self.assertIn(b'{"id":"f1"}', [p.read_bytes() for p in (self.batch / "history").iterdir()])
        self.assertEqual(collect_batch(self.batch, "fast", from_local=True)["missing"], 6)

    def test_tampered_upload_and_missing_key_send_no_http(self):
        prepare_fast(self.cfg, self.batch, "alias")
        path = self.batch / "batch_requests.jsonl"
        with patch("os.environ", {}), patch("urllib.request.urlopen") as http:
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                submit_batch(self.batch)
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "differs"):
                submit_batch(self.batch)
            http.assert_not_called()

    def test_create_receipt_recovers_lost_manifest_update(self):
        prepare_fast(self.cfg, self.batch, "alias")
        ack = {"id": "existing", "input_file_id": "f", "status": "validating"}
        with self.env, patch("urllib.request.urlopen", side_effect=[
            io.BytesIO(b'{"id":"f"}'), io.BytesIO(encoded(ack))]) as http:
            with patch("memory_engine.batch._update_status", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    submit_batch(self.batch, api_key_env="BATCH_FIXTURE_TOKEN")
            self.assertNotIn("batch_id", read(self.batch / "batch_manifest.json"))
            with self.assertRaisesRegex(ValueError, "already submitted"):
                submit_batch(self.batch, api_key_env="BATCH_FIXTURE_TOKEN")
            self.assertEqual(http.call_count, 2)
        self.assertEqual(read(self.batch / "batch_manifest.json")["batch_id"], "existing")
        self.assertEqual((self.batch / "batch_create_raw.json").read_bytes(), encoded(ack))

    def test_short_download_preserves_last_complete_file(self):
        prepare_fast(replace(self.cfg, episodes=[4]), self.batch, "alias")
        raw = jsonl(envelope("S02E04_sc01", responses_body("SKIP")))
        final = encoded({"id": "b", "status": "completed", "output_file_id": "f-out"})
        truncated = io.BytesIO(raw[:-7])
        truncated.headers = {"Content-Length": str(len(raw))}
        replies = [io.BytesIO(b'{"id":"f-in"}'), io.BytesIO(b'{"id":"b","status":"validating"}'),
                   io.BytesIO(final), io.BytesIO(raw), io.BytesIO(final), truncated]
        with self.env, patch("urllib.request.urlopen", side_effect=replies):
            options = {"api_key_env": "BATCH_FIXTURE_TOKEN"}
            submit_batch(self.batch, **options)
            expected = collect_batch(self.batch, "fast", **options)
            with self.assertRaisesRegex(OSError, "incomplete download"):
                collect_batch(self.batch, "fast", **options)
        self.assertEqual((self.batch / "batch_output_raw.jsonl").read_bytes(), raw)
        self.assertEqual(collect_batch(self.batch, "fast", from_local=True), expected)
        self.assertEqual(list(self.batch.glob("tmp*")), [])

    def test_unidentified_malformed_and_duplicate_lines_audited(self):
        prepare_fast(replace(self.cfg, episodes=[4]), self.batch, "alias")
        custom_id = "S02E04_sc01"
        output = (jsonl({"error": "no id"}, envelope("not-requested", responses_body("SKIP"))) +
                  b'not json\n' + jsonl(envelope(custom_id, responses_body("SKIP")),
                                        envelope(custom_id, responses_body(MARKDOWN))) + b'\xff\n')
        (self.batch / "batch_output_raw.jsonl").write_bytes(output)
        summary = collect_batch(self.batch, "fast", from_local=True)
        self.assertEqual((summary["missing"], summary["parse_errors"], summary["skipped_by_model"]), (0, 5, 1))
        self.assertTrue(MemoryStore(self.store).fast_records[0].skipped)
        errors = rows(self.batch / "batch_collect_errors.jsonl")
        self.assertEqual([(e["line_number"], e["custom_id"]) for e in errors],
                         [(1, None), (2, "not-requested"), (3, None), (5, custom_id), (6, None)])
        self.assertEqual(errors[-1]["raw_encoding"], "base64")
        self.assertEqual((self.batch / "batch_output_raw.jsonl").read_bytes(), output)
