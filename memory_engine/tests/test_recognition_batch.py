"""Stage B batch protocol, raw archives and parity with the live recognition workflow."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))
from memory_engine import (MemoryStore, StageBConfig, batch_status, collect_recognize_r1,
                           collect_recognize_r2, prepare_recognize_r1, run_stage_b, submit_batch)
from memory_engine.batch import ENDPOINTS, MANIFEST, REQUESTS, RESPONSES
from memory_engine.cli import main
from test_batch import encoded, envelope, jsonl, read, rows
from test_memory_engine import DB, card, scene

CHAT = "/v1/chat/completions"
LABEL = '{"emotion":"joy","reason":"She is delighted."}'


def reply(endpoint, *, text=LABEL, search=None, model="first"):
    common = {"model": model, "usage": {"total_tokens": 7, "output_tokens_details": {"reasoning_tokens": 2}},
              "extra": {"unrecognized": "保留"}}
    args = '{"people":["Ross","Jill"],"keywords":["fight"]}'
    if endpoint == CHAT:
        msg = {"content": text}
        if search:
            msg.update(content=None, reasoning_content="native reasoning",
                       tool_calls=[{"type": "function", "id": "call", "function": {"name": search, "arguments": args}}])
        return common | {"choices": [{"finish_reason": "tool_calls" if search else "stop", "message": msg}]}
    items = [{"id": "rs", "type": "reasoning", "summary": [], "encrypted_content": "opaque"}]
    if search:
        items.append({"type": "function_call", "id": "fc", "call_id": "call", "name": search, "arguments": args})
    else:
        items.append({"type": "message", "content": [{"type": "output_text", "text": text}]})
    return common | {"status": "completed", "output": items}


class RecognitionBatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=PACKAGE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store, self.output = self.root / "store", self.root / "out"
        self.r1, self.r2 = self.root / "one", self.root / "two"
        self.config = StageBConfig(DB, self.store, self.output, seasons=[2], episodes=[1],
                                   limit=3, max_workers=1, temperature=None, people_coverage_weight=0.4,
                                   inject_present_cards=True)
        store = MemoryStore(self.store)
        store.save_fast_record(scene(present=["Ross"], mentioned=["Jill"]))
        store.save_character_card(card())

    def prepare(self, endpoint=RESPONSES, **changes):
        prepare_recognize_r1(replace(self.config, **changes), self.r1, "alias", endpoint=endpoint,
                             reasoning_effort="low")
        return read(self.r1 / MANIFEST)["selected_target_ids"]

    def downloaded(self, root, output, errors):
        # Exercise upload, creation, polling and both raw downloads using synthetic HTTP bodies.
        create = encoded({"id": root.name, "status": "validating", "extra": [1]})
        status = encoded({"id": root.name, "status": "completed", "output_file_id": "out", "error_file_id": "err"})
        upload = encoded({"id": "input", "extra": True})
        artifacts = dict(file_upload_raw=upload, batch_create_raw=create, batch_status_raw=status,
                         batch_output_raw=output, batch_error_raw=errors)
        replies = [upload, create, status, status, output, errors]
        with patch("memory_engine.batch.os.environ", {"FIXTURE": "local-token"}), \
             patch("urllib.request.urlopen", side_effect=[io.BytesIO(b) for b in replies]) as http:
            submit_batch(root, api_key_env="FIXTURE")
            self.assertEqual(batch_status(root, api_key_env="FIXTURE")["status"], "completed")
            if root == self.r1:
                result = collect_recognize_r1(root, r2_batch_dir=self.r2, api_key_env="FIXTURE")
            else:
                result = collect_recognize_r2(root, api_key_env="FIXTURE")
            self.assertEqual(http.call_count, len(replies))
        for name, expected in artifacts.items():
            suffix = ".jsonl" if name in ("batch_output_raw", "batch_error_raw") else ".json"
            self.assertEqual((root / (name + suffix)).read_bytes(), expected)
        self.assertEqual(next((root / "history").glob("*batch_status_raw.json")).read_bytes(), status)
        return result

    def round_trip(self, endpoint):
        direct, search, retry = self.prepare(endpoint)
        requests = rows(self.r1 / REQUESTS)
        manifest = read(self.r1 / MANIFEST)
        self.assertEqual([r["custom_id"] for r in requests], [direct, search, retry])
        self.assertEqual(manifest["items"][direct]["injected_card_ids"], ["S01_end:Ross"])
        self.assertEqual(manifest["config"]["people_coverage_weight"], 0.4)
        self.assertEqual(manifest["config"]["db_path"], str(DB.resolve()))
        for request in requests:
            body = request["body"]
            self.assertTrue(body["tools"])
            self.assertNotIn("temperature", body)
            for private in ("Current position:", "gold_emotion", "history_tier", "target_order", "scene_pk"):
                self.assertNotIn(private, json.dumps(body))
        answers = {direct: reply(endpoint), search: reply(endpoint, search="search_memory"),
                   retry: reply(endpoint, text="broken json")}
        output = jsonl(*(envelope(k, answers[k]) for k in reversed(answers)))
        # Preflight must leave even the direct prediction unpublished when search needs R2.
        (self.r1 / "batch_output_raw.jsonl").write_bytes(output)
        with self.assertRaisesRegex(ValueError, "r2_batch_dir"):
            collect_recognize_r1(self.r1, from_local=True)
        self.assertFalse(self.output.exists())
        first = self.downloaded(self.r1, output, b"")
        self.assertEqual([first[k] for k in ("completed_r1", "queued_r2_search", "queued_r2_parse_retry",
                                             "api_errors", "parse_errors", "missing")], [1, 1, 1, 0, 0, 0])
        self.assertEqual(rows(self.output / "predictions.jsonl")[0]["sample_id"], direct)
        self.assertEqual(read(self.output / "summary.json")["total_targets"], 3)
        next_requests = {r["custom_id"]: r["body"] for r in rows(self.r2 / REQUESTS)}
        self.assertEqual(set(next_requests), {search, retry})
        key = "input" if endpoint == RESPONSES else "messages"
        for body in next_requests.values():
            self.assertNotIn("tools", body)
            self.assertNotIn("temperature", body)
        self.assertEqual(next_requests[retry][key][-2:], [
            {"role": "assistant", "content": "broken json"},
            {"role": "user", "content": "Return the required emotion and reason as valid JSON."}])
        continuation = next_requests[search][key]
        if endpoint == RESPONSES:
            self.assertEqual(continuation[-3:-1], answers[search]["output"])
            self.assertEqual(continuation[-1]["call_id"], "call")
            tool = continuation[-1]["output"]
        else:
            self.assertEqual(continuation[-2]["reasoning_content"], "native reasoning")
            self.assertEqual(continuation[-1]["tool_call_id"], "call")
            tool = continuation[-1]["content"]
        self.assertTrue(tool.startswith("Current position: S02E01\n\n"))
        self.assertIn("[BM25 #1 | 1 season earlier]\n# S01E01_sc01", tool)
        self.assertIn("[Character Card | end of S01, previous season]", tool)

        final = reply(endpoint, model="second")
        second = self.downloaded(self.r2, jsonl(*(envelope(k, final) for k in (search, retry))), b"")
        self.assertEqual(second["completed_r2"], 2)
        predicted = {r["sample_id"]: r for r in rows(self.output / "predictions.jsonl")}
        summary = read(self.output / "summary.json")
        self.assertEqual(summary["usage"], {"total_tokens": 35, "reasoning_tokens": 10})
        self.assertEqual(summary["response_models"], ["first", "second"])
        self.assertEqual(summary["search_trigger_rate"], 1/3)
        self.assertEqual(summary["avg_recalled_cards"], 1/3)
        self.assertEqual(summary["avg_recalled_fast"], 1/3)
        self.assertEqual(predicted[search]["usage"]["total_tokens"], 14)
        self.assertFalse(predicted[retry]["searched"])
        trace = rows(self.output / "trace.jsonl")
        self.assertEqual([(e["sample_id"], e["round"], e["batch_id"]) for e in trace],
                         [(retry, 0, "one"), (search, 0, "one"), (direct, 0, "one"),
                          (search, 1, "two"), (retry, 1, "two")])
        self.assertEqual("".join(e["raw"] for e in trace[:3]).encode(), output)

        # The live client must send identical request bodies and emit identical full prediction rows.
        def signature(body):
            return json.dumps(body, sort_keys=True)
        replies = {signature(r["body"]): answers[r["custom_id"]] for r in requests}
        replies.update({signature(body): final for body in next_requests.values()})
        client = ENDPOINTS[endpoint]("alias", reasoning_effort="low")
        with patch.object(client, "_post", side_effect=lambda path, payload: replies[signature(payload)]):
            live = run_stage_b(client, replace(self.config, output_dir=self.root / "live"))
        self.assertEqual({r["sample_id"]: r for r in rows(self.root / "live/predictions.jsonl")}, predicted)
        self.assertEqual(live.pop("config") | {"output_dir": str(self.output)}, summary["config"])
        self.assertEqual(live, {k: v for k, v in summary.items() if k != "config"})

        with patch("urllib.request.urlopen", side_effect=AssertionError("network in replay")):
            with self.assertRaisesRegex(ValueError, "batch responses"):
                collect_recognize_r1(self.r1, from_local=True, r2_batch_dir=self.r2)
            collect_recognize_r1(self.r1, from_local=True, r2_batch_dir=self.root / "replay")
            self.assertEqual(collect_recognize_r2(self.r2, from_local=True), second)
            self.assertEqual(read(self.output / "summary.json"), summary)
            self.assertEqual(rows(self.output / "predictions.jsonl"), [predicted[k] for k in (direct, search, retry)])
            fresh = self.root / "resume"
            self.assertEqual(prepare_recognize_r1(self.config, fresh, "alias")["total_in_batch"], 0)
            self.assertEqual(read(fresh / MANIFEST)["selected_target_ids"], [direct, search, retry])

    def test_responses_round_trip(self):
        self.round_trip(RESPONSES)

    def test_chat_round_trip(self):
        self.round_trip(CHAT)

    def test_errors_and_resume(self):
        ids = self.prepare(limit=7)
        (self.r1 / "batch_output_raw.jsonl").write_bytes(jsonl(
            envelope(ids[0], reply(RESPONSES)),
            envelope(ids[1], reply(RESPONSES) | {"status": "incomplete"}),
            envelope(ids[2], reply(RESPONSES, search="unknown")),
            envelope(ids[3], reply(RESPONSES, search="search_memory")),
            envelope(ids[4], reply(RESPONSES, text="junk"))))
        (self.r1 / "batch_error_raw.jsonl").write_bytes(jsonl(envelope(ids[5], {"error": {"message": "quota"}}, 429)))
        result = collect_recognize_r1(self.r1, r2_batch_dir=self.r2, from_local=True)
        self.assertEqual((result["api_errors"], result["missing"], result["parse_errors"]), (2, 1, 1))
        errors = rows(self.r1 / "batch_collect_errors.jsonl")
        self.assertEqual({e["sample_id"] for e in errors}, {ids[i] for i in (1, 2, 5, 6)})
        self.assertTrue(all(e["error"] for e in errors))
        self.assertIsNone(errors[-1]["raw"])
        (self.r2 / "batch_output_raw.jsonl").write_bytes(jsonl(envelope(ids[3], reply(RESPONSES, search="search_memory"))))
        result = collect_recognize_r2(self.r2, from_local=True)
        self.assertEqual((result["parse_errors"], result["missing"]), (1, 1))
        predictions = {r["sample_id"]: r for r in rows(self.output / "predictions.jsonl")}
        self.assertTrue(all(predictions[s]["status"] == "error" for s in ids[1:]))
        self.assertEqual(predictions[ids[3]]["usage"]["total_tokens"], 14)
        self.assertTrue(predictions[ids[3]]["searched"])
        self.assertEqual(predictions[ids[4]]["response_models"], ["first"])
        retry = self.root / "retry"
        prepare_recognize_r1(replace(self.config, limit=7), retry, "alias")
        self.assertEqual(list(read(retry / MANIFEST)["items"]), ids[1:])
        (retry / "batch_output_raw.jsonl").write_bytes(jsonl(*(envelope(s, reply(RESPONSES)) for s in ids[1:])))
        collect_recognize_r1(retry, from_local=True)
        summary = read(self.output / "summary.json")
        self.assertEqual((summary["completed"], summary["errors"], summary["resumed_existing"]), (7, 0, 1))
        self.assertEqual(summary["usage"]["total_tokens"], 49)

    def test_cli_disabled_search_and_terminal_errors(self):
        args = ["--db-path", str(DB), "--seasons", "2", "--limit", "4", "--store-dir", str(self.store),
                "--output-dir", str(self.output), "--batch-dir", str(self.r1), "--model", "alias",
                "--endpoint", CHAT, "--disable-search", "--people-coverage-weight", "0", "--max-parse-retries", "0"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["batch-prepare-recognize-r1", *args]), 0)
        ids = read(self.r1 / MANIFEST)["selected_target_ids"]
        self.assertTrue(all("tools" not in r["body"] for r in rows(self.r1 / REQUESTS)))
        bodies = [reply(CHAT, search="search_memory"), reply(CHAT, text="bad"), reply(CHAT), reply(CHAT)]
        bodies[2]["choices"][0]["finish_reason"] = "length"
        bodies[3]["choices"][0]["finish_reason"] = "content_filter"
        (self.r1 / "batch_output_raw.jsonl").write_bytes(jsonl(*(envelope(s, b) for s,b in zip(ids, bodies))))
        new = self.root / "override"
        with redirect_stdout(io.StringIO()):
            code = main(["batch-collect-recognize-r1", "--batch-dir", str(self.r1), "--output-dir", str(new),
                         "--r2-batch-dir", str(self.r2), "--from-local"])
        self.assertEqual(code, 1)
        summary = read(self.r1 / "batch_collect_summary.json")
        self.assertEqual((summary["parse_errors"], summary["api_errors"], summary["queued_r2_search"]), (2, 2, 0))
        self.assertEqual((self.r2 / REQUESTS).read_bytes(), b"")
        self.assertEqual(read(new / "summary.json")["errors"], 4)
        self.assertFalse(self.output.exists())

    def test_round_limit_store_isolation_and_tier_mismatch(self):
        with self.assertRaisesRegex(ValueError, "at most one"):
            self.prepare(max_search_rounds=2)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.prepare(output_dir=self.store / "out")
        ids = self.prepare(limit=1)
        self.output.mkdir()
        (self.output / "predictions.jsonl").write_bytes(jsonl(dict(sample_id=ids[0], status="success", history_tier="neither")))
        with patch("memory_engine.stage_b.load_recognition_split", return_value=({}, {ids[0]: ("both", "event")})):
            with self.assertRaisesRegex(ValueError, "different tiers"):
                self.prepare(limit=1, split_manifest="frozen")

    def test_no_resume_reset_once_and_cli_r2_replay(self):
        ids = self.prepare(resume=False, limit=2)
        self.output.mkdir()
        old = dict(sample_id="previous-experiment", status="success")
        (self.output / "predictions.jsonl").write_bytes(jsonl(old))
        (self.r1 / "batch_output_raw.jsonl").write_bytes(jsonl(envelope(ids[1], reply(RESPONSES, text="bad")),
                                                               envelope(ids[0], reply(RESPONSES))))
        collect_recognize_r1(self.r1, from_local=True, r2_batch_dir=self.r2)
        (self.r2 / "batch_output_raw.jsonl").write_bytes(jsonl(envelope(ids[1], reply(RESPONSES))))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["batch-collect-recognize-r2", "--from-local", "--batch-dir", str(self.r2)]), 0)
        collect_recognize_r1(self.r1, from_local=True, r2_batch_dir=self.root / "replay")
        self.assertEqual([r["sample_id"] for r in rows(self.output / "predictions.jsonl")], ids)
        self.assertEqual(read(self.output / "summary.json")["usage"]["total_tokens"], 21)
        self.assertEqual(len(rows(self.output / "trace.jsonl")), 5)

    def test_frozen_tiers_and_two_search_calls(self):
        ids = self.prepare()
        selected = ids[1:]
        fake_manifest = {"subsets": {"dev_all": selected}}
        annotations = {ids[1]: ("both", "event"), ids[2]: ("neither", None)}
        with patch("memory_engine.stage_b.load_recognition_split", return_value=(fake_manifest, annotations)):
            self.assertEqual(self.prepare(split_manifest="frozen", split_subset="dev_all"), selected)
        first = reply(RESPONSES, search="search_memory")
        first["output"].append(first["output"][-1] | {"id": "fc-2", "call_id": "call-2"})
        (self.r1 / "batch_output_raw.jsonl").write_bytes(jsonl(envelope(ids[1], first),
                                                               envelope(ids[2], reply(RESPONSES))))
        collect_recognize_r1(self.r1, from_local=True, r2_batch_dir=self.r2)
        request, = rows(self.r2 / REQUESTS)
        self.assertEqual([item["call_id"] for item in request["body"]["input"][-2:]], ["call", "call-2"])
        (self.r2 / "batch_output_raw.jsonl").write_bytes(jsonl(envelope(ids[1], reply(RESPONSES, model="second"))))
        collect_recognize_r2(self.r2, from_local=True)
        searched, direct = rows(self.output / "predictions.jsonl")
        self.assertEqual([searched["history_tier"], direct["history_tier"]], ["both", "neither"])
        self.assertEqual(searched["exp014"], {"needs_long_history": True, "type": "event"})
        self.assertEqual(len(searched["search_calls"]), 2)
        summary = read(self.output / "summary.json")
        for name in ("both_positive", "exp014_positive", "exp014_negative"):
            self.assertEqual(summary["breakdown"][name]["completed"], 1)
