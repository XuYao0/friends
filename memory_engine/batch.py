"""Prepare, submit and replay file-backed OpenAI batches for memory writing and recognition."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import math
import os
import shutil
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote

from ._workflow import CallStats, JsonLines
from .db import load_scenes
from .llm import LLMMessage, OpenAIChatClient, OpenAIResponsesClient, ToolCall, _usage
from .prompts import SEARCH_MEMORY_TOOL, build_fast_writer_messages, parse_emotion_prediction, scene_record_id
from .schema import COORDINATES, parse_fast_markdown
from .stage_a import StageAConfig, parse_season_card, scene_metadata, season_card_inputs
from . import stage_b
from .stage_b import StageBConfig
from .store import MemoryStore, _atomic_write, _directory_lock

RESPONSES = "/v1/responses"
ENDPOINTS = {RESPONSES: OpenAIResponsesClient, "/v1/chat/completions": OpenAIChatClient}
TERMINAL = {"completed", "failed", "expired", "cancelled"}
MANIFEST = "batch_manifest.json"
REQUESTS = "batch_requests.jsonl"


@contextmanager
def _batch_lock(root):
    # Independent of MemoryStore's directory lock, even if both use the same directory.
    with (root / ".batch.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _dump(path, value):
    _atomic_write(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def _manifest(root, layer=None):
    manifest = json.loads((root / MANIFEST).read_bytes())
    if layer is not None and layer not in {"fast", "slow", "recognize_r1", "recognize_r2"}:
        raise ValueError(f"unknown batch layer: {layer}")
    if layer and manifest["layer"] != layer:
        raise ValueError(f"expected a {layer} batch, found {manifest['layer']}")
    # The verbatim receipt lands before its manifest update. Recover it after
    # an interruption without repeating the paid create request.
    receipt = root / "batch_create_raw.json"
    if receipt.exists():
        raw = json.loads(receipt.read_bytes())
        if raw["id"] != manifest.get("batch_id"):
            _adopt_creation(root, manifest, raw)
    return manifest


def _prepare(batch_dir, layer, config, model, endpoint, reasoning_effort, items):
    if endpoint not in ENDPOINTS or not model.strip() or config.max_tokens < 1:
        raise ValueError("expected a supported endpoint, model and positive token limit")
    client = ENDPOINTS[endpoint](model, reasoning_effort=reasoning_effort)
    manifest = dict(layer=layer, request_model=model, endpoint=endpoint, status="prepared",
                    config=dict(db_path=str(Path(config.db_path).resolve()),
                                store_dir=str(Path(config.store_dir).resolve()),
                                seasons=config.seasons, episodes=config.episodes,
                                overwrite=config.overwrite, max_keywords=config.max_keywords,
                                reasoning_effort=reasoning_effort, temperature=config.temperature,
                                max_tokens=config.max_tokens), items={})
    if layer == "slow":
        manifest["config"].update(characters=config.characters,
                                  min_extra_character_scenes=config.min_extra_character_scenes)

    def requests():
        for custom_id, meta, messages in items:
            body = client.request_body(messages, temperature=config.temperature, max_tokens=config.max_tokens)
            yield custom_id, meta, body

    return _write_prepared(Path(batch_dir), manifest, requests())


@contextmanager
def _prepare_directory(root):
    root.mkdir(parents=True, exist_ok=True)
    with _batch_lock(root):
        if (any(root.glob("*_raw.json*")) or
                ((root / MANIFEST).exists() and _manifest(root).get("batch_id"))):
            raise ValueError("this directory has batch responses; prepare retries in a new directory")
        yield


def _write_prepared(root, manifest, requests):
    with _prepare_directory(root):
        return _write_requests(root, manifest, requests)


def _write_requests(root, manifest, requests):
    with _temporary_output(root) as stream:
        digest = hashlib.sha256()
        for custom_id, meta, body in requests:
            if custom_id in manifest["items"]:
                raise ValueError(f"duplicate request ID: {custom_id}")
            manifest["items"][custom_id] = meta
            row = dict(custom_id=custom_id, method="POST", url=manifest["endpoint"], body=body)
            line = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
            stream.write(line)
            digest.update(line)
        stream.close()
        if manifest["items"] or manifest["layer"].startswith("recognize_"):
            Path(stream.name).replace(root / REQUESTS)
        else:
            (root / REQUESTS).unlink(missing_ok=True)
        manifest["requests_sha256"] = digest.hexdigest()
        _dump(root / MANIFEST, manifest)
    return {"total_in_batch": len(manifest["items"]), "batch_dir": str(root)}


def prepare_fast(config: StageAConfig, batch_dir: str | Path, model: str, *, endpoint=RESPONSES,
                 reasoning_effort=None) -> dict:
    """Write one request per pending nonempty scene and its authoritative coordinates."""
    scenes = load_scenes(config.db_path, config.seasons, config.episodes, skip_empty=True)
    existing = {r.record_id for r in MemoryStore(config.store_dir).fast_records}
    items = ((scene_record_id(s), scene_metadata(s, config.max_keywords),
              build_fast_writer_messages(s, config.max_keywords)) for s in scenes
             if config.overwrite or scene_record_id(s) not in existing)
    return _prepare(batch_dir, "fast", config, model, endpoint, reasoning_effort, items)


def prepare_slow(config: StageAConfig, batch_dir: str | Path, model: str, *, endpoint=RESPONSES,
                 reasoning_effort=None) -> dict:
    """Prepare character updates after verifying the entire season's fast records."""
    if not config.seasons or len(config.seasons) != 1 or config.episodes is not None:
        raise ValueError("prepare a single complete season without an episode filter")
    season, = config.seasons
    scenes = load_scenes(config.db_path, [season], skip_empty=True)
    if not scenes:
        raise ValueError(f"season {season} has no scenes with dialogue")
    store = MemoryStore(config.store_dir)
    records = {r.record_id: r for r in store.fast_records if r.season == season}
    rows = []
    for scene in scenes:
        record = records.get(scene_record_id(scene))
        coords = scene_metadata(scene, config.max_keywords)
        if record is None or any(getattr(record, k) != coords[k] for k in COORDINATES):
            raise ValueError(f"incomplete season {season}: missing fast scene {coords['record_id']}")
        rows.append(record)
    items = ((meta["card_id"], meta, messages) for meta, messages in
             season_card_inputs(store, rows, season, config) if messages is not None)
    return _prepare(batch_dir, "slow", config, model, endpoint, reasoning_effort, items)


@contextmanager
def _temporary_output(root):
    with NamedTemporaryFile(dir=root, delete=False) as stream:
        try:
            yield stream
        finally:
            Path(stream.name).unlink(missing_ok=True)


def _archive(path):
    """Keep previous raw responses when polling, replaying downloads or resubmitting."""
    if path.exists():
        archive = path.parent / "history"
        archive.mkdir(exist_ok=True)
        os.link(path, archive / f"{time.time_ns()}-{uuid.uuid4().hex}-{path.name}")


def _save_http_body(response, path):
    with _temporary_output(path.parent) as stream:
        shutil.copyfileobj(response, stream)
        length = (getattr(response, "headers", None) or {}).get("Content-Length")
        if length is not None and stream.tell() != int(length):
            raise OSError(f"incomplete download for {path.name}")
        stream.close()
        _archive(path)
        Path(stream.name).replace(path)


def _fetch(path, route, api_key_env, *, data=None, content_type=None):
    try:
        key = os.environ[api_key_env]
    except KeyError:
        raise ValueError(f"missing API key in environment variable {api_key_env}") from None
    if not key:
        raise ValueError(f"empty API key in environment variable {api_key_env}")
    req = urllib.request.Request("https://api.openai.com/v1" + route, data=data)
    req.add_unredirected_header("Authorization", f"Bearer {key}")
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        response = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as exc:
        with exc:
            _save_http_body(exc, path.with_name(path.name + ".http_error"))
        raise RuntimeError(f"{req.get_method()} {route} returned HTTP {exc.code}") from None
    with response:
        _save_http_body(response, path)


def _upload(root, manifest, api_key_env):
    content = (root / REQUESTS).read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["requests_sha256"]:
        raise ValueError("request file differs from the prepared manifest")
    boundary = uuid.uuid4().hex
    prefix = (f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
              f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
              f'filename="{REQUESTS}"\r\nContent-Type: application/jsonl\r\n\r\n').encode()
    path = root / "file_upload_raw.json"
    _fetch(path, "/files", api_key_env, data=prefix + content + f"\r\n--{boundary}--\r\n".encode(),
           content_type=f"multipart/form-data; boundary={boundary}")
    return json.loads(path.read_bytes())["id"]


def _update_status(root, manifest, raw):
    if raw["id"] != manifest["batch_id"]:
        raise ValueError("batch response ID does not match the manifest")
    manifest["status"] = raw["status"]
    for key in ("request_counts", "output_file_id", "error_file_id"):
        manifest[key] = raw.get(key)
    _dump(root / MANIFEST, manifest)
    return {k: manifest[k] for k in ("batch_id", "status", "request_counts",
                                     "output_file_id", "error_file_id")}


def _adopt_creation(root, manifest, raw):
    if manifest.get("batch_id"):
        for name in ("batch_status_raw.json", "batch_output_raw.jsonl", "batch_error_raw.jsonl",
                     "batch_collect_summary.json", "batch_collect_errors.jsonl"):
            path = root / name
            _archive(path)
            path.unlink(missing_ok=True)
    manifest["batch_id"] = raw["id"]
    if "input_file_id" in raw:
        manifest["input_file_id"] = raw["input_file_id"]
    return _update_status(root, manifest, raw)


def submit_batch(batch_dir: str | Path, *, api_key_env="OPENAI_API_KEY", force=False) -> dict:
    """Upload the prepared JSONL and start one 24-hour batch."""
    root = Path(batch_dir)
    with _batch_lock(root):
        manifest = _manifest(root)
        create = root / "batch_create_raw.json"
        if not manifest["items"]:
            raise ValueError("no pending requests to submit")
        if (manifest.get("batch_id") or create.exists()) and not force:
            raise ValueError("batch already submitted; use --force to submit again")
        if force:
            _archive(root / MANIFEST)
        # Reuse a confirmed upload if batch creation failed before it returned an ID.
        if force or not manifest.get("input_file_id"):
            manifest["input_file_id"] = _upload(root, manifest, api_key_env)
            if not manifest.get("batch_id"):
                _dump(root / MANIFEST, manifest)
        payload = {k: manifest[k] for k in ("input_file_id", "endpoint")}
        payload["completion_window"] = "24h"
        _fetch(create, "/batches", api_key_env, data=json.dumps(payload).encode(),
               content_type="application/json")
        raw = json.loads(create.read_bytes())
        return _adopt_creation(root, manifest, raw) | {"input_file_id": manifest["input_file_id"]}


def _refresh(root, manifest, api_key_env):
    if not manifest.get("batch_id"):
        raise ValueError("batch has not been submitted")
    path = root / "batch_status_raw.json"
    _fetch(path, "/batches/" + quote(manifest["batch_id"], safe=""), api_key_env)
    return _update_status(root, manifest, json.loads(path.read_bytes()))


def batch_status(batch_dir: str | Path, *, api_key_env="OPENAI_API_KEY", wait=False,
                 poll_interval_s=30) -> dict:
    """Refresh the manifest once or poll until a terminal state."""
    if not math.isfinite(poll_interval_s) or poll_interval_s < 0:
        raise ValueError("poll interval must be finite and nonnegative")
    root = Path(batch_dir)
    while True:
        with _batch_lock(root):
            status = _refresh(root, _manifest(root), api_key_env)
        if not wait or status["status"] in TERMINAL:
            return status
        time.sleep(poll_interval_s)


class _ItemAPIError(ValueError):
    pass


def _parse_batch_line(line, event, manifest, seen):
    item = json.loads(line)
    custom_id = item.get("custom_id")
    event["custom_id"] = custom_id
    meta = manifest["items"].get(custom_id)
    duplicate = custom_id in seen
    if meta is not None:
        seen.add(custom_id)
        event.update({k: v for k, v in meta.items() if k in {"record_id", "character", "season", "card_id"}})
    response = item.get("response") or {}
    body = response.get("body")
    if isinstance(body, dict):
        event.update(response_model=body.get("model"), usage=_usage(body))
    if meta is None:
        raise ValueError(f"unknown or missing custom_id: {custom_id!r}")
    if duplicate:
        raise ValueError(f"duplicate custom_id: {custom_id}")
    status = response.get("status_code")
    error = item.get("error") or (body.get("error") if isinstance(body, dict) else None)
    if error or not isinstance(status, int) or not 200 <= status < 300:
        raise _ItemAPIError(f"HTTP {status}: {error}")
    if not isinstance(body, dict):
        raise _ItemAPIError("response body missing")
    if body.get("status") in {"failed", "incomplete", "cancelled"}:
        raise _ItemAPIError(f"model response status: {body['status']}")
    result = ENDPOINTS[manifest["endpoint"]].parse_response(body)
    if result.finish_reason in {"length", "content_filter"}:
        raise _ItemAPIError(f"model stopped: {result.finish_reason}")
    return result


def _account_event(stats, event):
    stats.usage.update(event["usage"])
    if isinstance(event["response_model"], str):
        stats.response_models.add(event["response_model"])


def _batch_results(paths, manifest):
    seen = set()
    identity = dict(batch_id=manifest.get("batch_id"), request_model=manifest["request_model"])
    for path in paths:
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                event = dict(identity, source=path.name, line_number=number, custom_id=None,
                             response_model=None, usage={}, skipped=False, error=None)
                result = None
                try:
                    event["raw"] = line.decode("utf-8")
                    result = _parse_batch_line(line, event, manifest, seen)
                except UnicodeDecodeError as exc:
                    event.update(raw=base64.b64encode(line).decode("ascii"), raw_encoding="base64",
                                 error=str(exc))
                    event["outcome"] = "parse_errors"
                except _ItemAPIError as exc:
                    event["outcome"], event["error"] = "api_errors", str(exc)
                except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                    event["outcome"], event["error"] = "parse_errors", f"{type(exc).__name__}: {exc}"
                yield event, result
    for custom_id in sorted(manifest["items"].keys() - seen):
        yield dict(identity, custom_id=custom_id, raw=None, response_model=None, usage={},
                   outcome="missing", error="no output or error line for this custom_id"), None


def _collect(root, manifest, store_dir, paths):
    store = MemoryStore(store_dir)
    trace = JsonLines(Path(store_dir) / f"stage_a_{manifest['layer']}_trace.jsonl")
    errors = JsonLines(root / "batch_collect_errors.jsonl", append=False)
    stats = CallStats()
    counts = dict(total_in_batch=len(manifest["items"]), written=0, skipped_by_model=0,
                  api_errors=0, parse_errors=0, missing=0)
    for event, result in _batch_results(paths, manifest):
        _account_event(stats, event)
        if result is not None:
            meta = manifest["items"][event["custom_id"]]
            try:
                if manifest["layer"] == "fast":
                    record = parse_fast_markdown(result.text, meta)
                    store.save_fast_record(record)
                    event["skipped"] = record.skipped
                else:
                    store.save_character_card(parse_season_card(result.text, **meta))
                event["outcome"] = "skipped_by_model" if event["skipped"] else "written"
            except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                event.update(outcome="parse_errors", error=f"{type(exc).__name__}: {exc}")
        trace.write(event)
        counts[event["outcome"]] += 1
        if event["error"] is not None:
            errors.write(event)
    summary = counts | stats.fields()
    _dump(root / "batch_collect_summary.json", summary)
    return summary


def collect_batch(batch_dir: str | Path, layer: str, *, store_dir=None, api_key_env="OPENAI_API_KEY",
                  from_local=False) -> dict:
    """Apply returned fast records or slow cards using the manifest and raw result files."""
    if layer not in {"fast", "slow"}:
        raise ValueError("expected fast or slow collection")
    root = Path(batch_dir)
    with _batch_lock(root):
        manifest = _manifest(root, layer)
        paths = _result_paths(root, manifest, api_key_env, from_local)
        return _collect(root, manifest, store_dir or manifest["config"]["store_dir"], paths)


def _result_paths(root, manifest, api_key_env, from_local):
    if not from_local:
        _refresh(root, manifest, api_key_env)
        if manifest["status"] not in TERMINAL:
            raise ValueError(f"batch is {manifest['status']}; wait for a terminal status")
    paths = []
    for kind in ("output", "error"):
        path = root / f"batch_{kind}_raw.jsonl"
        file_id = manifest.get(f"{kind}_file_id")
        if file_id and not from_local:
            _fetch(path, f"/files/{quote(file_id, safe='')}/content", api_key_env)
        if file_id or (from_local and path.exists()):
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(path)
    if from_local and not paths and manifest["items"] and manifest["status"] not in TERMINAL:
        raise ValueError("no local raw files available for replay")
    return paths


def _recognition_client(model, endpoint, reasoning_effort):
    if endpoint not in ENDPOINTS or not model.strip():
        raise ValueError("expected a supported endpoint and a model")
    return ENDPOINTS[endpoint](model, reasoning_effort=reasoning_effort)


def _recognition_request(client, config, meta, messages, *, offer_search=False):
    body = client.request_body(messages, tools=[SEARCH_MEMORY_TOOL] if offer_search else None,
                               tool_choice="auto", temperature=config.temperature, max_tokens=config.max_tokens)
    return meta["sample_id"], dict(meta, messages=[asdict(m) for m in messages]), body


def prepare_recognize_r1(config: StageBConfig, batch_dir: str | Path, model: str, *,
                         endpoint=RESPONSES, reasoning_effort=None) -> dict:
    """Freeze the selected cohort and prepare the pending first-turn requests."""
    if config.max_search_rounds not in (0, 1):
        raise ValueError("batch recognition supports at most one search round (max_search_rounds=0 or 1)")
    stage_b.validate_output_dir(config.output_dir, config.store_dir)
    stage_b.validate_output_dir(batch_dir, config.store_dir)
    client = _recognition_client(model, endpoint, reasoning_effort)
    store = MemoryStore(config.store_dir)
    targets, flags, annotations = stage_b.recognition_targets(config)
    selected = [t.sample_id for t in targets]
    resumed = set()
    predictions = Path(config.output_dir) / "predictions.jsonl"
    if config.resume and predictions.exists():
        with _directory_lock(predictions.parent, exclusive=True):
            for row in stage_b.selected_predictions(JsonLines(predictions), set(selected), annotations):
                if row["status"] == "success":
                    resumed.add(row["sample_id"])
    manifest = dict(layer="recognize_r1", status="prepared", config=stage_b.config_dict(config, resolve=True),
                    request_model=model, endpoint=endpoint, reasoning_effort=reasoning_effort,
                    selected_target_ids=selected, has_annotations=annotations is not None,
                    resumed_existing=len(resumed), items={})

    def requests():
        for target in targets:
            if target.sample_id not in resumed:
                meta = stage_b.target_metadata(target, flags.get(target.sample_id), annotations)
                messages = stage_b.initial_messages(config, store, target, meta)
                yield _recognition_request(client, config, meta, messages, offer_search=config.allow_search)

    return _write_prepared(Path(batch_dir), manifest, requests())


def _restore_messages(meta):
    return [LLMMessage(**(message | {"tool_calls": [ToolCall(**c) for c in message["tool_calls"]]}))
            for message in meta["messages"]]


def _merge_predictions(output, staged, selected_ids, reset):
    """Publish one row per selected target in selection order, preferring successful attempts."""
    predictions = JsonLines(output / "predictions.jsonl")
    selected = set(selected_ids)
    # Index file offsets, not the (potentially long) transcripts. Keep unrelated historical rows intact.
    offsets, successes = {}, set()
    with predictions.path.open("rb") as old, staged.path.open("rb") as new, _temporary_output(output) as merged:
        sources = (new,) if reset else (old, new)
        for source in sources:
            offset = 0
            for line in source:
                row = json.loads(line)
                sample = row["sample_id"]
                if sample not in selected:
                    merged.write(line)
                elif row["status"] == "success" or sample not in successes:
                    offsets[sample] = source, offset
                    if row["status"] == "success":
                        successes.add(sample)
                offset += len(line)
        for sample in selected_ids:
            if sample in offsets:
                source, offset = offsets[sample]
                source.seek(offset)
                merged.write(source.readline())
        merged.close()
        Path(merged.name).replace(predictions.path)
    return predictions


def _publish_recognition(config, manifest, rows, traces, *, reset):
    output = Path(config.output_dir)
    trace = JsonLines(output / "trace.jsonl")
    for event in traces.rows():
        trace.write(event)
    selected_ids = manifest["selected_target_ids"]
    predictions = _merge_predictions(output, rows, selected_ids, reset)
    selected = set(selected_ids)
    results = stage_b.RecognitionScores()
    for row in predictions.rows():
        if row["sample_id"] in selected:
            results.account(row)
    stage_b.write_recognition_summary(config, manifest["request_model"], len(selected),
                                      manifest["resumed_existing"], manifest["has_annotations"], results)


def _process_recognition_item(config, store, meta, event, result, *, first_round, retry_parse):
    """Produce either a final prediction row or the state needed for one continuation."""
    messages = _restore_messages(meta)
    searches = list(meta.get("search_calls", []))
    stats = CallStats()
    stats.usage.update(meta.get("usage", {}))
    stats.response_models.update(meta.get("response_models", []))
    _account_event(stats, event)
    prediction = None
    if result is not None:
        try:
            if result.tool_calls:
                stage_b.append_search_results(config, store, meta, messages, searches, result,
                                              allowed=first_round and config.allow_search)
                event["outcome"] = "queued_r2_search"
            else:
                try:
                    prediction = parse_emotion_prediction(result.text)
                except ValueError:
                    if not retry_parse:
                        raise
                    stage_b.append_parse_retry(messages, result)
                    event["outcome"] = "queued_r2_parse_retry"
                else:
                    event["outcome"] = "completed_r1" if first_round else "completed_r2"
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            event.update(outcome="parse_errors", error=f"{type(exc).__name__}: {exc}")
    if event["outcome"].startswith("queued_"):
        return None, (dict(meta, search_calls=searches, **stats.fields()), messages)
    row = stage_b.prediction_row(meta, messages, searches, stats, prediction=prediction, error=event["error"])
    return row, None


def _collect_recognition(root, manifest, paths, config, r2_root):
    first_round = manifest["layer"] == "recognize_r1"
    store = MemoryStore(config.store_dir) if first_round and config.allow_search else None
    client = _recognition_client(manifest["request_model"], manifest["endpoint"], manifest["reasoning_effort"])
    counts = dict(total_in_batch=len(manifest["items"]), api_errors=0, parse_errors=0, missing=0)
    if first_round:
        counts.update(completed_r1=0, queued_r2_search=0, queued_r2_parse_retry=0)
    else:
        counts["completed_r2"] = 0
    stats = CallStats()
    output = Path(config.output_dir)
    # Stage on disk so a missing or non-writable continuation directory cannot publish partial results.
    with TemporaryDirectory(dir=root) as temp:
        staged = Path(temp)
        traces = JsonLines(staged / "trace.jsonl")
        rows = JsonLines(staged / "predictions.jsonl")
        errors = JsonLines(staged / "batch_collect_errors.jsonl")

        def continuations():
            handled = set()
            for event, result in _batch_results(paths, manifest):
                sample = event["custom_id"]
                event.update(sample_id=sample, round=0 if first_round else 1)
                _account_event(stats, event)
                if isinstance(sample, str) and sample in manifest["items"] and sample not in handled:
                    handled.add(sample)
                    row, continuation = _process_recognition_item(
                        config, store, manifest["items"][sample], event, result, first_round=first_round,
                        retry_parse=first_round and config.max_parse_retries >= 1 and r2_root is not None)
                    if continuation:
                        meta, messages = continuation
                        yield _recognition_request(client, config, meta, messages)
                    else:
                        rows.write(row)
                traces.write(event)
                counts[event["outcome"]] += 1
                if event["error"] is not None:
                    errors.write(event)

        if r2_root is not None:
            r2 = {k: manifest[k] for k in ("request_model", "endpoint", "reasoning_effort", "selected_target_ids",
                                           "has_annotations", "resumed_existing")}
            r2.update(layer="recognize_r2", status="prepared", config=stage_b.config_dict(config, resolve=True), items={})
            _write_requests(r2_root, r2, continuations())
        else:
            for _ in continuations():
                raise ValueError("a search requires r2_batch_dir; provide --r2-batch-dir and collect again")

        output.mkdir(parents=True, exist_ok=True)
        with _directory_lock(output, exclusive=True):
            # --no-resume starts a fresh prediction file once, never erasing R2 rows on R1 replay.
            initialized = manifest.get("initialized_outputs", [])
            reset = first_round and not config.resume and str(output.resolve()) not in initialized
            _publish_recognition(config, manifest, rows, traces, reset=reset)
            if reset:
                manifest["initialized_outputs"] = [*initialized, str(output.resolve())]
                _dump(root / MANIFEST, manifest)
        errors.path.replace(root / errors.path.name)

    summary = counts | stats.fields() | {"request_model": manifest["request_model"],
                                        "recognition_summary": str(output / "summary.json")}
    if first_round:
        summary["r2_batch_dir"] = str(r2_root) if r2_root is not None else None
    _dump(root / "batch_collect_summary.json", summary)
    return summary


def collect_recognize_r1(batch_dir: str | Path, *, r2_batch_dir: str | Path | None = None,
                         output_dir: str | Path | None = None, store_dir: str | Path | None = None,
                         api_key_env="OPENAI_API_KEY", from_local=False) -> dict:
    """Collect direct answers, run local searches and prepare the requested continuations."""
    root = Path(batch_dir)
    r2_root = Path(r2_batch_dir) if r2_batch_dir is not None else None
    if r2_root is not None and root.resolve() == r2_root.resolve():
        raise ValueError("round two requires a separate batch directory")
    with _batch_lock(root):
        manifest = _manifest(root, "recognize_r1")
        config = StageBConfig(**manifest["config"])
        config = replace(config, output_dir=output_dir or config.output_dir, store_dir=store_dir or config.store_dir)
        stage_b.validate_output_dir(config.output_dir, config.store_dir)
        if r2_root is not None:
            stage_b.validate_output_dir(r2_root, config.store_dir)
        paths = _result_paths(root, manifest, api_key_env, from_local)
        # Keep R2 submission behind publication of R1 predictions and its summary.
        with _prepare_directory(r2_root) if r2_root is not None else nullcontext():
            return _collect_recognition(root, manifest, paths, config, r2_root)


def collect_recognize_r2(batch_dir: str | Path, *, output_dir: str | Path | None = None,
                         api_key_env="OPENAI_API_KEY", from_local=False) -> dict:
    """Resolve each continuation against its frozen round-one messages, retrieval and usage."""
    root = Path(batch_dir)
    with _batch_lock(root):
        manifest = _manifest(root, "recognize_r2")
        config = StageBConfig(**manifest["config"])
        config = replace(config, output_dir=output_dir or config.output_dir)
        stage_b.validate_output_dir(config.output_dir, config.store_dir)
        paths = _result_paths(root, manifest, api_key_env, from_local)
        return _collect_recognition(root, manifest, paths, config, None)
