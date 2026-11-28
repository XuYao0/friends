"""Stage B: online recognition using an immutable snapshot of Stage A memory."""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from typing import Any, Literal

from ._workflow import CallStats, JsonLines
from .db import ContextMode, get_local_context, load_exp014_flags, load_meld_targets
from .llm import LLMClient, LLMMessage, _usage, capture_http_responses
from .prompts import (EMOTIONS, SEARCH_MEMORY_TOOL, build_recognizer_messages,
                      format_retrieval_tool_output, parse_emotion_prediction)
from .retriever import retrieve
from .splits import get_subset_sample_ids, load_recognition_split
from .store import MemoryStore, _atomic_write, _directory_lock


@dataclass
class StageBConfig:
    db_path: str | Path
    store_dir: str | Path
    output_dir: str | Path
    splits: list[str] | None = None
    seasons: list[int] | None = None
    episodes: list[int] | None = None
    exp014_dir: str | Path | None = None
    subset: Literal["all", "014_positive", "balanced_1to1"] = "all"
    seed: int = 42
    limit: int | None = None
    context_mode: ContextMode = "meld_dialog"
    local_window: int | None = None
    bm25_slots: int = 5
    recency_slots: int = 2
    enable_recency_slot: bool = True
    require_keyword_hit_for_update: bool = False
    recency_weight: float = 0.6
    inject_present_cards: bool = False
    disable_search: bool = False
    max_search_rounds: int = 1
    max_workers: int = 4
    max_parse_retries: int = 1
    resume: bool = True
    temperature: float | None = 0.0
    max_tokens: int = 512
    split_manifest: str | Path | None = None
    split_subset: str | None = None

    people_weight: float = 2.5
    prefer_people_match: bool = True
    people_coverage_weight: float = 0.75

    @property
    def allow_search(self) -> bool:
        return not self.disable_search and self.max_search_rounds > 0

    def __post_init__(self):
        if self.split_subset is not None and self.split_manifest is None:
            raise ValueError("split_subset requires split_manifest")
        if self.split_manifest is not None and self.splits is not None:
            raise ValueError("split_manifest cannot be combined with original MELD splits")
        if self.split_subset is not None and self.subset != "all":
            raise ValueError("split_subset requires subset='all'")
        if self.context_mode not in ("meld_dialog", "same_scene", "script_window"):
            raise ValueError("unknown context mode")
        if self.context_mode == "script_window" and self.local_window is None:
            raise ValueError("script_window requires an explicit local_window")
        if self.subset not in ("all", "014_positive", "balanced_1to1"):
            raise ValueError("unknown subset")
        if self.subset != "all" and self.exp014_dir is None:
            raise ValueError("an 014 subset requires exp014_dir")
        counts = (self.max_search_rounds, self.max_parse_retries, self.bm25_slots,
                  self.recency_slots, self.local_window or 0, self.limit or 0)
        for weight in (self.recency_weight, self.people_weight, self.people_coverage_weight):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("retrieval weights must be finite and nonnegative")
        if self.max_workers < 1 or self.max_tokens < 1 or min(counts) < 0:
            raise ValueError("invalid recognition count or window")


def _select_targets(config, flags, subset_ids=None):
    targets = load_meld_targets(config.db_path, splits=config.splits, seasons=config.seasons)
    if subset_ids is not None:
        targets = [t for t in targets if t.sample_id in subset_ids]
    if config.episodes is not None:
        targets = [t for t in targets if t.episode in config.episodes]
    if config.subset == "all":
        return targets[:config.limit]
    positive = [t for t in targets if flags.get(t.sample_id, {}).get("needs_long_history") is True]
    if config.subset == "014_positive":
        return positive[:config.limit]
    negative = [t for t in targets if flags.get(t.sample_id, {}).get("needs_long_history") is False]
    count = min(len(positive), len(negative))
    if config.limit is not None:
        count = min(count, config.limit // 2)
    rng = random.Random(config.seed)
    selected = {t.sample_id for group in (positive, negative) for t in rng.sample(group, count)}
    return [t for t in targets if t.sample_id in selected]


def classification_metrics(pairs) -> dict[str, Any]:
    """Compute metrics on (gold, predicted) pairs. All seven classes participate in macro F1."""
    counts = Counter(pairs)
    support = Counter()
    predicted = Counter()
    for (gold, guess), n in counts.items():
        support[gold] += n
        predicted[guess] += n
    total = support.total()
    f1 = {}
    for c in EMOTIONS:
        denominator = support[c] + predicted[c]
        f1[c] = 2 * counts[c, c] / denominator if denominator else 0.0
    return {"completed": total, "accuracy": sum(counts[c, c] for c in EMOTIONS) / total if total else 0.,
            "macro_f1": sum(f1.values()) / len(EMOTIONS),
            "weighted_f1": sum(f1[c] * support[c] for c in EMOTIONS) / total if total else 0.,
            "per_class_f1": f1}


def target_metadata(target, flag, annotations):
    meta = dict(sample_id=target.sample_id, split=target.split, season=target.season,
                episode=target.episode, scene_pk=target.scene_pk, target_order=target.target_order,
                gold_emotion=target.evaluation_only["gold_emotion"], exp014=flag, injected_card_ids=[])
    meta["history_tier"] = annotations[target.sample_id][0] if annotations is not None else None
    return meta


def initial_messages(config, store, target, meta):
    context = get_local_context(config.db_path, target, config.context_mode, config.local_window)
    injected = []
    if config.inject_present_cards and not config.disable_search:
        people = [target.actor_input()["speaker"], *(u.speaker for u in context)]
        injected = retrieve(store, {"people": people}, target_order=target.target_order,
                            target_season=target.season, current_scene_pk=target.scene_pk).character_cards
    meta["injected_card_ids"] = [c.card_id for c in injected]
    return build_recognizer_messages(target, context, injected_cards=injected, allow_search=config.allow_search)


def append_parse_retry(messages, response):
    messages.extend([LLMMessage("assistant", response.text),
                     LLMMessage("user", "Return the required emotion and reason as valid JSON.")])


def append_search_results(config, store, meta, messages, searches, response, *, allowed):
    if not allowed:
        raise ValueError("model issued a tool call when no tools were available")
    for call in response.tool_calls:
        if call.name != "search_memory":
            raise ValueError(f"unknown tool {call.name!r}")
    messages.append(LLMMessage("assistant", response.text, response.tool_calls,
                               provider_data=response.provider_data))
    for call in response.tool_calls:
        result = retrieve(
            store, call.arguments, target_order=meta["target_order"], current_scene_pk=meta["scene_pk"],
            target_season=meta["season"], top_k=config.bm25_slots + config.recency_slots,
            recency_slots=config.recency_slots, enable_recency_slot=config.enable_recency_slot,
            recency_weight=config.recency_weight, people_weight=config.people_weight,
            people_coverage_weight=config.people_coverage_weight, prefer_people_match=config.prefer_people_match,
            require_keyword_hit_for_update=config.require_keyword_hit_for_update)
        hits = [{"record_id": h.record.record_id, "slot_source": h.slot_source, "score": h.score,
                 "matched_keywords": h.matched_keywords, "matched_people": h.matched_people}
                for h in result.fast_records]
        searches.append({**asdict(call), "recalled_card_ids": [c.card_id for c in result.character_cards],
                         "recalled_fast_records": hits})
        output = format_retrieval_tool_output(result, current_season=meta["season"], current_episode=meta["episode"])
        messages.append(LLMMessage("tool", output, tool_call_id=call.id))


def prediction_row(meta, messages, searches, stats, *, prediction=None, error=None):
    row = {k: meta[k] for k in ("sample_id", "split", "season", "episode", "gold_emotion",
                                 "exp014", "injected_card_ids")}
    if meta.get("history_tier") is not None:
        row["history_tier"] = meta["history_tier"]
    return {**row, "status": "error" if error else "success", "error": error,
            "search_calls": searches, "searched": bool(searches),
            "recalled_card_ids": [c for s in searches for c in s["recalled_card_ids"]],
            "recalled_fast_records": [h for s in searches for h in s["recalled_fast_records"]],
            "final_messages": [asdict(m) for m in messages], "prediction": prediction,
            "correct": prediction["emotion"] == meta["gold_emotion"] if prediction else None,
            **stats.fields()}


def _recognize(client, config, store, target, meta, trace):
    sample = target.sample_id
    stats = CallStats()
    searches, messages = [], []
    prediction = error = None
    round_no = attempt = 0
    history = []
    try:
        messages = initial_messages(config, store, target, meta)
        allow = config.allow_search
        while True:
            offered = [SEARCH_MEMORY_TOOL] if allow and round_no < config.max_search_rounds else []
            started = time.monotonic()
            with capture_http_responses() as history:
                response = client.complete(messages, tools=offered, tool_choice="auto",
                                           temperature=config.temperature, max_tokens=config.max_tokens)
            stats.add(response)
            event = {"sample_id": sample, "round": round_no, "parse_attempt": attempt + 1,
                     "request_model": getattr(client, "model", None), "response_model": response.model,
                     "usage": response.usage, "latency_s": time.monotonic() - started, "raw": response.raw}
            if len(history) > 1:
                event["prior_http_responses"] = history[:-1]
            trace.write(event)
            history = []  # The full transport history for this call is now on disk.
            if not response.tool_calls:
                try:
                    prediction = parse_emotion_prediction(response.text)
                    break
                except ValueError:
                    if attempt >= config.max_parse_retries:
                        raise
                    attempt += 1
                    allow = False
                    append_parse_retry(messages, response)
                    continue
            append_search_results(config, store, meta, messages, searches, response, allowed=bool(offered))
            round_no += 1
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        event = {"sample_id": sample, "round": round_no, "parse_attempt": attempt + 1, "error": error}
        if history:
            raw = history[-1]["raw"]
            event.update(request_model=getattr(client, "model", None), raw=raw,
                         response_model=raw.get("model") if isinstance(raw, dict) else None,
                         usage=_usage(raw) if isinstance(raw, dict) and isinstance(raw.get("usage"), dict) else {})
            if len(history) > 1:
                event["prior_http_responses"] = history[:-1]
            stats.usage.update(event["usage"])
            if isinstance(event["response_model"], str):
                stats.response_models.add(event["response_model"])
        trace.write(event)

    return prediction_row(meta, messages, searches, stats, prediction=prediction, error=error)


def _score_row(row):
    flag = row["exp014"]
    return {"pair": (row["gold_emotion"], row["prediction"]["emotion"]),
            "both": row.get("history_tier") == "both",
            "searched": row["searched"], "flag": flag["needs_long_history"] if flag else None,
            "fast": len(row["recalled_fast_records"]), "cards": len(row["recalled_card_ids"])}


class RecognitionScores:
    def __init__(self):
        self.scores = {}
        self.totals = CallStats()

    def account(self, row):
        self.totals.usage.update(row["usage"])
        self.totals.response_models.update(row["response_models"])
        if row["status"] == "success":
            self.scores[row["sample_id"]] = _score_row(row)


def validate_output_dir(output_dir, store_dir):
    if Path(output_dir).resolve().is_relative_to(Path(store_dir).resolve()):
        raise ValueError("recognition output_dir must be outside the read-only store_dir")


def recognition_targets(config):
    flags = load_exp014_flags(config.exp014_dir) if config.exp014_dir is not None else {}
    annotations = subset_ids = None
    if config.split_manifest is not None:
        manifest, annotations = load_recognition_split(config.split_manifest, config.db_path)
        if config.split_subset is not None:
            subset_ids = get_subset_sample_ids(manifest, config.split_subset)
        if annotations is not None:
            for sample, (tier, exp_type) in annotations.items():
                positive = tier in ("both", "exp014_only")
                flag = flags.setdefault(sample, {"needs_long_history": positive, "type": exp_type})
                if (flag["needs_long_history"], flag["type"]) != (positive, exp_type):
                    raise ValueError(f"014 annotation differs from the frozen split for {sample}")
    return _select_targets(config, flags, subset_ids), flags, annotations


def selected_predictions(predictions, selected, annotations):
    for row in predictions.rows():
        sample = row["sample_id"]
        if sample in selected:
            if (annotations is not None and row["status"] == "success"
                    and row.get("history_tier") != annotations[sample][0]):
                raise ValueError("existing predictions have different tiers; use a new output_dir or --no-resume")
            yield row


def run_stage_b(client: LLMClient, config: StageBConfig) -> dict[str, Any]:
    root = Path(config.output_dir)
    validate_output_dir(root, config.store_dir)
    root.mkdir(parents=True, exist_ok=True)
    targets, flags, annotations = recognition_targets(config)
    store = MemoryStore(config.store_dir)
    with _directory_lock(root, exclusive=True):
        return _run_live(client, config, store, targets, flags, annotations)


def _run_live(client, config, store, targets, flags, annotations):
    root = Path(config.output_dir)
    selected = {t.sample_id for t in targets}
    predictions = JsonLines(root / "predictions.jsonl", append=config.resume)
    trace = JsonLines(root / "trace.jsonl")
    results = RecognitionScores()
    if config.resume:
        for row in selected_predictions(predictions, selected, annotations):
            results.account(row)
    resumed = len(results.scores)
    pending = [t for t in targets if t.sample_id not in results.scores]

    def run(target):
        meta = target_metadata(target, flags.get(target.sample_id), annotations)
        return _recognize(client, config, store, target, meta, trace)

    def run_and_save(target):
        row = run(target)
        predictions.write(row)
        return {k: v for k, v in row.items() if k not in ("final_messages", "search_calls")}

    with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
        if config.split_subset is None:
            # Preserve immediate per-worker checkpointing for ordinary recognition.
            for row in pool.map(run_and_save, pending):
                results.account(row)
        else:
            # Publish the manifest order, bounding responses buffered behind a slower target.
            for group in batched(pending, 4 * config.max_workers):
                for row in pool.map(run, group):
                    predictions.write(row)
                    results.account(row)
    return write_recognition_summary(config, getattr(client, "model", None), len(targets),
                                     resumed, annotations is not None, results)


def write_recognition_summary(config, model, total_targets, resumed, has_annotations, results):
    rows = list(results.scores.values())
    breakdown = {}
    groups = {"searched": ("searched", True), "not_searched": ("searched", False)}
    if has_annotations:
        groups["both_positive"] = ("both", True)
    if config.exp014_dir is not None or has_annotations:
        groups.update(exp014_positive=("flag", True), exp014_negative=("flag", False))
    for name, (field, value) in groups.items():
        breakdown[name] = classification_metrics(r["pair"] for r in rows if r[field] is value)
    n = len(rows)
    summary = {**classification_metrics(r["pair"] for r in rows), "total_targets": total_targets,
               "errors": total_targets - n, "resumed_existing": resumed,
               "search_trigger_rate": sum(r["searched"] for r in rows) / n if n else 0.,
               "avg_recalled_fast": sum(r["fast"] for r in rows) / n if n else 0.,
               "avg_recalled_cards": sum(r["cards"] for r in rows) / n if n else 0.,
               "breakdown": breakdown, "config": config_dict(config),
               "request_model": model, **results.totals.fields()}
    _atomic_write(Path(config.output_dir) / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def config_dict(config, *, resolve=False):
    values = asdict(config)
    for key in ("db_path", "store_dir", "output_dir", "exp014_dir", "split_manifest"):
        if values[key] is not None:
            values[key] = str(Path(values[key]).resolve() if resolve else values[key])
    return values
