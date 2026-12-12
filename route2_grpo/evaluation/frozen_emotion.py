"""Zero-shot 28-choice scoring with a local Qwen4 llama-server."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import string
from statistics import median
from time import monotonic, time_ns
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

from .frozen_emotion_data import CONDITIONS, load_items, summarize


CODES = string.ascii_uppercase + "12"
PROMPT = (
    "Identify the primary emotion felt by the speaker of the target utterance "
    "at that moment. Use the supplied information. Select exactly one of the "
    "following 28 emotions. Answer with its code only.\n\n"
)
OFF = {"reasoning_effort": "off", "enable_thinking": False}
ON = {"reasoning_effort": "high", "enable_thinking": True}
THINK_LIMIT = 2048  # Longest input is 1888 tokens, 4096 available per slot.


def ordered_labels(uid, labels):
    # All three readings of a line get exactly the same codebook.
    shuffled = labels.copy()
    random.Random(f"060/42/{uid}").shuffle(shuffled)
    return shuffled


def messages(codebook, text):
    options = "\n".join(f"{code} = {label}" for code, label in zip(CODES, codebook))
    return [{"role": "user", "content": f"{PROMPT}{options}\n\n{text}"}]


def call(url, path, payload=None, timeout=240):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    request = Request(url + path, data=body, headers={"Content-Type": "application/json"})
    # Local anonymous research inputs go exclusively to the loopback server.
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{path}: HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc


def render(url, chat, thinking=False):
    settings = ON if thinking else OFF
    result = call(url, "/apply-template", {"messages": chat, "chat_template_kwargs": settings})
    prompt = result["prompt"]
    expected = "<think>" if thinking else "<think></think>"
    if not prompt.rstrip().endswith(expected):
        raise ValueError(f"Expected Qwen4 prefix ending in {expected}, got {prompt[-80:]!r}")
    return prompt


def answer_tokens(url, labels):
    def encode(text):
        return call(url, "/tokenize", {"content": text, "add_special": False,
                                       "parse_special": True})["tokens"]

    prefix = render(url, messages(labels, "Target utterance:\nAlex: Hello."))
    # Verify token boundaries at the actual answer position, including any whitespace.
    ids = encode(prefix)
    codes = []
    for code in CODES:
        with_answer = encode(prefix + code)
        if with_answer[:-1] != ids:
            raise ValueError(f"Option {code} is not one token at the answer position")
        codes.append(with_answer[-1])
    if len(set(codes)) != len(CODES):
        raise ValueError("Option codes must have distinct token IDs")
    return codes


def think(url, prompt, end_token):
    # No option bias during reasoning. b13132 includes the stop token in tokens
    # even though the stop string is removed from content.
    request = {"prompt": prompt, "n_predict": THINK_LIMIT, "stop": ["</think>"],
               "temperature": 0.0, "seed": 42, "stream": False,
               "return_tokens": True, "cache_prompt": True}
    raw = call(url, "/completion", request, timeout=900)
    tokens = raw["tokens"]
    capped = raw["stop_type"] == "limit" and len(tokens) == THINK_LIMIT
    closed = raw.get("stopping_word") == "</think>" and bool(tokens) and tokens[-1] == end_token
    if raw.get("truncated") or not (closed or capped):
        raise ValueError(f"Invalid thinking completion: stop={raw['stop_type']}, tokens={len(tokens)}")
    # A mixed string/token prompt preserves the sampled sequence, including </think>.
    suffix = tokens if closed else [*tokens, end_token]
    return [prompt, *suffix], {"request": request, "response": raw, "forced_close": not closed,
                               "direct": closed and not raw["content"].strip()}


def score_item(item, labels, token_ids, url, end_token=None):
    uid = item["id"]
    codebook = ordered_labels(uid, labels)
    reading = {}
    for condition in CONDITIONS:
        chat = messages(codebook, item["texts"][condition])
        prompt = render(url, chat, thinking=end_token is not None)
        if end_token is not None:
            prompt, reasoning = think(url, prompt, end_token)
        # A common offset preserves all odds between our 28 codes, while ensuring
        # llama-server returns even low-ranked codes. Disable all truncation samplers.
        request = {"prompt": prompt, "n_predict": 1, "temperature": 1.0,
                   "samplers": ["temperature"], "post_sampling_probs": True,
                   "logit_bias": [[token, 80.0] for token in token_ids],
                   "n_probs": len(CODES), "stream": False, "seed": 42, "cache_prompt": True}
        raw = call(url, "/completion", request)
        if raw.get("truncated") or len(raw["completion_probabilities"]) != 1:
            raise ValueError(f"{uid}/{condition}: truncated prompt or missing answer distribution")
        candidates = raw["completion_probabilities"][0]["top_probs"]
        probs = {row["id"]: row["prob"] for row in candidates}
        if set(probs) != set(token_ids) or not all(math.isfinite(p) and p > 0 for p in probs.values()):
            raise ValueError(f"{uid}/{condition}: missing option or invalid probability")
        total = math.fsum(probs.values())
        by_label = {label: math.log(probs[t] / total) for label, t in zip(codebook, token_ids)}
        reading[condition] = {"messages": chat, "request": request, "response": raw,
                              "pred": max(by_label, key=by_label.get),
                              "logp": [by_label[label] for label in labels]}
        if end_token is not None:
            reading[condition]["thinking"] = reasoning
            timing = reasoning["response"]["timings"]
            print(f"{uid}/{condition}: thinking={len(reasoning['response']['tokens'])} "
                  f"direct={reasoning['direct']} forced_close={reasoning['forced_close']} "
                  f"prefill={timing['prompt_ms']/1000:.2f}s "
                  f"decode={timing['predicted_per_second']:.1f} tok/s", flush=True)
    return {"id": uid, "codebook": codebook, "conditions": reading}


def store(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def replay_slow_requests(url, baseline, out, items):
    """Same four slow items, four workers and three original requests per item."""
    cases = [json.loads((baseline / "items" / f"{item['id']}.json").read_text())
             for item in items[272:276]]

    def replay(case):
        pairs = {}
        for arm in CONDITIONS:
            saved = case["conditions"][arm]
            request = saved["request"]
            raw = call(url, "/completion", request)
            if raw.get("truncated") or raw["tokens_evaluated"] != saved["response"]["tokens_evaluated"]:
                raise ValueError(f"Replay input mismatch for {case['id']}/{arm}")
            pairs[arm] = {"request": request, "response": raw,
                          "old_prompt_ms": saved["response"]["timings"]["prompt_ms"]}
        return {"id": case["id"], "conditions": pairs}

    print("Replaying 12 original non-thinking requests, items 273-276...", flush=True)
    start = monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(replay, cases))
    elapsed = monotonic() - start
    pairs = [pair for row in records for pair in row["conditions"].values()]
    old = median(pair["old_prompt_ms"] for pair in pairs)
    new = median(pair["response"]["timings"]["prompt_ms"] for pair in pairs)
    store(out / f"replay-{time_ns()}.json",
          {"old_median_ms": old, "new_median_ms": new, "elapsed_s": elapsed, "items": records})
    print(f"Replay prefill median: {old/1000:.2f}s -> {new/1000:.2f}s, "
          f"12 requests wall time: {elapsed:.2f}s", flush=True)
    if new >= old:
        raise RuntimeError("No prefill improvement on slow requests. Check server log before Thinking.")


def read_saved(receipts, items):
    predictions = {}
    remaining = []
    for item in items:
        uid = item["id"]
        path = receipts / f"{uid}.json"
        if not path.is_file():
            remaining.append(item)
            continue
        saved = json.loads(path.read_text())
        if saved["id"] != uid:
            raise ValueError(f"Wrong ID in {path}")
        predictions[uid] = {arm: saved["conditions"][arm]["logp"] for arm in CONDITIONS}
    return predictions, remaining


def write_report(out, items, predictions, labels, thinking=False):
    report = summarize(items, predictions, labels)
    if thinking:
        stats = []
        for item in items:
            row = json.loads((out / "items" / f"{item['id']}.json").read_text())
            for arm in CONDITIONS:
                trace = row["conditions"][arm]["thinking"]
                stats.append((len(trace["response"]["tokens"]), trace["forced_close"], trace["direct"]))
        report["thinking"] = {
            "requests": len(stats), "median_generated_tokens": median(x[0] for x in stats),
            "reasoned": sum(not capped and not direct for _, capped, direct in stats),
            "forced_close": sum(x[1] for x in stats), "direct": sum(x[2] for x in stats),
        }
    store(out / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8060")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--replay-from", type=Path, help="Prior non-thinking run for timed replay")
    parser.add_argument("--score-only", action="store_true",
                        help="Recompute metrics from a completed run without starting a model")
    args = parser.parse_args()
    from urllib.parse import urlsplit
    if urlsplit(args.url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("--url must point to the local inference server")
    labels_file = args.data.parent / "summary.json"
    labels = json.loads(labels_file.read_text())["labels"]
    items = load_items(args.data)
    if len(labels) != len(CODES) or len(set(labels)) != len(CODES) or len(items) != 339:
        raise ValueError("Expected the frozen 339-utterance, 28-emotion dataset")
    out = args.out
    receipts = out / "items"
    manifest_path = out / "source.json"
    data_hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (
        args.data / "inputs.jsonl", args.data / "votes.jsonl", labels_file)}
    if args.score_only:
        # Saved scores can predate this scoring code. Preserve their original provenance.
        source = json.loads(manifest_path.read_text())
        if source["thinking"] != (ON if args.thinking else OFF):
            parser.error("The selected Thinking mode does not match the saved run")
        if source["labels"] != labels or source["conditions"] != list(CONDITIONS):
            parser.error("Saved label order or input conditions differ from the current evaluation")
        if any(source["sha256"].get(name) != digest for name, digest in data_hashes.items()):
            parser.error("Saved predictions use different inputs, votes or label metadata")
        predictions, remaining = read_saved(receipts, items)
        if remaining:
            parser.error(f"Missing {len(remaining)} of {len(items)} predictions in {receipts}")
        write_report(out, items, predictions, labels, args.thinking)
        return

    receipts.mkdir(parents=True, exist_ok=True)
    props = call(args.url, "/props")
    token_ids = answer_tokens(args.url, labels)
    manifest = {"model": "Qwen4-35B-A3B", "quantization": "Q8_0",
                "model_file": Path(props["model_path"]).name, "build": props.get("build_info"),
                "gguf_revision": "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11",
                "labels": labels, "code_tokens": dict(zip(CODES, token_ids)), "thinking": ON if args.thinking else OFF,
                "seed": 42, "conditions": list(CONDITIONS),
                "sha256": data_hashes | {p.name: sha256(p.read_bytes()).hexdigest() for p in (
                    Path(__file__), Path(__file__).with_name("frozen_emotion_data.py"))}}
    if manifest["model_file"] != "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf":
        raise ValueError(f"Unexpected loaded model: {manifest['model_file']}")
    end_token = None
    if args.thinking:
        end_token, = call(args.url, "/tokenize", {"content": "</think>", "add_special": False,
                                                 "parse_special": True})["tokens"]
        manifest["thinking_limit"] = THINK_LIMIT
        manifest["thinking_end_token"] = end_token
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Existing results have different model, code, or data. Choose a new output directory.")
    store(manifest_path, manifest)
    predictions, remaining = read_saved(receipts, items)
    print(f"Qwen4 Q8_0: {len(predictions)}/339 completed; {len(remaining)} remaining", flush=True)
    if args.thinking and remaining and args.replay_from:
        replay_slow_requests(args.url, args.replay_from, out, items)
    start = monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(score_item, item, labels, token_ids, args.url, end_token) for item in remaining]
        try:
            for i, future in enumerate(as_completed(tasks), 1):
                record = future.result()
                uid = record["id"]
                store(receipts / f"{uid}.json", record)
                predictions[uid] = {arm: record["conditions"][arm]["logp"] for arm in CONDITIONS}
                if i == 1 or i % 10 == 0 or i == len(tasks):
                    print(f"{len(predictions)}/339; {3*i/(monotonic()-start):.2f} inputs/s", flush=True)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    write_report(out, items, predictions, labels, args.thinking)


if __name__ == "__main__":
    main()
