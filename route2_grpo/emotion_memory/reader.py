"""Frozen local A3B, using the same codes, template and thinking budget as 060."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
from time import monotonic, time_ns
from urllib.parse import urlsplit
import gzip
import json

from ..evaluation.frozen_emotion import (CODES, ON, THINK_LIMIT, answer_tokens, call,
                                         messages, ordered_labels, render)
from ..history28.preflight import save


def archive(path, trace):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=2) as stream:
        json.dump(trace, stream, ensure_ascii=False, allow_nan=False)
    tmp.replace(path)


class FrozenReader:
    def __init__(self, url, labels, root, workers):
        if urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Only a local llama-server is supported")
        self.url, self.labels, self.root, self.workers = url, labels, root, workers
        props = call(url, "/props")
        name = Path(props["model_path"]).name
        if name != "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf":
            raise ValueError(f"Unexpected Reader {name}")
        self.codes = answer_tokens(url, labels)
        self.end, = call(url, "/tokenize", {"content": "</think>", "add_special": False,
                                            "parse_special": True})["tokens"]
        meta = dict(model=name, build=props.get("build_info"), labels=labels, codes=self.codes,
                    thinking=ON, end=self.end, limit=THINK_LIMIT, seed=42)
        self.identity = sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
        save(root / "reader.json", meta)
        self.n = self.hits = 0
        print("A3B ready", name, meta["build"], "workers", workers, flush=True)

    def batch(self, inputs):
        """Accept (question id, visible text) pairs. Score identical prompts just once."""
        start = monotonic()
        unique = list(dict.fromkeys(inputs))
        with ThreadPoolExecutor(self.workers) as pool:
            results = dict(zip(unique, pool.map(self._one, unique), strict=True))
        fresh = sum(not x[1] for x in results.values())
        self.n += fresh
        self.hits += len(inputs) - fresh
        print(f"A3B {fresh} new, {len(inputs)-fresh} reused, "
              f"{fresh/max(1e-6, monotonic()-start):.3f} inputs/s", flush=True)
        return [results[key][0] for key in inputs]

    def _one(self, key):
        uid, text = key
        digest = sha256(json.dumps([self.identity, uid, text]).encode()).hexdigest()
        dest = self.root / "raw" / digest[:2] / (digest + ".json.gz")
        if dest.exists():
            with gzip.open(dest, "rt", encoding="utf-8") as stream:
                result = json.load(stream)["score"]
            if result["receipt"] != digest or result["id"] != uid:
                raise ValueError(f"Corrupt receipt {dest}")
            return result, True

        book = ordered_labels(uid, self.labels)
        chat = messages(book, text)
        trace = dict(id=uid, codebook=book, messages=chat)
        try:
            prompt = render(self.url, chat, thinking=True)
            request = dict(prompt=prompt, n_predict=THINK_LIMIT, stop=["</think>"], temperature=0.,
                           seed=42, stream=False, return_tokens=True, cache_prompt=True)
            trace["thinking"] = {"request": request}
            raw = call(self.url, "/completion", request, timeout=900)
            trace["thinking"]["response"] = raw
            tokens = raw["tokens"]
            capped = raw["stop_type"] == "limit" and len(tokens) == THINK_LIMIT
            closed = raw.get("stopping_word") == "</think>" and tokens and tokens[-1] == self.end
            if raw.get("truncated") or not (closed or capped):
                raise ValueError(f"{uid} incomplete thinking, stop={raw['stop_type']}, n={len(tokens)}")
            suffix = tokens if closed else [*tokens, self.end]
            # Bias every option equally, preserving the relative odds of all 28 classes.
            request = dict(prompt=[prompt, *suffix], n_predict=1, temperature=1.,
                           samplers=["temperature"], post_sampling_probs=True,
                           logit_bias=[[t, 80.] for t in self.codes], n_probs=len(CODES),
                           stream=False, seed=42, cache_prompt=True)
            trace["request"] = request
            answer = call(self.url, "/completion", request, timeout=900)
            trace["response"] = answer
            if answer.get("truncated") or len(answer["completion_probabilities"]) != 1:
                raise ValueError(f"{uid} truncated or missing answer")
            probs = {p["id"]: p["prob"] for p in answer["completion_probabilities"][0]["top_probs"]}
            total = fsum(probs.values())
            if (probs.keys() != set(self.codes) or total <= 0 or
                    any(not isfinite(v) or v < 0 for v in probs.values())):
                raise ValueError(f"{uid} invalid option distribution")
            by_label = {label: probs[t] / total for label, t in zip(book, self.codes, strict=True)}
            result = dict(id=uid, pred=max(by_label, key=by_label.get),
                          probs=[by_label[y] for y in self.labels], receipt=digest,
                          input_tokens=raw["tokens_evaluated"], thinking_tokens=len(tokens),
                          forced_close=not closed)
            trace["score"] = result
            archive(dest, trace)
            return result, False
        except Exception as error:
            trace["error"] = repr(error)
            archive(self.root / "errors" / f"{digest}-{time_ns()}.json.gz", trace)
            raise
