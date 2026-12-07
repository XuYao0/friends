"""Pass@8 on frozen GRPO prompts, using batched HF or a local vLLM LoRA endpoint."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import torch
from transformers import set_seed

from route2_grpo.qwen3.data import fingerprint
from .common import bind, frozen, load, save, save_rows, signature, token_limit, tokenizer, valid_files
from .eval_greedy import Decoder
from .protocol import EMOTIONS, FORMATS, parse, prefix


def stats(groups):
    n = len(groups)
    attempts = [a for r in groups for a in r["attempts"]]
    if not n or any(len(r["attempts"]) != 8 for r in groups):
        raise ValueError("Expected eight completions per prompt")
    wins = Counter(sum(a["prediction"] == r["gold_emotion"] for a in r["attempts"]) for r in groups)
    lengths = [a["generated_tokens"] for a in attempts]
    return dict(
        n=n,
        pass_at_8=1 - wins[0] / n,
        all_wrong=wins[0] / n,
        mixed=1 - (wins[0] + wins[8]) / n,
        all_right=wins[8] / n,
        format_valid_rate=sum(a["prediction"] is not None for a in attempts) / len(attempts),
        length=dict(
            p50=float(np.percentile(lengths, 50)), p95=float(np.percentile(lengths, 95)), max=max(lengths)
        ),
    )


class LocalServer:
    """The OpenAI-compatible server must advertise the selected LoRA path under its model ID."""

    def __init__(self, url, adapter):
        if urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Use a local vLLM endpoint")
        self.url = url.rstrip("/")
        self.opener = build_opener(ProxyHandler({}))
        models = self.request("/models")["data"]
        (self.model,) = [
            m["id"] for m in models if m.get("root") and Path(m["root"]).resolve() == adapter.resolve()
        ]

    def request(self, path, body=None):
        request = Request(
            self.url + path,
            data=json.dumps(body).encode() if body else None,
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=900) as response:
            return json.load(response)

    def generate(self, p, mode, limit, seed):
        response = self.request(
            "/completions",
            dict(
                model=self.model,
                prompt=p.ids,
                n=8,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                max_tokens=limit,
                seed=seed,
                skip_special_tokens=False,
                logprobs=0,
            ),
        )
        return [
            dict(
                raw=c["text"],
                prediction=parse(c["text"], mode, p.open_think),
                generated_tokens=len(c["logprobs"]["tokens"]),
                finish_reason=c["finish_reason"],
            )
            for c in response["choices"]
        ]


def probe(model, adapter, data, out, mode, limit=None, batch_size=None, url=None, cpu=False):
    if (batch_size is not None and batch_size < 1) or (limit is not None and limit < 1):
        raise ValueError("Batch size and generation limit must be positive")
    limit = limit or token_limit(mode)
    rows = frozen(data)
    bind(
        out,
        signature(
            model, mode, data, adapter, limit=limit, n=8, temperature=1.0, server=url, batch=batch_size
        ),
    )
    marker = out / "probe_summary.json"
    if marker.exists() and valid_files(out, load(marker)["artifacts"]):
        print(f"Verified probe: {out}", flush=True)
        return
    device = torch.device("cpu" if cpu else "cuda")
    decoder = None if url else Decoder(model, adapter, device)
    server = LocalServer(url, adapter) if url else None
    tok = decoder.tok if decoder else tokenizer(model)
    ordered = sorted([(r, prefix(tok, r, mode)) for r in rows], key=lambda pair: len(pair[1].ids))
    if decoder and batch_size is None:
        batch_size, timings = decoder.benchmark(ordered, mode, limit)
        save(out / "batch_benchmark.json", dict(batch=batch_size, timings=timings))
    set_seed(42)
    results = {
        row["sample_id"]: dict(sample_id=row["sample_id"], gold_emotion=row["gold_emotion"], attempts=[])
        for row, _ in ordered
    }
    start = perf_counter()
    if server:
        for i, (row, p) in enumerate(ordered):
            results[row["sample_id"]]["attempts"] = server.generate(p, mode, limit, 42 + i)
            print(f"probe {i + 1}/{len(ordered)} prompts", flush=True)
    else:
        work = [item for item in ordered for _ in range(8)]
        offset, tokens = 0, 0
        while offset < len(work):
            chunk = work[offset : offset + batch_size]
            try:
                replies = decoder.generate(chunk, mode, limit, sample=True)
            except torch.cuda.OutOfMemoryError:
                if batch_size <= 1:
                    raise
                batch_size //= 2
                continue
            for a in replies:
                results[a["sample_id"]]["attempts"].append(
                    {k: a[k] for k in ("raw", "prediction", "generated_tokens", "finish_reason")}
                )
                tokens += a["generated_tokens"]
            offset += len(chunk)
            print(
                f"probe {offset}/{len(work)} replies {tokens / (perf_counter() - start):.1f} tokens/s",
                flush=True,
            )
    results = list(results.values())
    save_rows(out / "probe_rollouts.jsonl", results)
    save(
        marker,
        dict(
            overall=stats(results),
            by_class={
                e: stats(group) for e in EMOTIONS if (group := [r for r in results if r["gold_emotion"] == e])
            },
            artifacts={"probe_rollouts.jsonl": fingerprint(out / "probe_rollouts.jsonl")},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "adapter", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--protocol", choices=FORMATS, required=True)
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--vllm-url", help="Local OpenAI-compatible /v1 serving the selected adapter")
    a = p.parse_args()
    probe(a.model, a.adapter, a.data, a.out, a.protocol, a.max_new_tokens, a.batch_size, a.vllm_url)
