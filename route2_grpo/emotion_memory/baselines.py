"""Optional, inference-only controls. No benchmark changes the training graph."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from math import log1p
import os
from pathlib import Path
import re

from ..history28.preflight import load
from .evaluation import main_conditions, select


def terms(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def query(row):
    return "\n".join([*row["context"], row["target"]])


def bm25(scenes, texts, questions):
    # Update document frequencies only when the next scene has become visible.
    source = iter(s for s in scenes if s["id"] in texts and texts[s["id"]] != "SKIP")
    pending = next(source, None)
    records, freqs, total = [], Counter(), 0
    hits = {}
    for q in sorted(questions, key=lambda r: r["order"]):
        while pending is not None and pending["order"] < q["order"]:
            tf = Counter(terms(texts[pending["id"]]))
            freq = sum(tf.values())
            freqs.update(tf.keys())
            total += freq
            records.append((pending, tf, freq))
            pending = next(source, None)
        n = len(records)
        weights = {w: log1p((n-freqs[w]+.5)/(freqs[w]+.5)) for w in set(terms(query(q))) if freqs[w]}
        mean_len = total / max(1, n) or 1.
        ranked = []
        for s, tf, length in records:
            norm = 1.2 * (.25 + .75 * length / mean_len)
            score = sum(weights[w] * tf[w] * 2.2 / (tf[w]+norm) for w in sorted(tf.keys() & weights.keys()))
            if score > 0:
                ranked.append((score, s["order"], s["id"]))
        hits[q["id"]] = [uid for _,_,uid in sorted(ranked, reverse=True)[:3]]
    return hits


def dense(scenes, texts, test, model_dir):
    """Local bge-base-en-v1.5, CLS pooling. No automatic weight download."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to("cuda:0").eval()

    @torch.inference_mode()
    def encode(strings):
        parts = []
        for offset in range(0, len(strings), 32):
            batch = tok(strings[offset:offset+32], padding=True, truncation=True, max_length=512,
                        return_tensors="pt").to("cuda:0")
            parts.append(torch.nn.functional.normalize(model(**batch).last_hidden_state[:,0], dim=-1))
        return torch.cat(parts)

    written = [s for s in scenes if texts[s["id"]] != "SKIP"]
    positions = [s["order"] for s in written]
    docs = encode([texts[s["id"]] for s in written])
    queries = encode(["Represent this sentence for searching relevant passages: " +
                      "\n".join([r["target"], *reversed(r["context"])]) for r in test])
    result = {}
    for row, vec in zip(test, queries, strict=True):
        count = bisect_left(positions, row["order"])
        ids = (docs[:count] @ vec).topk(min(count, 3)).indices.tolist()
        result[row["id"]] = [written[i]["id"] for i in ids]
    return result


def baseline_conditions(pipe, test, out):
    scenes = pipe.scenes
    scene_by_id = {s["id"]: s for s in scenes}
    raw = {s["id"]: "\n".join(s["lines"]) for s in scenes}
    sft, rl = ({uid:r["summary"] for uid,r in load(pipe.folder(stage)/"memories.json").items()}
               for stage in ("background", "bank"))
    fixed = bm25(scenes, raw, test)
    chosen = {sid for matches in fixed.values() for sid in matches}
    source = [s for s in scenes if s["id"] in chosen]
    conditions = main_conditions(pipe, test, False)

    def render(q, ids, data):
        hits = []
        for sid in ids:
            if data[sid] == "SKIP":
                continue
            tokens = pipe.tok.encode(data[sid], add_special_tokens=False)
            text = data[sid] if len(tokens) <= 512 else pipe.tok.decode(tokens[:256]+tokens[-256:])
            hits.append(dict(id=sid, order=scene_by_id[sid]["order"], text=text))
        return select(q, None, fixed=hits)

    for name, data in (("Raw", raw), ("General", None), ("EmotionPrompt", None),
                       ("WriterSFT", sft), ("WriterGRPO", rl)):
        if data is None:
            actions = pipe.generate("writer", source, None, out/"cache"/name, general=name=="General")
            data = {uid:r["summary"] for uid,r in actions.items()}
        conditions[name] = [render(q, fixed[q["id"]], data) for q in test]
    matches = bm25(scenes, rl, test)
    conditions["BM25"] = [render(q, matches[q["id"]], rl) for q in test]
    directory = os.getenv("DENSE_MODEL")
    if directory:
        matches = dense(scenes, rl, test, Path(directory))
        conditions["Dense"] = [render(q, matches[q["id"]], rl) for q in test]
    else:
        print("Dense omitted: set DENSE_MODEL to a local bge-base-en-v1.5 directory")
    queries = pipe.generate("retriever", test, None, out/"cache/prompt-query")
    index = pipe.index("bank")
    conditions["QueryPrompt"] = [select(q, index, queries[q["id"]]) for q in test]
    return conditions
