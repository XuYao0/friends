"""Inspect every template and run the same SFT optimizer for two smoke updates."""

import argparse
from pathlib import Path

from .common import bind, frozen, load, save, sft_name, signature, tokenizer
from .protocol import FORMATS, decode, prefix, reward, sft_tokens


def audit(tok, rows, mode, context):
    longest = 0
    for row in rows:
        p = prefix(tok, row, mode)
        item = sft_tokens(tok, row, mode)
        ids, labels = item["input_ids"], item["labels"]
        cut = len(p.ids)
        raw = decode(tok, ids[cut:-1])
        wrong = "anger" if row["gold_emotion"] != "anger" else "joy"
        if (
            ids[:cut] != p.ids
            or labels != [-100] * cut + ids[cut:]
            or ids[-1] != tok.eos_token_id
            or len(ids) > context
            or reward(raw, row["gold_emotion"], mode, p.open_think) != 1
            or reward(raw, wrong, mode, p.open_think)
            or reward(raw + " trailing", row["gold_emotion"], mode, p.open_think)
        ):
            raise ValueError(f"Smoke failed: {row['sample_id']}")
        longest = max(longest, len(ids))
    return dict(
        protocol=mode,
        rows=len(rows),
        with_memory=sum(r["has_memory"] for r in rows),
        longest=longest,
        context=context,
        correct_reward=1,
        wrong_reward=0,
        malformed_reward=0,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--protocol", choices=FORMATS, required=True)
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    if a.gpu:
        import torch
        from .sft import train

        if not torch.cuda.is_available():
            p.error("GPU smoke requires CUDA")
        train(a.model, a.data, a.protocol, a.out, smoke=True)
        return
    path = a.data / sft_name(a.protocol)
    bind(a.out, signature(a.model, a.protocol, path))
    rows = frozen(path)
    marker = a.out / "template_smoke.json"
    if marker.exists() and load(marker)["rows"] == len(rows):
        return
    report = audit(
        tokenizer(a.model), rows, a.protocol, load(a.model / "config.json")["max_position_embeddings"]
    )
    save(marker, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
