"""Local artifact I/O and stage fingerprints."""

import json
import os
from pathlib import Path

from route2_grpo.qwen3.data import fingerprint, read_rows, write_rows
from .protocol import DIRECT, THINK


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    write_rows(tmp, rows)
    tmp.replace(path)


def frozen(path):
    if fingerprint(path) != load(path.parent / "manifest.json")["sha256"][path.name]:
        raise ValueError(f"Changed frozen data: {path}")
    return read_rows(path)


def sft_name(mode):
    return "sft_direct.jsonl" if mode == DIRECT else "sft_reasoning.jsonl"


def token_limit(mode):
    return 1024 if mode == THINK else 256


def tokenizer(model):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def adapter_signature(path):
    return {n: fingerprint(path / n) for n in ("adapter_model.safetensors", "adapter_config.json")}


def signature(model, mode, data, adapter=None, **settings):
    # ModelScope/HF snapshots can be several GB. Include shard identity and size/mtime
    # plus content hashes of configuration, training code, tokenizer and adapter.
    weights = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(model.glob("*.safetensors"))}
    configs = {p.name: fingerprint(p) for p in sorted(model.glob("*.json"))}
    return dict(
        model=str(model.resolve()),
        model_files=weights,
        configs=configs,
        mode=mode,
        seed=42,
        code={p.name: fingerprint(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        data_sha256=fingerprint(data),
        adapter=adapter_signature(adapter) if adapter else None,
        **settings,
    )


def bind(out, settings):
    path = out / "settings.json"
    if path.exists() and load(path) != settings:
        raise ValueError(f"Stage settings changed. Choose a new output directory: {out}")
    save(path, settings)


def valid_files(root, digests):
    return bool(digests) and all(
        (root / n).is_file() and fingerprint(root / n) == h for n, h in digests.items()
    )
