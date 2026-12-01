"""Shared serialization and length statistics for the two SFT datasets."""

import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from route2_grpo.protocol.episode_manifest import file_hash


def length_stats(values):
    """Nearest-rank percentiles. Empty populations have no numerical quantiles."""
    ordered = sorted(values)
    n = len(ordered)
    return {
        "count": n,
        "avg": sum(ordered) / n if n else None,
        **{f"p{p}": ordered[ceil(n * p / 100) - 1] if n else None for p in (50, 95, 99)},
        "max": ordered[-1] if n else None,
    }


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def publish(out_dir, stem, rows, summary_name, summary):
    """Stage both files under the caller's directory lock. Publish the checksum last."""
    with TemporaryDirectory(dir=out_dir) as temp:
        data = Path(temp) / f"{stem}.jsonl"
        with data.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(encode(row) + "\n")
        summary = {**summary, "total": len(rows), "sha256": file_hash(data)}
        report = Path(temp) / summary_name
        report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        data.replace(out_dir / data.name)
        report.replace(out_dir / summary_name)
    return summary
