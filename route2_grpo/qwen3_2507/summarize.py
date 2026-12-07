"""Align predictions by frozen ID and bootstrap paired differences by episode."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from route2_grpo.qwen3.data import fingerprint, read_rows
from route2_grpo.qwen3.evaluate import confusion, f1_scores, weighted
from .common import frozen, load, save, valid_files
from .metrics import scores
from .prepare_data import half_test


def align(rows, preds, field="prediction", subset=False):
    by_id = {r["sample_id"]: r for r in preds}
    wanted = {r["sample_id"] for r in rows}
    if len(by_id) != len(preds) or not wanted <= by_id.keys() or (not subset and wanted != by_id.keys()):
        raise ValueError("Predictions do not match frozen IDs")
    output = []
    for row in rows:
        pred = by_id[row["sample_id"]]
        if any(k in pred and row[k] != pred[k] for k in ("gold_emotion", "episode_group", "has_memory")):
            raise ValueError("Prediction metadata differs from the frozen target")
        output.append(dict(row, prediction=pred[field]))
    return output


def historical(root, half, reference):
    paths = {
        "034/base": "034_*/server_result/base/predictions.jsonl",
        "034/sft": "034_*/server_result/sft-42-epoch1/predictions.jsonl",
        "035/base": "035_*/server_result/greedy/half-test/base/predictions.jsonl",
        "035/sft": "035_*/server_result/greedy/half-test/sft-42-epoch2/predictions.jsonl",
        "036/grpo": "036_*/server_result/greedy/half-test/grpo-42-from-epoch2/predictions.jsonl",
    }
    output, sources = {}, {}
    for name, pattern in paths.items():
        (path,) = root.glob(pattern)
        output[name] = align(half, read_rows(path))
        sources[name] = dict(file=str(path.relative_to(root)), sha256=fingerprint(path))
    (original,) = root.glob("028_*/prediction_seal.json")
    path = original.parent / "predictions.jsonl"
    blob = path.read_bytes() if path.exists() else gzip.decompress(reference.read_bytes())
    digest = hashlib.sha256(blob).hexdigest()
    if digest != load(original)["prediction_sha256"]:
        raise ValueError("028 predictions differ from their original seal")
    output["028/astra"] = align(half, list(map(json.loads, blob.splitlines())), "emotion", subset=True)
    sources["028/astra"] = dict(file=str(path.relative_to(root)), sha256=digest)
    return output, sources


def bootstrap(runs, names, iterations=10000):
    episodes = sorted({r["episode_group"] for r in next(iter(runs.values()))})
    rng = np.random.default_rng(42)
    draws = rng.multinomial(len(episodes), [1 / len(episodes)] * len(episodes), size=iterations)

    def indicators(cm):
        return dict(
            accuracy=cm[:, :7, :7].diagonal(axis1=1, axis2=2).sum(1) / cm.sum(axis=(1, 2)),
            weighted_f1=weighted(cm),
            macro_f1=f1_scores(cm).mean(axis=1),
        )

    boots, points = {}, {}
    for name, rows in runs.items():
        blocks = np.stack([confusion([r for r in rows if r["episode_group"] == e]) for e in episodes])
        boots[name] = indicators((draws @ blocks.reshape(len(episodes), -1)).reshape(-1, 7, 8))
        points[name] = scores(rows)
    results = {}
    for i, name in enumerate(names):
        for ref in [r for r in runs if r not in names] + names[:i]:
            results[f"{name} minus {ref}"] = {
                k: dict(
                    delta_pp=100 * (points[name][k] - points[ref][k]),
                    ci95_pp=np.percentile(100 * (v - boots[ref][k]), [2.5, 97.5]).tolist(),
                )
                for k, v in boots[name].items()
            }
    return results


def summarize(exp, out):
    target = {
        "selector_974": frozen(exp / "data/selector_974.jsonl"),
        "half_test_1489": half_test(next(exp.parent.glob("034_*/*.pyz"))),
    }
    archive, sources = historical(
        exp.parent, target["half_test_1489"], exp / "reference/028_predictions.jsonl.gz"
    )
    table, new_half = {}, {}
    for group in ("g1", "g2", "g3"):
        for stage in ("base", "sft") if group == "g1" else ("base", "sft", "grpo-best"):
            name = f"{group}/{stage}"
            table[name] = {}
            candidate = "base"
            if stage != "base":
                selection = out / group / (stage + "_selection.json")
                if not selection.is_file():
                    continue
                candidate = load(selection)["best"]
            for split, rows in target.items():
                directory = out / group / split / candidate
                file = directory / "metrics.json"
                if not file.is_file():
                    continue
                if not valid_files(directory, load(file)["artifacts"]):
                    raise ValueError(f"Incomplete result: {directory}")
                pred = align(rows, read_rows(directory / "predictions.jsonl"))
                table[name][split] = dict(candidate=candidate, **scores(pred))
                if split == "half_test_1489":
                    new_half[name] = pred
    comparisons = bootstrap(archive | new_half, list(new_half)) if new_half else {}
    report = dict(
        table=table,
        historical={k: scores(v) for k, v in archive.items()},
        sources=sources,
        bootstrap=dict(seed=42, unit="episode", episodes=36, iterations=10000, comparisons=comparisons),
    )
    save(out / "comparison_050.json", report)
    lines = [
        "# 实验 050 结果",
        "",
        "指标为百分数。空缺表示该阶段尚未完成。",
        "",
        "| 组别及阶段 | 选模集权重 | Acc | W-F1 | Macro-F1 | 半测权重 | Acc | W-F1 | Macro-F1 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for name, entries in table.items():
        parts = [name]
        for split in target:
            row = entries.get(split)
            parts += (
                [row["candidate"]] + [f"{row[k]:.2%}" for k in ("accuracy", "weighted_f1", "macro_f1")]
                if row
                else ["—"] * 4
            )
        lines.append("| " + " | ".join(parts) + " |")
    lines += ["", "## 已归档半测试集成绩", "", "| 对照 | Acc | W-F1 | Macro-F1 |", "|---|---:|---:|---:|"]
    for name, row in report["historical"].items():
        lines.append(
            "| "
            + " | ".join([name] + [f"{row[k]:.2%}" for k in ("accuracy", "weighted_f1", "macro_f1")])
            + " |"
        )
    lines += [
        "",
        "## 36 集配对 Bootstrap",
        "",
        "差值单位为百分点，括号内为 10,000 次重采样的 95% 区间。",
        "",
        "| 当前权重减对照权重 | Acc | W-F1 | Macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for pair, values in comparisons.items():
        cells = [
            f"{v['delta_pp']:+.2f} [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]" for v in values.values()
        ]
        lines.append("| " + " | ".join([pair] + cells) + " |")
    (out / "comparison_050.md").write_text("\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    summarize(a.experiment, a.out)
