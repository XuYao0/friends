"""One-command Stage-2 GRPO continuation with per-32-step selector_974 early stopping."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from route2_grpo.qwen3.data import fingerprint, read_rows
from route2_grpo.qwen3_2507.common import load, save, valid_files
from route2_grpo.qwen3_2507.metrics import scores
from route2_grpo.qwen3_2507.pipeline import GROUPS
from route2_grpo.qwen3_2507.prepare_data import half_test
from route2_grpo.qwen3_2507.summarize import align, bootstrap, historical
from .prepare_continue_data import STAGE2_CHUNK_SIZE, STAGE2_CHUNKS, build_stage2_chunks

CONT_GROUPS = ("g2", "g3")


def _stage1_step_number(tag: str) -> int:
    if tag.startswith("step-"):
        return int(tag.split("-", 1)[1])
    return 0


def _selector_snapshot(metrics: dict) -> dict:
    by = metrics.get("per_class", metrics.get("by_label", {}))
    neu = by.get("neutral", {})
    return dict(
        accuracy=metrics["accuracy"],
        weighted_f1=metrics["weighted_f1"],
        macro_f1=metrics["macro_f1"],
        format_valid_rate=metrics["format_valid_rate"],
        neutral_pred=neu.get("pred_count", neu.get("predicted")),
        neutral_recall=neu.get("recall"),
        fear_recall=by.get("fear", {}).get("recall"),
        disgust_recall=by.get("disgust", {}).get("recall"),
        sadness_recall=by.get("sadness", {}).get("recall"),
    )


def _eval_greedy(exp: Path, out: Path, model: Path, mode: str, group: str, target: str, tag: str, adapter: Path, gpus: int):
    root = out / group
    data = exp / "data"
    path = data / "selector_974.jsonl" if target == "selector_974" else next(exp.parent.glob("034_*/*.pyz"))
    if target == "half_test_1489" and fingerprint(path) != load(data / "manifest.json")["sources"][path.name]:
        raise ValueError("034 archive differs from the frozen 050 manifest")
    cmd = [sys.executable]
    if gpus > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={gpus}"]
    cmd += [
        "-m",
        "route2_grpo.qwen3_2507.eval_greedy",
        "--protocol",
        mode,
        "--model",
        str(model),
        "--data",
        str(path),
        "--target",
        target,
        "--out",
        str(root / target / tag),
        "--adapter",
        str(adapter),
    ]
    subprocess.run(cmd, check=True)
    folder = root / target / tag
    metrics = load(folder / "metrics.json")
    expected_n = 974 if target == "selector_974" else 1489
    if metrics["n"] != expected_n or not valid_files(folder, metrics["artifacts"]):
        raise ValueError(f"Incomplete evaluation: {folder}")
    return metrics


def continue_group(
    exp: Path,
    out: Path,
    model_root: Path,
    group: str,
    gpus: int,
    max_chunks: int = STAGE2_CHUNKS,
    patience: int = 2,
    min_delta: float = 0.0005,
    lr: float = 5e-6,
    beta: float = 0.02,
    max_new_tokens: int | None = None,
):
    kind, mode = GROUPS[group]
    model = model_root / f"Qwen3-4B-{kind}-2507"
    root = out / group
    s1_sel_path = root / "grpo-best_selection.json"
    s1_meta_path = root / "grpo/grpo_meta.json"
    if not s1_sel_path.is_file() or not s1_meta_path.is_file():
        raise FileNotFoundError(f"Stage-1 GRPO must complete before continuing {group}: missing {s1_sel_path}")

    s1_sel = load(s1_sel_path)
    start_tag = s1_sel["best"]
    start_adapter = root / s1_sel["candidates"][start_tag]["adapter"]
    base_step = _stage1_step_number(start_tag)
    start_metrics = load(root / "selector_974" / start_tag / "metrics.json")

    cont_root = root / "grpo_continue"
    cont_root.mkdir(parents=True, exist_ok=True)
    stage2_manifest_path = cont_root / "stage2_manifest.json"
    if not stage2_manifest_path.is_file():
        build_stage2_chunks(
            exp / "data",
            exp / "data_continue",
            root / "grpo/rollouts",
            cont_root,
            num_chunks=STAGE2_CHUNKS,
            chunk_size=STAGE2_CHUNK_SIZE,
        )
    s2_manifest = load(stage2_manifest_path)

    # Reuse measured micro_batch from Stage-1 GRPO if available
    s1_bench = root / "grpo/batch_benchmark.json"
    micro_batch = load(s1_bench).get("micro_batch") if s1_bench.is_file() else None

    best_tag = start_tag
    best_adapter = start_adapter
    best_wf1 = start_metrics["weighted_f1"]
    no_improve = 0
    current_adapter = start_adapter
    stopped_reason = "completed_all_chunks"

    history = [
        dict(
            chunk=0,
            tag=start_tag,
            cumulative_steps=base_step,
            adapter=str(start_adapter.relative_to(root)),
            improved=True,
            no_improve_streak=0,
            **_selector_snapshot(start_metrics),
        )
    ]
    candidates = {
        start_tag: dict(
            weighted_f1=start_metrics["weighted_f1"],
            adapter=str(start_adapter.relative_to(root)),
            adapter_sha256=fingerprint(start_adapter / "adapter_model.safetensors"),
            predictions_sha256=start_metrics["artifacts"]["predictions.jsonl"],
        )
    }

    steps_per_chunk = STAGE2_CHUNK_SIZE // 16  # 32 steps
    for idx in range(1, min(max_chunks, STAGE2_CHUNKS) + 1):
        chunk_file = cont_root / s2_manifest["chunks"][f"chunk_{idx}"]["file"]
        chunk_out = cont_root / f"chunk-{idx}"
        cum_step = base_step + idx * steps_per_chunk
        tag = f"cont-step-{cum_step}"

        cmd_args = [
            "--protocol",
            mode,
            "--model",
            str(model),
            "--adapter",
            str(current_adapter),
            "--ref-adapter",
            str(start_adapter),
            "--data",
            str(chunk_file),
            "--out",
            str(chunk_out),
            "--steps",
            str(steps_per_chunk),
            "--lr",
            str(lr),
            "--beta",
            str(beta),
            "--seed",
            str(42 + idx),
            "--port",
            os.getenv("PORT", "8052"),
            "--group-port",
            os.getenv("GROUP_PORT", "51252"),
        ]
        if micro_batch is not None:
            cmd_args += ["--micro-batch", str(micro_batch)]
        if max_new_tokens is not None:
            cmd_args += ["--max-new-tokens", str(max_new_tokens)]

        status = subprocess.run(
            [sys.executable, "-m", "route2_grpo.qwen3_2507_continue.grpo_chunk", *cmd_args, "--check"]
        ).returncode
        if status == 3:
            subprocess.run(["bash", str(exp / "run.sh"), "_serve_continue", str(model), *cmd_args], check=True)
        elif status:
            raise RuntimeError(f"Stage-2 GRPO chunk check failed: {chunk_out}")

        next_adapter = chunk_out / "adapter"
        sel_metrics = _eval_greedy(exp, out, model, mode, group, "selector_974", tag, next_adapter, gpus)
        wf1 = sel_metrics["weighted_f1"]
        improved = wf1 > best_wf1 + min_delta
        if wf1 > best_wf1:
            best_tag, best_adapter, best_wf1 = tag, next_adapter, wf1
        if improved:
            no_improve = 0
        else:
            no_improve += 1

        candidates[tag] = dict(
            weighted_f1=wf1,
            adapter=str(next_adapter.relative_to(root)),
            adapter_sha256=fingerprint(next_adapter / "adapter_model.safetensors"),
            predictions_sha256=sel_metrics["artifacts"]["predictions.jsonl"],
        )
        entry = dict(
            chunk=idx,
            tag=tag,
            cumulative_steps=cum_step,
            adapter=str(next_adapter.relative_to(root)),
            improved=improved,
            no_improve_streak=no_improve,
            **_selector_snapshot(sel_metrics),
        )
        history.append(entry)
        save(cont_root / "continue_history.json", dict(group=group, start_tag=start_tag, best=best_tag, history=history))
        print(
            f"[continue {group}] {tag}: selector W-F1={wf1*100:.2f}% (best={best_tag} {best_wf1*100:.2f}%, streak={no_improve}/{patience})",
            flush=True,
        )
        current_adapter = next_adapter
        if no_improve >= patience:
            stopped_reason = f"early_stop_after_{no_improve}_chunks_without_gain_gt_{min_delta}"
            print(f"[continue {group}] Early stopping: {stopped_reason}", flush=True)
            break

    selection = dict(
        best=best_tag,
        start_tag=start_tag,
        improved_over_stage1=(best_tag != start_tag),
        stopped_reason=stopped_reason,
        criterion=f"highest selector_974 weighted_f1 (patience={patience}, min_delta={min_delta}); keep Stage-1 on tie",
        lr=lr,
        beta=beta,
        candidates=candidates,
        history=history,
    )
    save(cont_root / "continue_selection.json", selection)

    # Always evaluate the winning continuation checkpoint on half_test_1489 (if it beat Stage 1)
    if best_tag != start_tag:
        _eval_greedy(exp, out, model, mode, group, "half_test_1489", best_tag, best_adapter, gpus)
    return selection


def summarize_continue(exp: Path, out: Path) -> dict:
    """Summarize Stage-1 + Stage-2 results on selector_974 and half_test_1489 with 36-ep paired Bootstrap."""
    target = {
        "selector_974": read_rows(exp / "data/selector_974.jsonl"),
        "half_test_1489": half_test(next(exp.parent.glob("034_*/*.pyz"))),
    }
    archive, sources = historical(
        exp.parent, target["half_test_1489"], exp / "reference/028_predictions.jsonl.gz"
    )
    table, new_half = {}, {}

    def record(name: str, group: str, candidate: str):
        table[name] = {}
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

    for group in ("g1", "g2", "g3"):
        for stage in ("sft",) if group == "g1" else ("sft", "grpo-best"):
            sel_path = out / group / f"{stage}_selection.json"
            if sel_path.is_file():
                record(f"{group}/{stage}", group, load(sel_path)["best"])
        if group in CONT_GROUPS:
            csel = out / group / "grpo_continue/continue_selection.json"
            if csel.is_file():
                record(f"{group}/grpo-continue", group, load(csel)["best"])

    comparisons = bootstrap(archive | new_half, list(new_half)) if new_half else {}
    report = dict(
        table=table,
        historical={k: scores(v) for k, v in archive.items()},
        sources=sources,
        bootstrap=dict(seed=42, unit="episode", episodes=36, iterations=10000, comparisons=comparisons),
    )
    save(out / "comparison_050_continue.json", report)

    lines = [
        "# 实验 050 接力续训汇总",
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

    lines += ["", "## 已归档半测试集参照", "", "| 对照 | Acc | W-F1 | Macro-F1 |", "|---|---:|---:|---:|"]
    for name, row in report["historical"].items():
        lines.append(
            "| " + " | ".join([name] + [f"{row[k]:.2%}" for k in ("accuracy", "weighted_f1", "macro_f1")]) + " |"
        )

    lines += [
        "",
        "## 36 集配对 Bootstrap（相对历史与前序阶段）",
        "",
        "| 对比 | Acc | W-F1 | Macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for pair, values in comparisons.items():
        cells = [
            f"{v['delta_pp']:+.2f} [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]" for v in values.values()
        ]
        lines.append("| " + " | ".join([pair] + cells) + " |")
    (out / "comparison_050_continue.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=("g2", "g3", "all", "summarize"), default="all", nargs="?")
    for k in ("experiment", "out", "models"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--max-chunks", type=int, default=int(os.getenv("CONT_CHUNKS", str(STAGE2_CHUNKS))))
    p.add_argument("--patience", type=int, default=int(os.getenv("CONT_PATIENCE", "2")))
    p.add_argument("--min-delta", type=float, default=float(os.getenv("CONT_MIN_DELTA", "0.0005")))
    p.add_argument("--lr", type=float, default=float(os.getenv("CONT_LR", "5e-6")))
    p.add_argument("--beta", type=float, default=float(os.getenv("CONT_BETA", "0.02")))
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=int(v) if (v := os.getenv("CONT_MAX_NEW_TOKENS")) else None,
    )
    a = p.parse_args()

    if a.target != "summarize":
        import torch

        gpus = min(torch.cuda.device_count(), 2)
        if gpus != 2:
            raise ValueError("GRPO continuation requires two visible GPUs")
        groups = list(CONT_GROUPS) if a.target == "all" else [a.target]
        for group in groups:
            continue_group(
                a.experiment,
                a.out,
                a.models,
                group,
                gpus,
                max_chunks=a.max_chunks,
                patience=a.patience,
                min_delta=a.min_delta,
                lr=a.lr,
                beta=a.beta,
                max_new_tokens=a.max_new_tokens,
            )
    summarize_continue(a.experiment, a.out)


if __name__ == "__main__":
    main()
