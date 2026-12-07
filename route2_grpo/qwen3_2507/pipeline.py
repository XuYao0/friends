"""School pipeline stage ordering and selector-only checkpoint selection."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from route2_grpo.qwen3.data import fingerprint
from .common import load, save, valid_files
from .protocol import DIRECT, REASON, THINK

GROUPS = dict(g1=("Instruct", DIRECT), g2=("Instruct", REASON), g3=("Thinking", THINK))
PACKAGE = "route2_grpo.qwen3_2507."


def choose(out, stage, candidates):
    table = {}
    for tag, adapter in candidates:
        folder = out / "selector_974" / tag
        metrics = load(folder / "metrics.json")
        if metrics["n"] != 974 or not valid_files(folder, metrics["artifacts"]):
            raise ValueError(f"Incomplete selector: {folder}")
        table[tag] = dict(
            weighted_f1=metrics["weighted_f1"],
            adapter=str(adapter.relative_to(out)),
            adapter_sha256=fingerprint(adapter / "adapter_model.safetensors"),
            predictions_sha256=metrics["artifacts"]["predictions.jsonl"],
        )
    best = max(table, key=lambda tag: table[tag]["weighted_f1"])
    save(
        out / (stage + "_selection.json"),
        dict(best=best, criterion="highest selector weighted_f1; first candidate on tie", candidates=table),
    )
    return best, out / table[best]["adapter"]


def run(exp, out, model_root, group, stages, gpus):
    kind, mode = GROUPS[group]
    model = model_root / f"Qwen3-4B-{kind}-2507"
    root, data = out / group, exp / "data"
    base_args = ["--protocol", mode, "--model", model]

    def launch(module, *args, parallel=False):
        command = [sys.executable]
        if parallel and gpus > 1:
            command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={gpus}"]
        command += ["-m", PACKAGE + module, *base_args, *args]
        subprocess.run(command, check=True)

    def evaluate(target, tag, adapter=None):
        path = (
            data / "selector_974.jsonl" if target == "selector_974" else next(exp.parent.glob("034_*/*.pyz"))
        )
        if (
            target == "half_test_1489"
            and fingerprint(path) != load(data / "manifest.json")["sources"][path.name]
        ):
            raise ValueError("034 archive differs from the frozen 050 manifest")
        launch(
            "eval_greedy",
            "--data",
            path,
            "--target",
            target,
            "--out",
            root / target / tag,
            *(["--adapter", adapter] if adapter else []),
            parallel=True,
        )

    if stages in ("smoke", "template"):
        launch("smoke", "--data", data, "--out", out / "template_smoke" / group)
        if stages == "smoke":
            launch("smoke", "--gpu", "--data", data, "--out", out / "smoke_gpu" / group)
        return
    launch("sft", "--data", data, "--out", root / "sft", parallel=True)
    epochs = load(root / "sft/sft_meta.json")["checkpoints"]
    candidates = [(f"epoch{i}", root / "sft" / epochs[str(i)]["path"]) for i in (1, 2)]
    for tag, adapter in candidates:
        evaluate("selector_974", tag, adapter)
    best, checkpoint = choose(root, "sft", candidates)
    evaluate("selector_974", "base")
    if group != "g1":
        launch(
            "probe_pass8",
            "--data",
            data / "grpo_probe_256.jsonl",
            "--adapter",
            checkpoint,
            "--out",
            root / "probe",
        )
    if group != "g1" and stages == "sft":
        return
    if group == "g1":
        evaluate("half_test_1489", "base")
        evaluate("half_test_1489", best, checkpoint)
        return
    command = [
        *base_args,
        "--adapter",
        checkpoint,
        "--data",
        data / "grpo_1024.jsonl",
        "--out",
        root / "grpo",
        "--probe-rollouts",
        root / "probe/probe_rollouts.jsonl",
        "--port",
        os.getenv("PORT", "8050"),
        "--group-port",
        os.getenv("GROUP_PORT", "51250"),
    ]
    if override := os.getenv("GRPO_MAX_NEW_TOKENS"):
        command += ["--max-new-tokens", override]
    status = subprocess.run([sys.executable, "-m", PACKAGE + "grpo", *command, "--check"]).returncode
    if status == 3:
        subprocess.run(["bash", exp / "run.sh", "_serve", model, *command], check=True)
    elif status:
        raise RuntimeError("GRPO artifact check failed")
    finalists = [(best, checkpoint)]
    for step in (32, 64):
        tag = f"step-{step}"
        adapter = root / "grpo" / tag / "adapter"
        evaluate("selector_974", tag, adapter)
        finalists.append((tag, adapter))
    winner, adapter = choose(root, "grpo-best", finalists)
    evaluate("half_test_1489", "base")
    evaluate("half_test_1489", best, checkpoint)
    if winner != best:
        evaluate("half_test_1489", winner, adapter)


def download(model_root, kinds):
    from safetensors import safe_open
    from .common import tokenizer

    def complete(path):
        try:
            load(path / "config.json")
            tokenizer(path)
            index = path / "model.safetensors.index.json"
            names = set(load(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
            if not names:
                return False
            for name in names:
                with safe_open(path / name, framework="pt", device="cpu") as f:
                    if not f.keys():
                        return False
            return True
        except (OSError, ValueError, RuntimeError, KeyError):
            return False
        except Exception as exc:
            # safetensors versions expose different exception classes for a partial shard.
            if type(exc).__name__ == "SafetensorError":
                return False
            raise

    for kind in dict.fromkeys(kinds):
        name = f"Qwen3-4B-{kind}-2507"
        path = model_root / name
        if not complete(path):
            try:
                from modelscope import snapshot_download

                snapshot_download("Qwen/" + name, local_dir=str(path))
            except Exception as error:
                print(
                    f"ModelScope download unavailable ({type(error).__name__}); trying Hugging Face",
                    flush=True,
                )
                from huggingface_hub import snapshot_download

                snapshot_download("Qwen/" + name, local_dir=path)
            if not complete(path):
                raise ValueError(f"Incomplete model download: {path}")
        print(f"Verified model: {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("download", "smoke", "g1", "g2", "g3", "sft-all", "all", "summarize"))
    for k in ("experiment", "out", "models"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    groups = [a.action] if a.action in GROUPS else list(GROUPS)
    if a.action != "summarize":
        download(a.models, [GROUPS[g][0] for g in groups])
    if a.action == "download":
        return
    if a.action != "summarize":
        import torch

        gpus = min(torch.cuda.device_count(), 2)
        if gpus == 0 or (a.action in ("all", "g2", "g3") and gpus != 2):
            raise ValueError("SFT/evaluation need at least one GPU. GRPO needs two")
        for group in groups:
            if a.action in ("all", "smoke"):
                run(a.experiment, a.out, a.models, group, "smoke", gpus)
        if a.action == "smoke":
            return
        for group in groups:
            run(a.experiment, a.out, a.models, group, "sft" if a.action == "sft-all" else "full", gpus)
    if a.action in ("summarize", "all"):
        from .summarize import summarize

        summarize(a.experiment, a.out)


if __name__ == "__main__":
    main()
