"""Prepare and train the four fixed-history Fold 0 emotion classifiers."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from memory_engine.schema import render_card_markdown, render_fast_markdown
from route2_grpo.models.recognizer import load_composite_store_snapshot
from route2_grpo.protocol.episode_manifest import digest, file_hash, read_json, require, write_json
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic
from route2_grpo.training.train_scorer import compute_classification_and_nll_metrics

ARMS = ("full", "no_local_dialogue", "no_recent_scenes", "no_character_card")
INPUTS = {
    "train_all_eval_9638.jsonl": "cfa860db710acf859a53c7bd8054a28d0f86f51d20a54ead129e70bced2daa33",
    "composite_memory_016_023.json": "b61983b3d866d5552d6697bd9597d4ff2a1db3cf85c27d25f5c63822df1db0b8",
}
TRAIN_OPTIONS = [
    "--mode", "memory", "--prompt-layout", "memory_first", "--fold", "0",
    "--epochs", "1", "--seed", "42", "--bucket-size-mult", "1",
    "--attn-implementation", "sdpa", "--max-seq-len", "8192", "--gradient-checkpointing", "--verify-reload",
    "--view-prob-full", "1", "--view-prob-no-fast", "0",
    "--view-prob-dialog-only", "0", "--view-prob-drop-one-fast", "0",
]


def scene_episode(scene):
    # In the frozen "The One That Could Have Been" transcript, scene 19 announces
    # the start of S06E16. Scene 20 is its first spoken scene. Both halves use file 134.
    if (scene.file_id, scene.season, scene.episode) == (134, 6, 15) and scene.start_scene_id >= 20:
        return (6, 16)
    return (scene.season, scene.episode)


class FixedHistory:
    def __init__(self, store):
        self.targets = {}
        self.previous = {}
        self.scene_text = {}
        episodes = defaultdict(list)
        for scene in store.fast_records:
            require(scene.start_scene_pk == scene.end_scene_pk, "Expected one record per scene")
            require(scene.start_scene_pk not in self.targets, "Duplicate scene in memory snapshot")
            self.targets[scene.start_scene_pk] = scene
            episodes[(scene.file_id, scene_episode(scene))].append(scene)
            if not scene.skipped:
                self.scene_text[scene.record_id] = render_fast_markdown(scene).strip()

        for scenes in episodes.values():
            scenes.sort(key=lambda s: s.start_scene_id)
            for i, scene in enumerate(scenes):
                previous = scenes[max(0, i - 3):i]
                require(all(s.end_order < scene.start_order for s in previous), "Overlapping scenes")
                self.previous[scene.start_scene_pk] = [s.record_id for s in previous if not s.skipped]

        self.cards = defaultdict(list)
        self.card_text = {}
        for card in store.character_cards:
            self.card_text[card.card_id] = render_card_markdown(card).strip()
            for name in {s.casefold() for s in [card.character, *card.aliases]}:
                self.cards[name].append(card)
        for cards in self.cards.values():
            cards.sort(key=lambda c: c.season_end, reverse=True)
            require(len({c.season_end for c in cards}) == len(cards), "Ambiguous speaker card")

    def evidence(self, row):
        scene = self.targets[row["scene_pk"]]
        require(scene.start_order <= row["target_order"] <= scene.end_order,
                f"Target falls outside its aligned scene: {row['sample_id']}")
        matches_episode = scene_episode(scene) == (row["season"], row["episode"])
        recent = self.previous[row["scene_pk"]] if matches_episode else []
        speaker = row["target"]["speaker"].strip().casefold()
        card_id = next((c.card_id for c in self.cards[speaker] if c.season_end < row["season"]), None)
        return {"sample_id": row["sample_id"], "fold": row["fold"], "scene_ids": recent,
                "card_id": card_id, "local_turns": len(row["local_dialogue"]),
                "episode_mismatch": not matches_episode}

    def model_row(self, row, evidence, arm, protocol):
        blocks = []
        if arm != "no_character_card" and evidence["card_id"]:
            blocks.append(self.card_text[evidence["card_id"]])
        if arm != "no_recent_scenes":
            blocks.extend(self.scene_text[s] for s in evidence["scene_ids"])
        return {**row, "local_dialogue": [] if arm == "no_local_dialogue" else row["local_dialogue"],
                "tool_output": "\n\n".join(blocks) or None, "protocol_sha256": protocol}


def coverage(rows):
    return {"count": len(rows), "with_local_dialogue": sum(bool(r["local_turns"]) for r in rows),
            "with_card": sum(bool(r["card_id"]) for r in rows),
            "with_recent_scenes": sum(bool(r["scene_ids"]) for r in rows),
            "scene_count_histogram": dict(sorted(Counter(len(r["scene_ids"]) for r in rows).items())),
            "episode_mismatches": [r["sample_id"] for r in rows if r["episode_mismatch"]]}


def arm_protocol(arm):
    return digest({"recipe": "fixed_recent_scene_v1", "arm": arm, "source_files": INPUTS})


def prepare(bundle, out):
    for name, expected in INPUTS.items():
        require(file_hash(bundle / name) == expected, f"Wrong frozen input: {bundle / name}")
    rows = list(iter_jsonl(bundle / "train_all_eval_9638.jsonl"))
    require(len({r["sample_id"] for r in rows}) == len(rows) == 9638, "Unexpected target set")
    require(Counter(r["fold"] for r in rows) == {0: 3224, 1: 3183, 2: 3231}, "Unexpected folds")
    require(all(len(r["local_dialogue"]) <= 12 for r in rows), "Unexpected local dialogue length")
    history = FixedHistory(load_composite_store_snapshot(bundle / "composite_memory_016_023.json"))
    evidence = [history.evidence(r) for r in rows]
    write_jsonl_atomic(out / "evidence.jsonl", evidence)
    hashes = {}
    for arm in ARMS:
        path = out / "data" / f"{arm}.jsonl"
        protocol = arm_protocol(arm)
        write_jsonl_atomic(path, (history.model_row(r, e, arm, protocol)
                                  for r, e in zip(rows, evidence, strict=True)))
        hashes[arm] = file_hash(path)
    audit = {"source_files": INPUTS, "arm_data_sha256": hashes,
             "train": coverage([e for e in evidence if e["fold"] != 0]),
             "fold0": coverage([e for e in evidence if e["fold"] == 0])}
    write_json(out / "preparation.json", audit)
    print(f"Prepared {audit['train']['count']} training and {audit['fold0']['count']} held-out targets.",
          flush=True)
    return hashes, {r["sample_id"]: r["gold_emotion"] for r in rows if r["fold"] == 0}


def compare(run_root, expected_gold):
    predictions, metrics, changes = {}, {}, {}
    for arm in ARMS:
        rows = list(iter_jsonl(run_root / arm / "oof_preds_fold0.jsonl"))
        by_id = {r["sample_id"]: r for r in rows}
        require(len(rows) == len(by_id) and by_id.keys() == expected_gold.keys(),
                f"{arm}: held-out targets differ")
        require(all(r["fold"] == 0 and r["gold_emotion"] == expected_gold[s] for s, r in by_id.items()),
                f"{arm}: fold or gold mismatch")
        metrics[arm] = compute_classification_and_nll_metrics(rows)
        predictions[arm] = by_id
    keys = ("accuracy", "weighted_f1", "macro_f1", "mean_nll")
    for arm in ARMS[1:]:
        full = predictions["full"]
        ablated = predictions[arm]
        changed = [s for s in expected_gold if full[s]["input_sha256"] != ablated[s]["input_sha256"]]
        changes[arm] = {
            "changed_inputs": {
                "count": len(changed),
                "full": compute_classification_and_nll_metrics([full[s] for s in changed]),
                "ablated": compute_classification_and_nll_metrics([ablated[s] for s in changed]),
            },
            "full_minus_ablated": {k: metrics["full"][k] - metrics[arm][k] for k in keys},
            "full_only_correct": sum(full[s]["pred_emotion"] == g and ablated[s]["pred_emotion"] != g
                                     for s, g in expected_gold.items()),
            "ablated_only_correct": sum(ablated[s]["pred_emotion"] == g and full[s]["pred_emotion"] != g
                                        for s, g in expected_gold.items()),
        }
    return {"fold": 0, "metrics": metrics, "paired_comparisons": changes}


@contextmanager
def experiment_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another experiment process is writing to {out}") from None
        yield


def run(args):
    out = args.out_dir.resolve()
    with experiment_lock(out):
        hashes, gold = prepare(args.bundle_dir, out)
        if args.prepare_only:
            return
        model = Path(args.model_name_or_path).expanduser()
        options = [*TRAIN_OPTIONS, "--effective-batch-size", "16", "--model-name-or-path", str(model.resolve()) if model.exists()
                   else args.model_name_or_path, "--micro-batch-size", str(args.micro_batch_size),
                   "--eval-batch-size", str(args.eval_batch_size)]
        run_root = out / "runs"
        config = {"data_sha256": hashes, "trainer_options": options}
        config_path = run_root / "config.json"
        if config_path.exists():
            require(read_json(config_path) == config, "Different run configuration. Use another --out-dir.")
        else:
            require(not run_root.exists() or not any(run_root.iterdir()), "Unrecognized existing run directory")
            write_json(config_path, config)
        for arm in ARMS:
            arm_out = run_root / arm
            summary_path = arm_out / "oof_fold0_summary.json"
            if not summary_path.exists():
                print(f"Training {arm}", flush=True)
                subprocess.run([sys.executable, "-m", "route2_grpo.training.train_scorer", *options,
                                "--data-path", str(out / "data" / f"{arm}.jsonl"),
                                "--out-dir", str(arm_out)], check=True)
            report = read_json(summary_path)
            token_stats = [report["eval_token_stats"], *report["train_token_stats_by_epoch"]]
            require(all(stats["truncated_count"] == 0 for stats in token_stats),
                    f"Scorer truncated prescribed evidence: {arm_out}")
            require(report["protocol_sha256"] == arm_protocol(arm)
                    and report["train_samples"] == 6414 and report["eval_samples"] == len(gold)
                    and report["reload_consistency"]["passed"]
                    and file_hash(arm_out / "oof_preds_fold0.jsonl") == report["oof_sha256"],
                    f"Incomplete or inconsistent output: {arm_out}")
        result = compare(run_root, gold)
        write_json(out / "comparison.json", result)
        print(f"{'arm':20} {'Acc':>8} {'W-F1':>8} {'Macro-F1':>9} {'NLL':>8}")
        for arm, m in result["metrics"].items():
            print(f"{arm:20} {100*m['accuracy']:8.2f} {100*m['weighted_f1']:8.2f} "
                  f"{100*m['macro_f1']:9.2f} {m['mean_nll']:8.4f}")


def smoke_rows(bundle):
    if bundle is not None:
        for name, expected in INPUTS.items():
            require(file_hash(bundle / name) == expected, f"Wrong frozen input: {bundle / name}")
        history = FixedHistory(load_composite_store_snapshot(bundle / "composite_memory_016_023.json"))
        rows = []
        counts = Counter()
        for row in iter_jsonl(bundle / "train_all_eval_9638.jsonl"):
            split = "eval" if row["fold"] == 0 else "train"
            if counts[split] >= (1 if split == "eval" else 2):
                continue
            e = history.evidence(row)
            if e["local_turns"] == 12 and len(e["scene_ids"]) == 3 and e["card_id"]:
                rows.append(history.model_row(row, e, "full", arm_protocol("full")))
                counts[split] += 1
                if len(rows) == 3:
                    return rows
        raise ValueError("Could not find two training rows and one held-out row with all inputs")

    # Self-contained smoke fixture for a fresh GPU checkout.
    lines = ["Is the room booked?", "I asked yesterday.", "When do they open?", "At nine.",
             "I left a message.", "The phone rang.", "Who answered?", "The manager.",
             "Did she give a date?", "She checked the list.", "And then?", "She called back."]
    history = [{"speaker": ("Alex", "Sam")[i % 2], "text": line} for i, line in enumerate(lines)]
    evidence = ("# Previous-season card: Alex likes to plan ahead.\n"
                "# Scene 1: Alex found a venue.\n# Scene 2: Sam called the manager.\n"
                "# Scene 3: The manager promised to check the booking.")
    examples = [(1, "We got it!", "joy"), (2, "They cancelled again.", "anger"),
                (0, "Really? Already?", "surprise")]
    return [{"sample_id": f"smoke-{fold}", "fold": fold, "season": 2, "episode": fold + 1,
             "local_dialogue": history, "target": {"speaker": "Alex", "text": text},
             "tool_output": evidence, "gold_emotion": label, "protocol_sha256": digest("smoke-v1")}
            for fold, text, label in examples]


def run_smoke(args):
    import torch
    from route2_grpo.training.train_scorer import main as train

    require(torch.cuda.is_available(), "GPU smoke test needs a CUDA-enabled PyTorch environment")
    root = args.out_dir.resolve() / "smoke"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix="two_steps_", dir=root))
    data = out / "inputs.jsonl"
    write_jsonl_atomic(data, smoke_rows(args.bundle_dir))
    print(f"GPU: {torch.cuda.get_device_name(0)} | 1 epoch | 2 updates | minibatch 1 | {out}", flush=True)
    train([*TRAIN_OPTIONS, "--model-name-or-path", args.model_name_or_path,
           "--data-path", str(data), "--out-dir", str(out), "--effective-batch-size", "1",
           "--micro-batch-size", "1", "--eval-batch-size", "1", "--log-steps", "1"])
    report = read_json(out / "oof_fold0_summary.json")
    require(report["train_samples"] == 2 and report["total_update_steps"] == 2
            and report["eval_samples"] == 1 and report["reload_consistency"]["passed"],
            f"Smoke check failed: {out}")
    print(f"SMOKE PASS | 2 optimizer steps, 1 evaluation, checkpoint reload OK | {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, help="Directory of extracted bundle_026")
    parser.add_argument("--out-dir", type=Path, default=Path(".runs/recent_scene_fold0"))
    parser.add_argument("--model-name-or-path", default=os.environ.get("MODEL_DIR") or "Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--micro-batch-size", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="GPU: 1 epoch, 2 optimizer steps, minibatch 1")
    args = parser.parse_args()
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    if args.smoke:
        run_smoke(args)
    elif args.bundle_dir is None:
        parser.error("--bundle-dir is required for the four-arm experiment")
    else:
        run(args)


if __name__ == "__main__":
    main()
