"""Unit tests for Stage-2 GRPO continuation data, chunk stratification, and early stopping."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from route2_grpo.qwen3.data import EMOTIONS, read_rows, write_rows
from route2_grpo.qwen3_2507.common import load, save
from route2_grpo.qwen3_2507_continue.prepare_continue_data import (
    STAGE2_CHUNK_SIZE,
    STAGE2_CHUNKS,
    STAGE2_TOTAL,
    build_stage2_chunks,
    prepare_fold1_remaining,
)
from route2_grpo.qwen3_2507_continue.runner import continue_group

ROOT = Path(__file__).resolve().parents[3]
EXP050 = ROOT / "experiment/050_Qwen3_4B_2507_分布重构_SFT_GRPO"


class ContinueDataTests(unittest.TestCase):
    def test_frozen_fold1_remaining_zero_leakage(self):
        manifest = load(EXP050 / "data_continue/continue_manifest.json")
        orig = load(EXP050 / "data/manifest.json")
        rem = read_rows(EXP050 / "data_continue/fold1_remaining_2159.jsonl")
        s1 = read_rows(EXP050 / "data/grpo_1024.jsonl")
        self.assertEqual(len(rem), 2159)
        self.assertEqual(manifest["remaining_count"], 2159)
        self.assertTrue(all(r["fold"] == 1 for r in rem))
        rem_ids = {r["sample_id"] for r in rem}
        s1_ids = {r["sample_id"] for r in s1}
        self.assertEqual(len(rem_ids), 2159)
        self.assertTrue(rem_ids.isdisjoint(s1_ids))
        self.assertEqual(len(rem_ids | s1_ids), 3183)
        for name in ("sft_direct.jsonl", "sft_reasoning.jsonl", "selector_974.jsonl"):
            other_ids = {r["sample_id"] for r in read_rows(EXP050 / "data" / name)}
            self.assertTrue(rem_ids.isdisjoint(other_ids), f"Leaked into {name}")
        self.assertTrue({r["episode_group"] for r in rem} <= set(orig["episodes"]["fold1_grpo"]))

    def test_stage2_chunk_builder_mixed_minority_and_stratification(self):
        s1 = read_rows(EXP050 / "data/grpo_1024.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rollouts_dir = tmp_dir / "rollouts"
            rollouts_dir.mkdir()
            # Synthesize 64 Stage-1 rollout files:
            # Make ~70% of disgust/fear/sadness mixed (varying win counts 1..7), rest all_wrong or all_right
            step_groups = []
            for idx, row in enumerate(s1):
                emo = row["gold_emotion"]
                if emo in ("disgust", "fear", "sadness"):
                    mod = idx % 10
                    wins = 0 if mod < 2 else (8 if mod == 9 else ((idx % 7) + 1))
                else:
                    wins = 4
                attempts = [dict(reward=1.0 if j < wins else 0.0) for j in range(8)]
                step_groups.append(dict(sample_id=row["sample_id"], gold_emotion=emo, attempts=attempts))
            for step in range(64):
                write_rows(rollouts_dir / f"step-{step + 1:03d}.jsonl", step_groups[step * 16 : (step + 1) * 16])

            out_dir = tmp_dir / "cont"
            manifest = build_stage2_chunks(EXP050 / "data", EXP050 / "data_continue", rollouts_dir, out_dir)
            self.assertEqual(manifest["total"], STAGE2_TOTAL)
            self.assertEqual(manifest["num_chunks"], STAGE2_CHUNKS)
            sb = manifest["source_breakdown"]
            # Major classes are 100% unseen
            for emo in ("neutral", "joy", "surprise", "anger"):
                self.assertEqual(sb[emo]["stage1_mixed_used"], 0)
                self.assertEqual(sb[emo]["selected"], sb[emo]["unseen"])
            # Minority classes combine ALL unseen + Stage-1 mixed (max 1x reuse)
            self.assertEqual(sb["disgust"]["unseen"], 28)
            self.assertGreater(sb["disgust"]["stage1_mixed_used"], 0)
            self.assertEqual(sb["fear"]["unseen"], 23)
            self.assertGreater(sb["fear"]["stage1_mixed_used"], 0)
            self.assertEqual(sb["sadness"]["unseen"], 141)
            self.assertEqual(sb["sadness"]["selected"], 160)

            # Verify 4 equal stratified chunks with zero duplicate IDs across entire 2,048 pool
            all_ids = set()
            chunk_counts = []
            for k in range(1, STAGE2_CHUNKS + 1):
                rows = read_rows(out_dir / f"chunks/chunk_{k}.jsonl")
                self.assertEqual(len(rows), STAGE2_CHUNK_SIZE)
                c_ids = {r["sample_id"] for r in rows}
                self.assertEqual(len(c_ids), STAGE2_CHUNK_SIZE)
                self.assertTrue(all_ids.isdisjoint(c_ids))
                all_ids |= c_ids
                chunk_counts.append(Counter(r["gold_emotion"] for r in rows))
            self.assertEqual(len(all_ids), STAGE2_TOTAL)
            # Every chunk must differ by at most 1 per class (stratified round-robin)
            for emo in EMOTIONS:
                vals = [c[emo] for c in chunk_counts]
                self.assertLessEqual(max(vals) - min(vals), 1, f"Unbalanced chunk class {emo}: {vals}")

    def test_early_stopping_patience_logic(self):
        s1 = read_rows(EXP050 / "data/grpo_1024.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out = tmp_dir / "server_result"
            g2 = out / "g2"
            # Mock completed Stage-1 files
            s1_adapter = g2 / "grpo/step-64/adapter"
            s1_adapter.mkdir(parents=True)
            (s1_adapter / "adapter_model.safetensors").write_bytes(b"s1")
            (s1_adapter / "adapter_config.json").write_text("{}")
            save(g2 / "grpo/grpo_meta.json", dict(steps=64))
            save(g2 / "grpo/batch_benchmark.json", dict(micro_batch=2))
            rollouts_dir = g2 / "grpo/rollouts"
            rollouts_dir.mkdir(parents=True)
            for step in range(64):
                groups = [
                    dict(sample_id=r["sample_id"], gold_emotion=r["gold_emotion"], attempts=[dict(reward=1.0 if j < 4 else 0.0) for j in range(8)])
                    for r in s1[step * 16 : (step + 1) * 16]
                ]
                write_rows(rollouts_dir / f"step-{step + 1:03d}.jsonl", groups)
            sel_s1 = g2 / "selector_974/step-64"
            sel_s1.mkdir(parents=True)
            (sel_s1 / "predictions.jsonl").write_text("{}\n")
            save(
                sel_s1 / "metrics.json",
                dict(
                    n=974,
                    accuracy=0.58,
                    weighted_f1=0.578,
                    macro_f1=0.45,
                    format_valid_rate=1.0,
                    by_label={},
                    artifacts={"predictions.jsonl": "dummy"},
                ),
            )
            save(
                g2 / "grpo-best_selection.json",
                dict(best="step-64", candidates={"step-64": dict(adapter="grpo/step-64/adapter")}),
            )

            # Simulate chunk-1 improves (0.595), chunk-2 drops (0.590), chunk-3 drops (0.588) -> early stop!
            fake_wf1 = {"cont-step-96": 0.595, "cont-step-128": 0.590, "cont-step-160": 0.588, "cont-step-192": 0.650}
            half_calls = []

            def fake_subproc(cmd, check=False):
                if "--check" in cmd:
                    return type("R", (), {"returncode": 3})()
                # Create fake adapter when _serve_continue runs
                out_idx = cmd.index("--out") + 1
                chunk_dir = Path(cmd[out_idx])
                (chunk_dir / "adapter").mkdir(parents=True, exist_ok=True)
                (chunk_dir / "adapter/adapter_model.safetensors").write_bytes(b"cont")
                (chunk_dir / "adapter/adapter_config.json").write_text("{}")
                return type("R", (), {"returncode": 0})()

            def fake_eval(exp, out_arg, model, mode, group, target, tag, adapter, gpus):
                if target == "half_test_1489":
                    half_calls.append(tag)
                    return dict(n=1489, accuracy=0.63, weighted_f1=0.625, macro_f1=0.48, format_valid_rate=1.0, by_label={}, artifacts={"predictions.jsonl": "h"})
                w = fake_wf1[tag]
                return dict(n=974, accuracy=w + 0.01, weighted_f1=w, macro_f1=0.47, format_valid_rate=1.0, by_label={}, artifacts={"predictions.jsonl": f"p-{tag}"})

            with (
                patch("route2_grpo.qwen3_2507_continue.runner.subprocess.run", side_effect=fake_subproc),
                patch("route2_grpo.qwen3_2507_continue.runner._eval_greedy", side_effect=fake_eval),
            ):
                sel = continue_group(EXP050, out, tmp_dir / "models", "g2", gpus=2, max_chunks=4, patience=2)

            # Should stop after chunk 3 (steps 96, 128, 160), NEVER running chunk 4 (step 192)
            self.assertEqual(sel["best"], "cont-step-96")
            self.assertEqual([h["tag"] for h in sel["history"]], ["step-64", "cont-step-96", "cont-step-128", "cont-step-160"])
            self.assertIn("early_stop", sel["stopped_reason"])
            self.assertEqual(half_calls, ["cont-step-96"])


if __name__ == "__main__":
    unittest.main()
