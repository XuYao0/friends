"""Exercise the real SFT -> common checkpoint -> online GRPO -> paired report on a tiny CPU Qwen3."""

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
EXTRAS = all(importlib.util.find_spec(name) for name in ("peft", "trl", "transformers", "torch"))


@unittest.skipUnless(EXTRAS, "requires the Qwen3 training environment")
class TrainingPipeline(unittest.TestCase):
    def test_two_online_updates_and_paired_results(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        from route2_grpo.qwen3.data import (
            dumps,
            fingerprint,
            prompt,
            read_rows,
            write_rows,
        )

        torch.manual_seed(77)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, data, run = [root / k for k in ("model", "data", "run")]
            model.mkdir()
            data.mkdir()
            words = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "assistant": 3}
            vocab = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
            vocab.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=vocab, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
            )
            tokenizer.chat_template = (
                "{% for m in messages %}{{m.content}} {% endfor %}"
                "{% if add_generation_prompt and not enable_thinking %}assistant{% endif %}"
            )
            answers = [dumps({"reason": "Evidence.", "emotion": e}) for e in ("joy", "neutral")]
            tokenizer.add_tokens(answers)
            tokenizer.save_pretrained(model)
            net = Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=len(tokenizer),
                    hidden_size=32,
                    head_dim=8,
                    intermediate_size=48,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=1024,
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                )
            )
            manifest = {"rows": {}, "sha256": {}}
            for split in ("sft", "grpo", "selector", "diagnostic", "fold0"):
                rows = []
                for i in range(4):
                    rows.append(
                        {
                            "sample_id": f"{split}{i}",
                            "episode_group": f"{split}-{i // 2}",
                            "target": {"speaker": "A", "text": "Oh."},
                            "local_dialogue": [],
                            "has_memory": i % 2 == 0,
                            "memory": "A recalled event.",
                            "final_reason": "Evidence.",
                            "gold_emotion": ("neutral", "joy")[i % 2],
                        }
                    )
                path = data / (split + ".jsonl")
                write_rows(path, rows)
                manifest["rows"][split] = len(rows)
                manifest["sha256"][path.name] = fingerprint(path)
            (data / "manifest.json").write_text(dumps(manifest))
            # Make two valid actions likely in this six-token vocabulary. Rewards
            # still come from actual sampled model outputs and the production parser.
            ids = tokenizer(prompt(tokenizer, rows[0]), return_tensors="pt").input_ids
            with torch.no_grad():
                h = net.model(ids).last_hidden_state[0, -1]
                net.lm_head.weight.zero_()
                for answer in answers:
                    net.lm_head.weight[tokenizer.convert_tokens_to_ids(answer)].copy_(
                        7 * h / h.square().sum()
                    )
            net.save_pretrained(model)
            env = dict(
                os.environ,
                PYTHONPATH=str(ROOT),
                HF_HUB_OFFLINE="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                TOKENIZERS_PARALLELISM="false",
                HF_HUB_DISABLE_TELEMETRY="1",
            )
            flags = [
                "--model",
                str(model),
                "--data",
                str(data),
                "--run",
                str(run),
                "--cpu",
                "--seeds",
                "42",
                "--backend",
                "transformers",
                "--micro-batch",
                "2",
                "--prompts-per-step",
                "2",
                "--generations",
                "4",
                "--max-new-tokens",
                "1",
                "--eval-batch",
                "2",
                "--diag-every",
                "1",
                "--bootstrap",
                "32",
            ]
            for step in ("sft", "select", "grpo", "evaluate", "report", "report"):
                cmd = [sys.executable, "-m", "route2_grpo.qwen3.train", step, *flags]
                cp = subprocess.run(cmd, check=False, env=env, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(cp.returncode, 0, cp.stderr[-4000:] + cp.stdout[-2000:])
            groups = read_rows(run / "grpo-42/rollouts.jsonl")
            self.assertEqual(len(groups), 4)
            self.assertEqual({r["step"] for r in groups}, {1, 2})
            self.assertTrue(any(len(set(r["rewards"])) > 1 for r in groups))
            self.assertGreater(
                json.loads((run / "grpo-42/diagnostic-2.json").read_text())["lora_relative_change"], 0
            )
            report = json.loads((run / "report/metrics.json").read_text())
            self.assertEqual(report["full_fold"]["n"], 4)
            self.assertEqual(report["with_actual_memory"]["n"], 2)
            self.assertIn("grpo_minus_sft", report["full_fold"]["mean"])
