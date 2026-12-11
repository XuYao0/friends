import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from route2_grpo.history28 import writer
from route2_grpo.history28.retrieval import blocks, static_choice


class TinyTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(x) for x in text]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize and add_generation_prompt and not enable_thinking
        return [1] + self.encode(messages[-1]["content"]) + [2]


SCENES = [
    {"id": "past", "episode": "train", "order": 0,
     "lines": ["Sam: I lost my suitcase.", "Pat: At the airport?", "Sam: My passport is inside!"]},
    {"id": "held-out", "episode": "test", "order": 1, "lines": ["Pat: My suitcase!"]},
    {"id": "other", "episode": "train", "order": 2, "lines": ["Sam: At the airport."]},
    {"id": "empty", "episode": "train", "order": 3, "lines": []},
    {"id": "late", "episode": "train", "order": 5, "lines": ["Sam: Suitcase."]},
]
TRAIN = [{"id": "future", "episode": "train", "order": 4,
          "target": "Sam: Suitcase airport passport.", "context": []}]


class TestWriter(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.tok = TinyTokenizer()
        base = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=128, hidden_size=16, intermediate_size=32, head_dim=8,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            pad_token_id=0, eos_token_id=2, bos_token_id=1,
        ))
        self.model = get_peft_model(base, LoraConfig(
            task_type="CAUSAL_LM", r=2, target_modules=["q_proj", "v_proj"], lora_dropout=0.1,
        )).eval()

    def test_mask_padding_and_current_scene_only(self):
        letters = writer._letters(self.tok, self.model.device)
        prompts = [writer._encode(self.tok, s) for s in SCENES]
        actual = writer._logps(self.model, 0, letters, prompts)
        for i, (ids, n) in enumerate(prompts):
            full = self.model(torch.tensor([ids])).logits[0, -1, letters[:n]]
            torch.testing.assert_close(actual[i, :n], full.log_softmax(-1))
            self.assertEqual(actual[i, n:].exp().sum().item(), 0)
        self.assertEqual(prompts[0], writer._encode(self.tok, dict(SCENES[0], target="secret")))
        result = writer.choose_cards(self.model, self.tok, SCENES, batch=3)
        self.assertEqual(result["empty"], -1)
        self.assertEqual(result, writer.choose_cards(self.model, self.tok, SCENES, batch=1))
        with self.assertRaisesRegex(ValueError, "has .* tokens"):
            writer._encode(self.tok, {"id": "long", "lines": [str(i) * 420 for i in range(8)]})

    def test_train_on_future_reward(self):
        calls = []

        def reward(scene, choices, future):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(self.model.training)
            self.assertEqual(future, TRAIN)
            self.assertLess(scene["order"], future[0]["order"])
            self.assertEqual(len(set(choices)), len(choices))
            self.assertTrue(all(-1 <= i < len(blocks(scene)) for i in choices))
            calls.append(scene["id"])
            return [0.0 if scene["id"] == "other" or len(calls) > 4 else float(i + 1) for i in choices]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            updates = []
            original_step = torch.optim.AdamW.step

            def count_step(optimizer):
                updates.append(optimizer)
                return original_step(optimizer)

            with patch.object(torch.optim.AdamW, "step", count_step):
                writer.train_writer(self.model, self.tok, SCENES, TRAIN, reward_fn=reward, out=out,
                                    warm_steps=1, steps=3, batch=3, micro=1, group=12,
                                    lr=0.01, warm_lr=0.01)
            warm, first, second, last = map(json.loads, (out / "steps.jsonl").read_text().splitlines())
            self.assertEqual({g["scene_id"]: g["choice"] for g in warm["groups"]},
                             {s["id"]: static_choice(s) for s in SCENES[::2]})
            self.assertCountEqual(calls, ["past", "other"] * 3)
            self.assertAlmostEqual(first["kl"], 0, places=6)
            self.assertGreater(first["grad_norm"], 0)
            self.assertEqual(first["zero_variance_groups"], 1)
            self.assertGreater(second["kl"], 0)
            self.assertEqual(len(updates), 3)
            self.assertFalse(last["updated"])
            self.assertEqual(last["zero_variance_groups"], 2)
            self.assertEqual(last["kl"], 0)
            for g in first["groups"]:
                self.assertEqual(g["future_ids"], ["future"])
                self.assertEqual(len(g["choices"]), 12)
                if g["scene_id"] == "past":
                    self.assertIn(-1, g["choices"])
                    self.assertEqual(g["rewards"], [x + 1 for x in g["choices"]])
            a, b = (load_file(out / stage / "adapter_model.safetensors") for stage in ("warm", "rl"))
            self.assertTrue(any(not torch.equal(a[k], b[k]) for k in a))

    def test_no_future_no_reward(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "No training scenes"):
            writer.train_writer(self.model, self.tok, SCENES, [], out=tmp, reward_fn=self.fail)
