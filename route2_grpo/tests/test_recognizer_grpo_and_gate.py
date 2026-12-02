"""Sprint A regressions. Training/inference dependencies are optional on the CPU host."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import math
import random
from statistics import stdev
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_engine.prompts import EMOTIONS, EMOTION_CRITERIA
from route2_grpo.models import recognizer as rec
from route2_grpo.models.scorer import HAS_TORCH, HAS_PEFT, HAS_TRANSFORMERS
from route2_grpo.tests.test_recognizer_sft import QwenMock
from route2_grpo.training import evaluate_gate as gate, train_recognizer_grpo as grpo, train_recognizer_sft as sft
from route2_grpo.protocol.episode_manifest import file_hash, write_json
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic
from route2_grpo.training.export_recognizer_bundle import DEFAULT_OUT, DIALOG, DIALOG_DIR, EVAL, VAULT
from route2_grpo.training.train_scorer import StandaloneGoldVault

DIALOG_OOF = DIALOG_DIR / "runs/qwen25_7b_dialog_3fold/oof_dialog_9638.jsonl"


class TestDialogAndRollouts(unittest.TestCase):
    def setUp(self):
        self.row = dict(sample_id="s", local_dialogue=[], target=dict(speaker="P", text="great\x85!", extra="secret"),
                        dialog_reason="She smiles.", final_reason="secret", tool_output="secret", gold_emotion="joy")

    def test_dialog_conversion_parse_and_mask(self):
        for think in (False, True):
            messages = rec.convert_eval_row_to_dialog_only_messages(self.row, with_think=think)
            self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant"])
            prompt = messages[0]["content"]
            self.assertTrue(prompt.isascii())
            for forbidden in ("memory", "retriev", "tool"):
                self.assertNotIn(forbidden, prompt.lower())
            self.assertNotIn("secret", str(messages))
            for criteria in EMOTION_CRITERIA.values():
                self.assertIn(criteria, prompt)
            answer = "<answer>joy</answer>"
            if think:
                answer = "<think>\nShe smiles.\n</think>\n" + answer
            self.assertEqual(messages[-1]["content"], answer)
            self.assertTrue(rec.parse_dialog_only_output(answer, require_think=think)["strict_format_ok"])
            tokenizer = QwenMock()
            item = grpo.build_rollout_training_sample(tokenizer, messages, tools=None)
            supervised = [x for x in item["labels"] if x != -100]
            self.assertEqual(tokenizer.decode(supervised), answer + "<|im_end|>\n")
            sft.audit_mask(tokenizer, item, messages)
        for text in ("<think><tool_call>x</tool_call></think><answer>joy</answer>",
                     "</tool_call><answer>joy</answer>"):
            self.assertEqual(rec.parse_dialog_only_output(text)["action"], "invalid")
        for text in ("joy", "<think></think><answer>joy</answer>", "prefix<answer>joy</answer>"):
            self.assertFalse(rec.parse_dialog_only_output(text)["strict_format_ok"])
        self.assertFalse(rec.parse_dialog_only_output("<answer>joy</answer>", require_think=True)["strict_format_ok"])
        row = dict(self.row, dialog_reason=None)
        self.assertEqual(rec.convert_eval_row_to_dialog_only_messages(row, with_think=True)[-1]["content"],
                         "<answer>joy</answer>")

    def test_dialog_sft_fold_and_class_weights(self):
        rows = [dict(sample_id=str(i), fold=f, gold_emotion=e)
                for i, (f, e) in enumerate([(0, "fear"), (1, "joy"), (2, "joy"), (1, "neutral")])]
        vault = StandaloneGoldVault.from_dataset_rows(rows)
        with patch.object(vault, "get_gold", wraps=vault.get_gold) as get:
            selected = sft.select_training_rows(rows, "dialog_only", 0, vault)
        self.assertEqual([r["sample_id"] for r in selected], ["1", "2", "3"])
        self.assertTrue(all(call.args != ("0",) and call.kwargs["exclude_fold"] == 0 for call in get.call_args_list))
        weights = grpo.compute_class_weights(selected)
        self.assertEqual(set(weights), {"neutral", "joy"})
        self.assertAlmostEqual(sum(weights.values()) / 2, 1.)
        self.assertAlmostEqual(weights["neutral"] / weights["joy"], 2.)
        with self.assertRaisesRegex(ValueError, "gold mismatch"):
            sft.select_training_rows([dict(rows[1], gold_emotion="anger")], "dialog_only", 0, vault)

    def test_dialog_sft_cli_both_frozen_inputs(self):
        cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.object(sft, "HAS_TORCH", True), \
             patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), patch.object(sft, "train_fold", return_value={}) as train:
            for path, fold, epochs in ((DIALOG_DIR / DIALOG, "0", 1), (DEFAULT_OUT / EVAL, "full", 3)):
                cli = ["--task", "dialog_only", "--data-path", str(path), "--vault", str(DEFAULT_OUT / VAULT),
                       "--fold", fold, "--save-sft-ref", "--out-dir", tmp]
                sft.main(cli if epochs == 1 else [*cli, "--epochs", str(epochs)])
                args, rows, selected, data_sha, vault_sha = train.call_args.args
                self.assertTrue(args.save_sft_ref)
                self.assertEqual((args.epochs, selected), (epochs, 0 if fold == "0" else "full"))
                self.assertEqual(len(rows), 9638 - 3224 if fold == "0" else 9638)
                self.assertTrue(all(row["fold"] != selected for row in rows))
                self.assertEqual((data_sha, vault_sha), (file_hash(path), file_hash(DEFAULT_OUT / VAULT)))

    def test_resume_restores_committed_log_and_checks_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "groups_000000004"
            checkpoint.mkdir()
            adapter, config = checkpoint / "adapter_model.safetensors", checkpoint / "adapter_config.json"
            adapter.write_bytes(b"policy")
            config.write_text("{}")
            (checkpoint / "training.pt").write_bytes(b"optimizer and RNG")
            log = root / "grpo_rollout_log.jsonl"
            committed = [dict(completed_groups=4, raw="first\x85step")]
            write_jsonl_atomic(log, committed)
            write_json(checkpoint / "progress.json", dict(completed=4, signature="fixture",
                       log_sha256=file_hash(log), training_sha256=file_hash(checkpoint / "training.pt"),
                       adapter_sha256=file_hash(adapter), adapter_config_sha256=file_hash(config)))
            extra = dict(completed_groups=8, raw="uncommitted")
            write_jsonl_atomic(log, [*committed, extra])
            with self.assertRaisesRegex(ValueError, "Resume checkpoint mismatch"):
                grpo._restore_history(checkpoint, log, "different data", 8)
            self.assertEqual(list(iter_jsonl(log)), [*committed, extra])
            self.assertEqual(grpo._restore_history(checkpoint, log, "fixture", 8), (4, committed))
            self.assertEqual(list(iter_jsonl(log)), committed)
            write_jsonl_atomic(log, [dict(completed_groups=4, raw="changed"), extra])
            before = file_hash(log)
            with self.assertRaisesRegex(ValueError, "checksum"):
                grpo._restore_history(checkpoint, log, "fixture", 8)
            self.assertEqual(file_hash(log), before)

    def test_reward_and_advantages(self):
        def reward(pred, **kwargs):
            args = dict(searched=False, r1_action="direct", r1_strict_ok=True, r2_strict_ok=None)
            args.update(kwargs)
            return grpo.compute_recognizer_reward(pred, "joy", **args)
        self.assertEqual(reward("joy"), dict(reward=1., correct=True, searched=False, invalid=False, format_ok=True))
        self.assertEqual(reward("joy", r1_strict_ok=False)["reward"], 1.)
        self.assertFalse(reward("joy", r1_strict_ok=False)["format_ok"])
        self.assertEqual(reward("fear")["reward"], 0.)
        self.assertEqual(reward("fear", r1_action="invalid")["reward"], -1.)
        for bad in ("none", None):
            self.assertEqual(reward(bad, lambda_bad=2.)["reward"], -2.)
        for penalty in (0., .01, .03):
            result = reward("joy", searched=True, r1_action="search_memory", r2_strict_ok=False,
                            lambda_search=penalty, reward_mode="class_balanced", class_weights={"joy": 2})
            self.assertFalse(result["format_ok"])
            self.assertEqual(result["reward"], 2 - penalty)
        with self.assertRaises(ValueError):
            reward("joy", reward_mode="class_balanced")
        self.assertEqual(grpo.compute_group_advantages([1, 3, 3, 1]), [-1, 1, 1, -1])
        self.assertEqual(grpo.compute_group_advantages([1, 5], mode="grpo_std"), [-1, 1])
        self.assertEqual(grpo.compute_group_advantages([1, 5]), [-2, 2])
        for mode in ("dr_grpo", "grpo_std"):
            self.assertEqual(grpo.compute_group_advantages([.1] * 3, mode=mode), [0.] * 3)

    def test_batched_retrieval_rounds_and_dialog_isolation(self):
        call = '<think>x</think><tool_call>{"name":"search_memory","arguments":{"people":["P"],"keywords":[]}}</tool_call>'
        answer = "<think>ok</think><answer>joy</answer>"
        seen = []
        def generate(conversations):
            seen.append(len(conversations))
            if len(seen) == 1:
                raw = [call, call, answer, "bad"]
            else:
                self.assertTrue(all(m[-1]["content"] == "observation" for m in conversations))
                raw = [answer, "invalid"]
            return [{"text": s} for s in raw]
        with patch.object(grpo.infer, "replay", return_value=dict(tool_output="observation")) as replay:
            result = grpo.sample_group_rollouts(self.row, object(), generate)
            self.assertEqual(replay.call_count, 2)
        self.assertEqual(seen, [4, 2])
        self.assertEqual([t["pred_emotion"] for t in result], ["joy", None, "joy", None])
        self.assertEqual(result[0]["messages"][2]["content"], call)
        tok = QwenMock()
        sample = grpo.build_rollout_training_sample(tok, result[0]["messages"], tools=rec.QWEN_SEARCH_MEMORY_TOOLS)
        self.assertEqual(tok.decode([x for x in sample["labels"] if x != -100]),
                         call + "<|im_end|>\n" + answer + "<|im_end|>\n")
        seen.clear()
        with patch.object(grpo.infer, "replay", side_effect=AssertionError("unexpected retrieval")):
            result = grpo.sample_group_rollouts(self.row, None, generate, mode="dialog_only")
        self.assertEqual(seen, [4])
        self.assertEqual([t["r1_action"] for t in result], ["invalid", "invalid", "direct", "invalid"])


def _scorer_row(i, gold, probability):
    logs = [math.log(probability if e == gold else (1 - probability) / 6) for e in EMOTIONS]
    return dict(sample_id=f"s\x85{i}", episode_group=f"E{i // 2}", fold=(i // 2) % 3, gold_emotion=gold,
                exp014_needs_long_history=i % 4 != 2, log_probs=logs, gold_log_prob=logs[EMOTIONS.index(gold)],
                pred_emotion=EMOTIONS[logs.index(max(logs))])


class TestGate(unittest.TestCase):
    def rows(self, p):
        return [_scorer_row(i, "joy" if i % 2 else "neutral", p(i)) for i in range(30)]

    def test_green_and_recognizer_w_f1_gate(self):
        mem, dia = self.rows(lambda i: .8), self.rows(lambda i: .1)
        # At unequal episode sizes, the point estimate remains per utterance.
        mem.append(dict(mem[0], sample_id="extra"))
        dia.append(dict(dia[0], sample_id="extra"))
        kwargs = dict(bootstrap_iters=50, seed=123)
        r = gate.evaluate_gate(mem, reversed(dia), recognizer_rows=mem, m1_indep_rows=dia, **kwargs)
        self.assertEqual(r["decision"], "GREEN")
        for s in (r["overall"], *r["by_fold"].values(), *r["slices"].values()):
            self.assertGreater(s["count"], 0)
            self.assertAlmostEqual(s["d_fair"]["point_estimate"], math.log(8))
            self.assertEqual(s["d_fair"]["p_two_sided"], 0.)
            self.assertEqual(s["d_fair"]["p_boot_le_zero"], 0.)
            self.assertGreater(s["delta_acc"]["ci_95_low"], 0.)
            self.assertGreater(s["delta_m_f1"]["ci_95_low"], 0.)
            self.assertGreater(s["delta_w_f1"]["ci_95_low"], 0.)
            self.assertAlmostEqual(s["kl_mem_dialog"], .8 * math.log(8) + .2 * math.log(.2 / .9))
            self.assertAlmostEqual(s["kl_dialog_mem"], .1 * math.log(.1 / .8) + .9 * math.log(.9 / .2))
        tied = gate.evaluate_gate(mem, dia, recognizer_rows=mem, m1_indep_rows=mem, **kwargs)
        self.assertEqual(tied["decision"], "YELLOW")
        only_one_positive = [row if row["fold"] == 0 else dict(d, log_probs=d["log_probs"])
                             for row, d in zip(mem, dia, strict=True)]
        self.assertEqual(gate.evaluate_gate(only_one_positive, dia, **kwargs)["decision"], "YELLOW")

    def test_yellow_red_loo_and_power(self):
        dia = self.rows(lambda i: .2)
        mem = self.rows(lambda i: .8 if i % 2 else .05)
        report = gate.evaluate_gate(mem, dia, bootstrap_iters=64)
        self.assertEqual(report["decision"], "YELLOW")
        self.assertGreater(report["slices"]["gold_non_neutral"]["d_fair"]["ci_95_low"], 0.)
        mem = self.rows(lambda i: .09 if i // 2 % 2 else .18)
        report = gate.evaluate_gate(mem, dia, bootstrap_iters=100)
        self.assertEqual(report["decision"], "RED")
        for key, delta in (("NLL", "d_fair"), ("WF1", "delta_w_f1")):
            power = report["power"][key]
            self.assertGreater(power["se_observed"], 0.)
            self.assertEqual(power["se_observed"], report["overall"][delta]["bootstrap_std"])
            self.assertAlmostEqual(power["se_37"], power["se_129"] * math.sqrt(129 / 37))
            self.assertAlmostEqual(power["mde_test"], 2.8 * power["se_37"])
            self.assertAlmostEqual(power["mde_holm_test"], 3.22 * power["se_37"])
        for near_zero, headroom, expected in ((True, False, "RED"), (False, False, "YELLOW"), (True, True, "YELLOW")):
            summary = dict(loo_near_zero=near_zero, significant_headroom=headroom)
            self.assertEqual(gate.evaluate_gate(mem, dia, bootstrap_iters=40, step5_loo_summary=summary)["decision"],
                             expected)

        summary = dict(loo_variance=1e-8, loo_variance_threshold=1e-7,
                       headroom_32=dict(ci_95_low=-.001, ci_95_high=.003))
        self.assertEqual(gate.evaluate_gate(mem, dia, bootstrap_iters=40, step5_loo_summary=summary)["decision"], "RED")
        summary["headroom_32"]["ci_95_low"] = .001
        self.assertEqual(gate.evaluate_gate(mem, dia, bootstrap_iters=40, step5_loo_summary=summary)["decision"], "YELLOW")
        power129 = gate.evaluate_gate(mem, dia, test_episodes=129, bootstrap_iters=40)["power"]["NLL"]
        self.assertEqual(power129["se_test"], power129["se_129"])

    def test_cluster_bootstrap_keeps_unequal_episodes_intact(self):
        mem, dia = [], []
        # Eight turns favor memory in one episode. Two one-turn episodes favor dialog.
        for i, fold in enumerate([0] * 8 + [1, 2]):
            for target, prob in ((mem, .8 if fold == 0 else .1), (dia, .1 if fold == 0 else .8)):
                row = _scorer_row(i, "joy", prob)
                target.append(dict(row, fold=fold, episode_group=f"E{fold}"))
        stats = gate.evaluate_gate(mem, dia, bootstrap_iters=100, seed=13)["overall"]
        scale = math.log(8)
        self.assertAlmostEqual(stats["d_fair"]["point_estimate"], .6 * scale)
        self.assertAlmostEqual(stats["delta_acc"]["point_estimate"], .6)
        rng = random.Random(13)
        samples = []
        for _ in range(100):
            big = rng.choices(range(3), k=3).count(0)
            samples.append((8 * big - (3 - big)) / (8 * big + 3 - big))
        self.assertAlmostEqual(stats["d_fair"]["bootstrap_std"], stdev(samples) * scale)
        self.assertAlmostEqual(stats["delta_acc"]["bootstrap_std"], stdev(samples))
        self.assertEqual(stats["d_fair"]["p_boot_le_zero"], sum(x <= 0 for x in samples) / 100)

    def test_pair_validation(self):
        rows = self.rows(lambda i: .5)
        for field, bad in (("fold", 2), ("gold_emotion", "fear"), ("episode_group", "other"),
                           ("exp014_needs_long_history", False), ("sample_id", "extra")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate.evaluate_gate(rows, [dict(rows[0], **{field: bad}), *rows[1:]], bootstrap_iters=10)
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                gate.evaluate_gate(rows, bad, bootstrap_iters=10)
        with self.assertRaisesRegex(ValueError, "coverage"):
            gate.evaluate_gate(rows, rows, m1_indep_rows=rows[1:], bootstrap_iters=10)
        with self.assertRaisesRegex(ValueError, "spans folds"):
            bad = [dict(rows[0], fold=2), *rows[1:]]
            gate.evaluate_gate(bad, bad, bootstrap_iters=10)

    def test_real_025_self_comparison(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            output = Path(tmp) / "gate.json"
            gate.main(["--memory-oof", str(DIALOG_OOF), "--dialog-oof", str(DIALOG_OOF),
                       "--out-json", str(output), "--bootstrap-iters", "64"])
            r = json.loads(output.read_text())
        self.assertEqual((r["overall"]["count"], r["overall"]["num_episode_groups"]), (9638, 129))
        self.assertEqual([r["by_fold"][str(i)]["count"] for i in range(3)], [3224, 3183, 3231])
        self.assertEqual(r["decision"], "RED")
        for s in (r["overall"], *r["by_fold"].values(), *r["slices"].values()):
            self.assertEqual(s["kl_mem_dialog"], 0.)
            self.assertEqual(s["kl_dialog_mem"], 0.)
            for key in ("d_fair", *gate.DELTAS):
                self.assertEqual([s[key][k] for k in ("point_estimate", "ci_95_low", "ci_95_high")], [0.] * 3)
            self.assertEqual(s["d_fair"]["p_two_sided"], 1.)
        self.assertEqual(r["power"]["WF1"]["mde_test"], 0.)


@unittest.skipUnless(HAS_TORCH and HAS_PEFT and HAS_TRANSFORMERS, "Torch, PEFT and Transformers are optional")
class TestTorchGRPO(unittest.TestCase):
    def tiny(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(42)
        return Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                max_position_embeddings=64)).eval()

    def test_dual_adapter_sft_ref_isolation(self):
        import torch
        from peft import LoraConfig, get_peft_model
        with TemporaryDirectory() as tmp:
            base, sft_dir = Path(tmp) / "base", Path(tmp) / "sft"
            model = self.tiny()
            model.save_pretrained(base)
            sft_model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                                                       target_modules=["v_proj", "o_proj"]))
            with torch.no_grad():
                for name, param in sft_model.named_parameters():
                    if "lora_B" in name:
                        param.normal_(0, .15)
            sft_model.save_pretrained(sft_dir, save_embedding_layers=False)
            model = grpo.load_policy_and_ref_peft(base, sft_dir, sft_dir)
            ids = torch.tensor([[1, 2, 3, 4]], device=model.device)
            baseline = sft._validation_logits(model, ids)
            model.set_adapter("sft_ref")
            self.assertTrue(torch.equal(baseline, sft._validation_logits(model, ids)))
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            with model.disable_adapter():
                self.assertFalse(torch.equal(baseline, sft._validation_logits(model, ids)))
            model.set_adapter("policy")
            opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.05)
            model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
            opt.step()
            self.assertFalse(torch.equal(baseline, sft._validation_logits(model, ids)))
            model.set_adapter("sft_ref")
            self.assertTrue(torch.equal(baseline, sft._validation_logits(model, ids)))
            self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if ".sft_ref." in n))

    def test_chunked_logprobs_and_grpo_loss_matches_full(self):
        import torch
        model = self.tiny()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 4, 7, 6, 1, 0]])
        attention = torch.ones_like(ids)
        attention[1, -1] = 0
        labels = ids.clone()
        labels[:, :2] = -100
        labels[1, 3:] = -100
        mask = labels[:, 1:] != -100
        chunked = grpo.compute_sequence_token_logprobs(model, ids, attention, labels, chunk_size=3)
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits[:, :-1]
        full = logits.float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        torch.testing.assert_close(chunked[mask], full[mask])
        self.assertTrue((chunked[~mask] == 0).all())
        old = chunked.detach() + torch.linspace(-.5, .4, chunked.numel()).reshape_as(chunked)
        ref = chunked.detach() + .3
        advantage = torch.tensor([1., -1.])
        ratio = (full - old).exp()
        expected = -torch.minimum(ratio * advantage[:, None], ratio.clamp(.8, 1.2) * advantage[:, None])
        diff = ref - full
        expected += .02 * (diff.exp() - diff - 1)
        expected = torch.stack([x[m].mean() for x, m in zip(expected, mask)]).mean()
        actual = grpo.compute_grpo_policy_loss(chunked, old, ref, advantage, mask)
        torch.testing.assert_close(actual, expected)
        chunked.retain_grad()
        actual.backward()
        self.assertTrue((chunked.grad[~mask] == 0).all())
        self.assertGreater(model.lm_head.weight.grad.abs().sum().item(), 0.)
        grad = model.lm_head.weight.grad.clone()
        model.zero_grad(set_to_none=True)
        expected.backward()
        torch.testing.assert_close(grad, model.lm_head.weight.grad)
        kl_only = grpo.compute_grpo_policy_loss(chunked, old, chunked.detach(), torch.zeros(2), mask)
        self.assertEqual(kl_only.item(), 0.)


if __name__ == "__main__":
    unittest.main()
