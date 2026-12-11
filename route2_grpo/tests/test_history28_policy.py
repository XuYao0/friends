"""CPU checks with random weights. No model or tokenizer downloads."""

import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from route2_grpo.history28.policy import action_logps, advantages, grpo_loss, head_logits


@unittest.skipUnless(find_spec("torch"), "requires torch")
class ObjectiveTests(unittest.TestCase):
    def test_group_population_std_and_ties(self):
        rewards = torch.tensor([[1, 3], [8, 8], [-3, -7]])
        expected = torch.tensor([[-1.0, 1.0], [0.0, 0.0], [1.0, -1.0]])
        torch.testing.assert_close(advantages(rewards), expected)
        torch.testing.assert_close(advantages(rewards[:, :1]), torch.zeros(3, 1))

    def test_loss_matches_token_means_and_freezes_rollout_reference_and_rewards(self):
        logps = torch.tensor([[-1., -1., -2.], [-2., -4., -7.]], requires_grad=True)
        old = torch.tensor([[-2., -1., -1.], [-1., -4., -7.]], requires_grad=True)
        ref = torch.tensor([[-2., -2., -2.], [-3., -4., -7.]], requires_grad=True)
        mask = torch.tensor([[True, True, True], [True, False, False]])
        adv = torch.tensor([2., -1.], requires_grad=True)
        loss = grpo_loss(logps, old, ref, mask, adv)
        # First row clips the high ratio. Negative advantage clips the low ratio.
        e = torch.tensor(1.).exp()
        first = (-2 * (1.2 + 1 + 1 / e) + .04 * (2 / e)) / 3
        second = .8 + .04 / e
        torch.testing.assert_close(loss, (first + second) / 2)
        loss.backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
        self.assertIsNone(adv.grad)
        self.assertTrue((logps.grad[~mask] == 0).all())
        self.assertGreater(logps.grad[mask].abs().sum().item(), 0)

    def test_empty_trajectory_and_extreme_log_ratios_are_finite(self):
        logps = torch.tensor([[-500., -1.], [float("nan"), -5.]], requires_grad=True)
        old = torch.tensor([[-500., -500.], [-1., float("-inf")]])
        ref = torch.tensor([[-1., -1.], [-1., float("inf")]])
        mask = torch.tensor([[True, True], [False, False]])
        adv = torch.tensor([-1., 1.])
        loss = grpo_loss(logps, old, ref, mask, adv)
        self.assertTrue(torch.isfinite(loss))
        single = grpo_loss(logps[:1], old[:1], ref[:1], mask[:1], adv[:1])
        torch.testing.assert_close(loss, single / 2)
        loss.backward()
        self.assertTrue(torch.isfinite(logps.grad).all())
        self.assertTrue((logps.grad[~mask] == 0).all())


@unittest.skipUnless(all(find_spec(m) for m in ("torch", "peft", "transformers")),
                     "requires torch, peft and transformers")
class QwenPolicyTests(unittest.TestCase):
    @staticmethod
    def tiny(lora=True):
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=41, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            sliding_window=None, pad_token_id=0,
        ))
        if lora:
            model = get_peft_model(model, LoraConfig(
                task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
            ))
        return model.eval()

    def test_sparse_scores_and_gradients_match_full_causal_forward(self):
        for lora in (False, True):
            with self.subTest(lora=lora):
                model = self.tiny(lora)
                ids = torch.randint(1, 41, (2, 100))
                ids[1, 72:] = 0
                attention = ids.ne(0).long()
                actions = torch.ones_like(ids, dtype=torch.bool)
                actions[:, 1:6] = False   # forced prefix
                actions[:, 21:31] = False  # tool reply
                valid = actions & attention.bool()
                valid[:, 0] = False
                sizes = []
                hook = model.get_output_embeddings().register_forward_pre_hook(
                    lambda module, args: sizes.append(args[0].shape[:-1].numel())
                )
                scored = action_logps(model, ids, attention, actions, temperature=.75)
                hook.remove()
                self.assertEqual(sum(sizes), valid.sum().item())
                self.assertLessEqual(max(sizes), 128)
                self.assertEqual(scored.dtype, torch.float32)
                logits = model(ids, attention_mask=attention, use_cache=False).logits[:, :-1]
                full = (logits.float() / .75).log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
                expected = torch.nn.functional.pad(full, (1, 0)).masked_fill(~valid, 0.)
                torch.testing.assert_close(scored, expected)
                params = [p for p in model.parameters() if p.requires_grad]
                actual_grad = torch.autograd.grad(scored.sum(), params)
                full_grad = torch.autograd.grad(expected.sum(), params)
                torch.testing.assert_close(actual_grad, full_grad, atol=2e-6, rtol=1e-5)
                self.assertTrue(any(g.abs().max() > 0 for g in actual_grad))

    def test_no_action_is_differentiable_zero(self):
        model = self.tiny()
        ids = torch.tensor([[7, 8, 0]])
        scores = action_logps(model, ids, ids.ne(0), torch.tensor([[True, False, True]]))
        torch.testing.assert_close(scores, torch.zeros(1, 3))
        scores.sum().backward()
        self.assertTrue(all(p.grad is None or (p.grad == 0).all() for p in model.parameters()))

    def test_last_nonpad_head_and_classifier_gradients(self):
        model = self.tiny()
        ids = torch.tensor([[8, 7, 1, 2], [3, 7, 0, 0]])
        head = torch.nn.Linear(16, 28)
        scores = head_logits(model, head, ids, ids.ne(0).long())
        outputs = model(ids, attention_mask=ids.ne(0).long(), output_hidden_states=True, use_cache=False)
        expected = head(outputs.hidden_states[-1][[0, 1], [3, 1]])
        torch.testing.assert_close(scores, expected)
        torch.nn.functional.cross_entropy(scores, torch.tensor([4, 21])).backward()
        self.assertGreater(head.weight.grad.abs().sum().item(), 0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
