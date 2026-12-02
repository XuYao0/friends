"""Sprint D1 portable scene, counterfactual reward, refresh, publication and checkpoint tests."""
from __future__ import annotations

from dataclasses import replace
from io import StringIO
from contextlib import nullcontext, redirect_stdout
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from memory_engine.prompts import EMOTIONS
from memory_engine.schema import COORDINATES, FastMemoryRecord, render_fast_markdown
from memory_engine.store import MemoryStore
from route2_grpo.evaluation import rewrite_bank as rb
from route2_grpo.models import scorer as sc
from route2_grpo.models import writer
from route2_grpo.models.recognizer import load_composite_store_snapshot
from route2_grpo.models.scorer import HAS_TORCH, HAS_PEFT, HAS_TRANSFORMERS
from route2_grpo.protocol.episode_manifest import file_hash, load_composite_store, read_json, write_json
from route2_grpo.retrieval.prefix_index import FrozenPrefixIndex, QuerySpec
from route2_grpo.rewards.source_checks import SourceSceneSpec
from route2_grpo.training import train_writer_drgrpo as train
from route2_grpo.training.export_dialog_scorer_data import DEFAULT_PROTOCOL_DIR, iter_jsonl, write_jsonl_atomic


def make_source():
    record = FastMemoryRecord("S01E01_sc01", 1, 1, 1, 1, 1, 1, 1, 1, 2, ["Ross"], [], ["ticket"],
                              "ongoing", "Ross offers his friend a spare concert ticket.",
                              ["Ross hopes they can attend together."])
    return SourceSceneSpec(**{k: getattr(record, k) for k in COORDINATES}, split="train",
        script_lines=[{"speaker": "Ross", "text": "Take my spare concert ticket."}],
        present_speakers=record.present, reference_record=record)


def fake_generation(texts):
    def generate(prompts):
        return [dict(text=texts[i % len(texts)], prompt_ids=[11, 12], sampled_ids=[20+i, 2])
                for i in range(len(prompts))]
    return generate


def distribution(gold_probability):
    return [math.log(gold_probability if e == "joy" else (1-gold_probability)/6) for e in EMOTIONS]


def mock_score(by_fold):
    scores = {}
    for fold, rows in by_fold.items():
        for r in rows:
            text = r["tool_output"] or ""
            prob = .7 if "excited" in text else .06 if "uncertain" in text else .2
            lp = distribution(prob)
            scores[r["sample_id"]] = dict(input_sha256=r["input_sha256"], log_probs=lp,
                                           pred_emotion=EMOTIONS[lp.index(max(lp))])
    return scores


class PortableWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.path = cls.root / "all_scenes_3552.jsonl"
        cls.base = load_composite_store()
        cls.info = writer.export_all_scenes_dataset(cls.path, store=cls.base)
        cls.specs = writer.load_scene_specs(cls.path, allow_skipped=True)

    def test_population_and_every_sft_prompt_byte(self):
        self.assertEqual(self.info["sha256"], file_hash(self.path))
        self.assertEqual(self.info["counts_by_split"], dict(train=2044, dev=263, test=684, unmapped=561))
        self.assertEqual(len(self.specs), 3552)
        self.assertEqual(sum(s.reference_record.skipped for s in self.specs.values()), 307)
        train_specs = writer.load_scene_specs(self.path, allowed_splits=["train"], assert_train_only=True)
        self.assertEqual(len(train_specs), 1892)
        with self.assertRaises(PermissionError):
            writer.load_scene_specs(self.path, assert_train_only=True)
        with self.assertRaises(PermissionError):
            writer.load_scene_specs(self.path, allowed_splits={"test"}, assert_train_only=True)
        rows = list(iter_jsonl(DEFAULT_PROTOCOL_DIR / "writer_sft" / "sft_writer_train_1892.jsonl"))
        self.assertEqual(set(train_specs), {row["record_id"] for row in rows})
        for row in rows:
            spec = train_specs[row["record_id"]]
            expected = json.dumps(row["messages"][:2], ensure_ascii=False).encode()
            self.assertEqual(json.dumps(writer.build_writer_generation_messages(spec), ensure_ascii=False).encode(),
                             expected, spec.record_id)
        keys = set(COORDINATES) | {"split", "skipped_in_016", "script_lines", "present_speakers",
                                   "messages", "reference_record"}
        self.assertTrue(all(set(row) == keys and all(set(line) == {"speaker", "text"} for line in row["script_lines"])
                            for row in iter_jsonl(self.path)))

    def test_atomic_unseen_test_snapshot_and_failed_gate(self):
        candidates = rb.target_sources(self.specs, "unseen_test", True)
        self.assertEqual(len(candidates), 627)
        self.assertEqual(len(rb.target_sources(self.specs, "full", True)), 3245)
        text = lambda s: render_fast_markdown(replace(s.reference_record, keywords=["new anchor"], mentioned=[]))
        # Select a real source whose facts pass the source-side checks.
        target = next(s for s in candidates if not rb.checked_rewrite(text(s), s, freeze_skip=True,
                                                                      freeze_keywords=False).hard_failed)
        bad = next(s for s in candidates if s != target)
        selected = {s.record_id: s for s in [target, bad, *[s for s in self.specs.values() if s.split != "test"]]}
        snapshot, report = self.root / "composite_memory_new.json", self.root / "rewrite_report.json"
        result = rb.rewrite_bank(self.base, selected, fake_generation([text(target), "junk"]),
            scope="unseen_test", out_snapshot=snapshot, out_report=report, min_pass_rate=.5)
        self.assertEqual(result["sha256"], file_hash(snapshot))
        self.assertEqual(result, read_json(report))
        self.assertEqual((result["target_count"], result["fact_pass_rate"], result["parse_pass_rate"]), (2, .5, .5))
        self.assertEqual(result["hard_fail_reasons"], {"parse_error": 1})
        restored = load_composite_store_snapshot(snapshot)
        self.assertEqual(restored._fast[target.record_id].keywords, ["new anchor"])
        for rid, original in self.base._fast.items():
            if rid != target.record_id:
                self.assertEqual(original, restored._fast[rid])
        self.assertEqual(restored.character_cards, self.base.character_cards)
        before = file_hash(snapshot)
        with self.assertRaisesRegex(ValueError, "pass rate"):
            rb.rewrite_bank(self.base, selected, fake_generation(["junk"]), scope="unseen_test",
                            out_snapshot=snapshot, out_report=report, min_pass_rate=.95)
        self.assertFalse(read_json(report)["published"])
        self.assertEqual(file_hash(snapshot), before)

    def test_prebuilt_w0_bank_provenance(self):
        base = self.root / "base.json"
        rb.write_bank_snapshot(base, self.base)
        args = SimpleNamespace(scenes=self.path, base_snapshot=base, freeze_skip=True, freeze_keywords=False,
                               initial_bank=self.root / "W_0.json", initial_rewrite_report=self.root / "W_0-report.json")
        specs = {rid: s for rid, s in self.specs.items() if s.split == "train" and not s.reference_record.skipped}
        def generate(prompts):
            result = []
            for prompt in prompts:
                rid = prompt[1]["content"].splitlines()[0].removeprefix("Scene: ")
                result.append({"text": render_fast_markdown(specs[rid].reference_record)})
            return result
        rb.rewrite_bank(self.base, specs, generate, scope="train_only", min_pass_rate=0,
                        out_snapshot=args.initial_bank, out_report=args.initial_rewrite_report,
                        provenance=dict(writer_adapter_sha256="W0", scenes_sha256=file_hash(self.path),
                                        base_sha256=file_hash(base)))
        bank, report = train._load_initial_bank(args, specs, self.base, dict(adapter_sha256="W0"))
        self.assertEqual(report["target_count"], 1892)
        self.assertEqual(bank._fast, self.base._fast)
        with self.assertRaisesRegex(ValueError, "W_0 rewrite report"):
            train._load_initial_bank(args, specs, self.base, dict(adapter_sha256="another-checkpoint"))

    def test_skip_and_keyword_freezes(self):
        source = make_source()
        original = source.reference_record
        skipped = next(s for s in self.specs.values() if s.reference_record.skipped)
        specs = {s.record_id: s for s in [source, skipped]}
        base = MemoryStore()
        for s in specs.values():
            base.save_fast_record(s.reference_record)
        md = render_fast_markdown(replace(original, keywords=["concert"], status="resolved"))
        result, report = rb.apply_rewrites_to_store(base, specs, dict.fromkeys(specs, md),
                                                     scope="full", freeze_keywords=True)
        self.assertEqual(report["target_count"], 1)
        self.assertEqual(report["keywords_changed"], 0)
        self.assertEqual(result._fast[source.record_id], replace(original, status="resolved"))
        self.assertEqual(result._fast[skipped.record_id], skipped.reference_record)
        result, report = rb.apply_rewrites_to_store(base, specs, {source.record_id: "SKIP"}, scope="full",
                                                     freeze_skip=False, freeze_keywords=True)
        self.assertEqual(report["skip_changes"], 1)
        self.assertEqual(report["hard_fail_reasons"], {"missing_generation": 1})
        self.assertEqual(result._fast[source.record_id].keywords, original.keywords)


class OnlineWriterTests(unittest.TestCase):
    def setUp(self):
        self.spec = make_source()
        self.rid = self.spec.record_id
        self.specs = {self.rid: self.spec}
        store = MemoryStore()
        store.save_fast_record(self.spec.reference_record)
        q = QuerySpec("recalled", 1, 2, 1, "S02E01", 9, 20, [], {"speaker": "Ross", "text": "Great!"},
                      True, {"keywords": ["ticket"], "people": ["Ross"]}, "joy")
        self.index = FrozenPrefixIndex.build(store, [q, replace(q, sample_id="direct", fold=0, searched=False,
                                                                query=None, gold_emotion="neutral")])
        self.base = train._score_baseline(self.index, mock_score)
        self.good, self.bad = [render_fast_markdown(replace(self.spec.reference_record,
            what_happened=f"Ross feels {word} about the concert ticket.")) for word in ("excited", "uncertain")]
        self.gen = fake_generation([self.good, self.good, self.bad, "invalid"])
        self.dialog = {sid: dict(log_probs=distribution(.5)) for sid in self.base}

    def test_exact_batched_ids_with_eos_padding_and_length_stop(self):
        # The first sequence has the same token for EOS and padding. The second
        # hits the output limit. Neither decoded completion can be used to infer its IDs.
        tokenizer = MagicMock(pad_token_id=2)
        ids, mask = MagicMock(), MagicMock()
        ids.shape = (2, 3)
        ids.tolist.return_value = [[2, 15, 16], [14, 17, 18]]
        mask.tolist.return_value = [[0, 1, 1], [1, 1, 1]]
        tokenizer.return_value = SimpleNamespace(input_ids=ids, attention_mask=mask, to=lambda device: {})
        tokenizer.decode.return_value = "same visible text"
        model = MagicMock(device="fake")
        model.generation_config.eos_token_id = [2, 3]
        model.generate.return_value.__getitem__.return_value.tolist.return_value = [[5, 3, 2], [6, 7, 8]]
        deps = dict(torch=SimpleNamespace(inference_mode=nullcontext),
                    transformers=SimpleNamespace(GenerationConfig=SimpleNamespace))
        with patch.dict(sys.modules, deps):
            generate = writer.make_writer_generator(model, tokenizer, max_new_tokens=3, max_seq_len=6)
            rows = generate([[{"role": "user", "content": "short"}], [{"role": "user", "content": "long"}]])
        self.assertEqual([r["prompt_ids"] for r in rows], [[15, 16], [14, 17, 18]])
        self.assertEqual([r["sampled_ids"] for r in rows], [[5, 3], [6, 7, 8]])
        self.assertEqual([c.args[0] for c in tokenizer.decode.call_args_list], [[5], [6, 7, 8]])
        tokenizer.encode.assert_not_called()
        self.assertEqual(tokenizer.padding_side, "left")
        config = model.generate.call_args.kwargs["generation_config"]
        self.assertEqual((config.do_sample, config.temperature, config.top_p, config.top_k), (True, 1., 1., 0))

    def test_checkpoint_publish_resume_and_log_recovery(self):
        def save_adapter(directory, **kwargs):
            self.assertEqual(kwargs["selected_adapters"], ["policy"])
            path = directory / "policy"
            path.mkdir()
            (path / "adapter_model.safetensors").write_bytes(b"mock adapter")
            write_json(path / "adapter_config.json", {})
        model = SimpleNamespace(save_pretrained=save_adapter)
        def save_state(state, path):
            self.assertEqual(state, dict(cpu_rng=1, cuda_rng=2, optimizer={"step": 1}))
            write_json(path, state)
        deps = SimpleNamespace(get_rng_state=lambda: 1, cuda=SimpleNamespace(get_rng_state=lambda: 2),
                               save=save_state)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"torch": deps}):
            out = Path(tmp)
            log = out / "writer_grpo_rollout_log.jsonl"
            args = SimpleNamespace(out_dir=out, zip_checkpoints=True)
            rows = [dict(completed_groups=1, record_id=self.rid)]
            train._save_checkpoint(args, model, SimpleNamespace(state_dict=lambda: {"step": 1}), None,
                                   self.index, rows, {"task": "writer"}, "signature", {"window_groups": 1},
                                   log, final=False)
            path = out / "groups_000000001"
            self.assertTrue(path.with_suffix(".zip").is_file())
            self.assertEqual(read_json(path / "sft_meta.json")["stage"], "grpo")
            self.assertEqual(read_json(path / "progress.json")["bank_sha256"], file_hash(path / "background_bank.json"))
            write_jsonl_atomic(log, [*rows, dict(completed_groups=2)])
            self.assertEqual(train._restore_history(path, log, "signature", 3), (1, rows))
            self.assertEqual(list(iter_jsonl(log)), rows)
            (path / "training.pt").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Optimizer/RNG"):
                train._restore_history(path, log, "signature", 3)

    def test_sparse_fold_hash_dedup_reward_and_offline_exports(self):
        spy = Mock(side_effect=mock_score)
        group = train.run_writer_group_step(self.spec, self.index, self.base, self.gen, spy, lambda_fact=0)
        by_fold, = spy.call_args.args
        self.assertEqual(set(by_fold), {1})
        self.assertEqual([r["query_sample_id"] for r in by_fold[1]], ["recalled", "recalled"])
        self.assertEqual(len(set(r["input_sha256"] for r in by_fold[1])), 2)
        self.assertEqual(spy.call_count, 1)
        self.assertFalse(group["skip_update"])
        self.assertEqual(group["scored_inputs"], 2)
        c = group["candidates"]
        self.assertAlmostEqual(c[0]["reward"], math.log(.7/.2))
        self.assertAlmostEqual(c[2]["reward"], math.log(.06/.2))
        self.assertAlmostEqual(c[3]["reward"], c[2]["reward"]-1)
        avg = sum(x["reward"] for x in c)/4
        for x in c:
            self.assertAlmostEqual(x["advantage"], x["reward"]-avg)
        spy.reset_mock()
        skipped = train.run_writer_group_step(self.spec, self.index, self.base, fake_generation(["junk"]), spy)
        spy.assert_not_called()
        self.assertTrue(skipped["skip_update"])
        self.assertEqual([x["advantage"] for x in skipped["candidates"]], [0.]*4)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            log = out / "writer_grpo_rollout_log.jsonl"
            write_jsonl_atomic(log, [group, skipped])
            self.assertEqual(train.export_offline_m6_m7_from_rollouts(log, out), {"m6_count": 1, "m7_count": 1})
            m6, = iter_jsonl(out / "m6_best_of_k_sft.jsonl")
            pair, = iter_jsonl(out / "m7_dpo_pairs.jsonl")
            self.assertEqual(m6["messages"], [*group["messages"], {"role": "assistant", "content": self.good}])
            self.assertEqual(pair["prompt"], group["messages"])
            self.assertEqual(pair["chosen"], m6["messages"][-1:])
            self.assertEqual(pair["rejected"], [{"role": "assistant", "content": self.bad}])
            self.assertAlmostEqual(pair["reward_margin"], math.log(.7/.06))
            self.assertEqual(train.export_offline_m6_m7_from_rollouts(log, out, min_reward_margin=10)["m7_count"], 0)

    def test_ablation_rewards_and_curriculum_boundaries(self):
        for mode, target, expected in [("old_hits_only", None, math.log(.7/.2)), ("single_target", "direct", 0.),
                                      ("binary_01", None, 0.)]:
            group = train.run_writer_group_step(self.spec, self.index, self.base, self.gen, mock_score,
                reward_scope=mode, target_sample_id=target, lambda_fact=0., freeze_keywords=True)
            self.assertAlmostEqual(group["candidates"][0]["reward"], expected)
        for split in ["dev", "test", "unmapped"]:
            with self.assertRaises(PermissionError):
                train.run_writer_group_step(replace(self.spec, split=split), self.index, self.base, None, None)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "curriculum.json"
            write_json(path, {"a": [self.rid, "test"], "b": [self.rid]})
            with self.assertRaises(PermissionError):
                train.load_curriculum(path, "a", self.specs, freeze_skip=True)
            skipped = replace(self.spec, reference_record=replace(self.spec.reference_record, skipped=True))
            with self.assertRaises(PermissionError):
                train.load_curriculum(path, "b", {self.rid: skipped}, freeze_skip=True)
            self.assertEqual(train.load_curriculum(path, "b", {self.rid: skipped}, freeze_skip=False), [self.rid])

    def test_refresh_schedule_and_guardrail_measurements(self):
        args = SimpleNamespace(batch_size=2, freeze_keywords=False, freeze_skip=True, lambda_fact=0.,
            reward_scope="full_bank_sparse", target_sample_id=None, membership_churn_weight=.5,
            refresh_every=2, save_every=1)
        initial = train.evaluate_writer_guardrails(self.base, self.dialog, [], fact_pass_rate=1.)
        for interval, expected in [(2, [False, True, False]), (0, [False, False, False])]:
            args.refresh_every = interval
            checks = []
            baseline_fn = Mock(side_effect=lambda index: train._score_baseline(index, mock_score))
            def save(index, history, report, final):
                installed = index.records[self.rid] != self.spec.reference_record
                checks.append((report["refreshed_training_bank"], installed, final))
            with redirect_stdout(StringIO()):
                train._run_groups([self.rid]*3, self.specs, self.index, self.base, self.dialog, initial, [], args,
                                  self.gen, fake_generation([self.good]), mock_score, baseline_fn, Mock(), save)
            self.assertEqual([r[0] for r in checks], expected)
            self.assertEqual([r[1] for r in checks], [False, bool(interval), bool(interval)])
            self.assertEqual([r[2] for r in checks], [False, False, True])
            self.assertEqual(baseline_fn.call_count, 3)
        bank, base, _ = train.refresh_writer_bank(self.index, self.specs, fake_generation([self.good]),
                                                  lambda idx: train._score_baseline(idx, mock_score))
        again, base2, report = train.refresh_writer_bank(bank, self.specs, fake_generation(["junk"]),
                                                        lambda idx: train._score_baseline(idx, mock_score))
        self.assertEqual(report["hard_failed"], 1)
        self.assertEqual(again.records[self.rid], bank.records[self.rid])
        self.assertEqual(base, base2)
        self.assertNotEqual(base, self.base)

    def test_guardrail_alert_thresholds_and_consecutive_windows(self):
        valid = dict(hard_failed=False, s_cf_non_neutral=-2., s_cf_neutral=.3)
        window = [dict(candidates=[valid]*18 + [dict(hard_failed=True)]*2)]
        one = train.evaluate_writer_guardrails(self.dialog, self.dialog, window, initial_kl=.3,
                                               initial_fact_pass_rate=.99, fact_pass_rate=.95)
        self.assertEqual(one["mean_kl_mem_dialog"], 0.)
        for alert in ("kl_collapse_alert", "hard_fail_alert", "fact_drop_alert"):
            self.assertTrue(one[alert])
        self.assertFalse(one["non_neutral_regression_alert"])
        two = train.evaluate_writer_guardrails(self.dialog, self.dialog, window, previous_report=one)
        self.assertTrue(two["non_neutral_regression_alert"])
        self.assertAlmostEqual(two["mean_s_cf_non_neutral"], -2.)
        self.assertAlmostEqual(two["mean_s_cf_neutral"], .3)
        threshold = train.evaluate_writer_guardrails(self.base, self.dialog, [dict(candidates=
            [valid]*19 + [dict(hard_failed=True)])], initial_fact_pass_rate=1., fact_pass_rate=.98)
        self.assertEqual(threshold["hard_fail_rate"], .05)
        self.assertFalse(threshold["hard_fail_alert"])
        self.assertFalse(threshold["fact_drop_alert"])
        self.assertFalse(threshold["kl_collapse_alert"])


@unittest.skipUnless(HAS_TORCH and HAS_PEFT and HAS_TRANSFORMERS, "Requires torch, PEFT and transformers")
class SharedScorerTests(unittest.TestCase):
    def test_policy_update_masks_reference_isolation_and_final_reload(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            base, adapter = out / "tiny", out / "W_0"
            torch.manual_seed(42)
            tiny = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64))
            tiny.save_pretrained(base)
            sft = get_peft_model(tiny, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                                                 target_modules=["q_proj", "v_proj"]))
            sft.save_pretrained(adapter, save_embedding_layers=False)
            model = train.load_policy_and_ref_peft(base, adapter, adapter)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            ref = {k: p.detach().clone() for k, p in model.named_parameters() if ".sft_ref." in k}
            weights = {k: p.detach().clone() for k, p in model.named_parameters() if ".policy." in k}
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.03)
            group = dict(completed_groups=1, skip_update=False, candidates=[
                dict(prompt_ids=[6, 5], sampled_ids=[11, 2], advantage=1.),
                dict(prompt_ids=[6, 5], sampled_ids=[9, 8, 2], advantage=-1.)])
            with patch.object(train, "compute_sequence_token_logprobs", wraps=train.compute_sequence_token_logprobs) as lp:
                train.update_writer_policy(model, optimizer, group)
            self.assertEqual(lp.call_count, 6)
            for i, call in enumerate(lp.call_args_list):
                c = group["candidates"][i % 2]
                self.assertEqual(call.kwargs["labels"].tolist()[0], [-100, -100] + c["sampled_ids"])
                self.assertEqual(call.kwargs["input_ids"].tolist()[0], c["prompt_ids"] + c["sampled_ids"])
            named = dict(model.named_parameters())
            self.assertTrue(ref and all(torch.equal(t, named[k]) and not named[k].requires_grad for k, t in ref.items()))
            self.assertTrue(weights and any(not torch.equal(t, named[k]) for k, t in weights.items()))
            tokenizer = lambda *args, **kwargs: SimpleNamespace(input_ids=torch.tensor([[6, 5, 11]]))
            with patch.object(torch.cuda, "get_rng_state", return_value=torch.get_rng_state()):
                train._save_checkpoint(SimpleNamespace(out_dir=out, zip_checkpoints=False), model, optimizer,
                    tokenizer, SimpleNamespace(store=MemoryStore()), [group], {"task": "writer"}, "sig", {},
                    out / "journal.jsonl", final=True)
            self.assertEqual(read_json(out / "groups_000000001/sft_meta.json")["reload_max_abs_diff"], 0.)
            self.assertFalse(model.get_base_model().is_gradient_checkpointing)

    def test_three_fold_shared_scorer_matches_separate_scorers(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2Model
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "tiny-base"
            torch.manual_seed(42)
            config = Qwen2Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024)
            Qwen2Model(config).save_pretrained(base)
            engine = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "Ross": 2, "ticket": 3}, unk_token="[UNK]"))
            engine.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine, pad_token="[PAD]", unk_token="[UNK]")
            tokenizer.save_pretrained(base)
            for fold in range(3):
                model, _, _ = sc.build_lora_scorer(base, lora_config=sc.ScorerLoRAConfig(r=2, alpha=4),
                                                   gradient_checkpointing=False, attn_implementation="sdpa")
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if "lora_B" in name:
                            param.normal_(0, .2)
                model.save_checkpoint(root / f"checkpoint_fold{fold}", fold=fold, protocol_sha256="protocol",
                                      mode="memory", base_model_name_or_path=str(base))
                del model
            groups, expected = {}, {}
            for fold in range(3):
                model, tokenizer, _ = sc.load_lora_scorer(root / f"checkpoint_fold{fold}", base,
                    expected_fold=fold, expected_protocol_sha256="protocol", attn_implementation="sdpa")
                row = dict(sample_id=f"q{fold}", local_dialogue=[], target={"speaker": "Ross", "text": "A ticket"},
                           tool_output="concert ticket")
                groups[fold] = [row]
                view = sc.render_scorer_input([], row["target"], tool_output=row["tool_output"], view="with_memory",
                                              tokenizer=tokenizer)
                ids = tokenizer([view.text], padding=True, add_special_tokens=False, return_tensors="pt")
                with torch.inference_mode():
                    lp = model(input_ids=ids.input_ids, attention_mask=ids.attention_mask)["log_probs"][0].tolist()
                expected[row["sample_id"]] = dict(input_sha256=view.input_sha256, log_probs=lp,
                                                  pred_emotion=EMOTIONS[lp.index(max(lp))])
                del model
            with patch.object(sc, "_load_hf_backbone", wraps=sc._load_hf_backbone) as load:
                shared = train.ThreeFoldSharedScorer.from_checkpoint_dir(root, base, expected_protocol_sha256="protocol",
                                                                        device="cpu", offload_to_cpu=True)
                for order in ([0, 1, 2], [2, 0, 1]):
                    self.assertEqual(shared.score_by_fold({f: groups[f] for f in order}), expected)
                    self.assertFalse(any(p.requires_grad for p in shared.model.parameters()))
                self.assertEqual(load.call_count, 1)


if __name__ == "__main__":
    unittest.main()
