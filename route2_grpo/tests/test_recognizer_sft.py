"""Step 4b-1 tests. All generated files live in temporary directories."""
from __future__ import annotations

from dataclasses import asdict, replace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_engine.prompts import EMOTIONS, EMOTION_CRITERIA, format_retrieval_tool_output
from memory_engine.retriever import RetrievalResult, RetrievedFastRecord, parse_search_query, retrieve
from route2_grpo.models import recognizer as rec, scorer
from route2_grpo.protocol.episode_manifest import FAST_016_DIR, load_composite_store, read_json, write_json
from route2_grpo.training import export_recognizer_bundle as bundle, infer_recognizer_oof as infer
from route2_grpo.training import train_recognizer_sft as train, train_scorer
from route2_grpo.training.export_dialog_scorer_data import DEFAULT_PROTOCOL_DIR, iter_jsonl

THINK = '<think>She says "really?"\nLook at the earlier exchange.</think>'
QUERY = {"people": ["Alex"], "keywords": ["wedding"]}
CALL = '<tool_call>\n' + json.dumps(dict(name="search_memory", arguments=QUERY)) + '\n</tool_call>'
ANSWER = THINK + '\n<answer>joy</answer>'
DATA = DEFAULT_PROTOCOL_DIR if DEFAULT_PROTOCOL_DIR.is_dir() else Path.cwd()
WRITER_DATA = DATA / ("writer_sft" if DATA == DEFAULT_PROTOCOL_DIR else "") / bundle.WRITER


class QwenMock:
    """Character IDs make every supervised boundary observable without a vocabulary."""
    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
        assert not tokenize
        turns = []
        for msg in messages:
            role, content = msg["role"], msg["content"]
            if role == "system" and tools:
                content += "\n<tools>" + json.dumps(tools) + "</tools>\n<tool_call>example</tool_call>"
            if role == "tool":
                role, content = "user", "<tool_response>\n" + content + "\n</tool_response>"
            if msg.get("tool_calls"):
                call = msg["tool_calls"][0]["function"]
                content += "\n<tool_call>\n" + json.dumps(call) + "\n</tool_call>"
            turns.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            turns.append("<|im_start|>assistant\n")
        return "".join(turns)

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class TestRecognizer(unittest.TestCase):
    def test_024_conversion(self):
        examples = {}
        for row in iter_jsonl(DATA / bundle.RECOGNIZER):
            examples.setdefault(row["searched"], row)
            if len(examples) == 2:
                break
        self.assertEqual(set(examples), {True, False})
        for searched, row in examples.items():
            messages = rec.convert_024_row_to_recognizer_messages(row)
            self.assertTrue(rec.RECOGNIZER_THINK_SYSTEM_PROMPT.isascii())
            for definition in EMOTION_CRITERIA.values():
                self.assertIn(definition, messages[0]["content"])
            self.assertEqual(messages[1], row["messages"][1])
            self.assertIn(row["gold_emotion"], EMOTIONS)
            self.assertEqual(messages[-1]["content"],
                             f"<think>\n{row['final_reason']}\n</think>\n<answer>{row['gold_emotion']}</answer>")
            r1 = rec.build_round1_inference_messages(**json.loads(messages[1]["content"]))
            self.assertEqual(r1, messages[:2])
            if searched:
                self.assertEqual(messages[2]["content"], f"<think>\n{row['search_reason']}\n</think>")
                self.assertEqual(messages[3]["content"], row["messages"][3]["content"])
                call = messages[2]["tool_calls"][0]["function"]
                self.assertIsInstance(call["arguments"], dict)
                self.assertEqual(call["arguments"], json.loads(row["messages"][2]["tool_calls"][0]["function"]["arguments"]))
                render = QwenMock().apply_chat_template(messages, tools=None, tokenize=False, add_generation_prompt=False)
                self.assertEqual(json.loads(re.search(r"<tool_call>(.*?)</tool_call>", render, re.S)[1]), call)
                self.assertEqual(rec.build_round2_inference_messages(**json.loads(messages[1]["content"]),
                                 r1_assistant_content=messages[2]["content"], query_dict=call["arguments"],
                                 tool_output=messages[3]["content"]), messages[:-1])
        writer = next(iter_jsonl(WRITER_DATA))
        self.assertEqual(rec.convert_writer_row_to_messages(writer), writer["messages"])
        with self.assertRaises(ValueError):
            rec.convert_writer_row_to_messages({"messages": writer["messages"][1:]})

    def test_exact_masks_both_rounds_and_writer(self):
        turn = dict(speaker="P", text="line\x85 and literal <answer>fear</answer>")
        one = rec.build_round1_inference_messages([], turn)
        two = rec.build_round2_inference_messages([], turn, THINK + "\n" + CALL, QUERY, "evidence")
        for prefix, tools, reply in ((one, rec.QWEN_SEARCH_MEMORY_TOOLS, ANSWER),
                                     (two, rec.QWEN_SEARCH_MEMORY_TOOLS, ANSWER),
                                     ([dict(role="system", content="Write a scene."), one[1]],
                                      None, "# Scene memory\na writer answer")):
            msg = prefix + [{"role": "assistant", "content": reply}]
            tok = QwenMock()
            item = rec.build_sft_token_labels(tok, msg, tools=tools)
            text = item["rendered_text"]
            mask = [-100] * len(text)
            for m in re.finditer(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>\n)", text, re.S):
                mask[m.start(1):m.end(1)] = tok.encode(m[1])
            self.assertEqual(item["labels"], mask)
            self.assertEqual(item["supervised_tokens"], sum(x != -100 for x in mask))
            self.assertEqual(item["attention_mask"], [1] * len(text))
            train.audit_mask(tok, item, msg)
            with self.assertRaisesRegex(ValueError, "truncation"):
                rec.build_sft_token_labels(tok, msg, tools=tools, max_seq_len=len(text)-1)
            shorter = rec.build_sft_token_labels(tok, msg, tools=tools, max_seq_len=len(text)-1,
                                                 strict_no_truncation=False)
            self.assertEqual(shorter["labels"], mask[1:])
            with self.assertRaisesRegex(ValueError, "discard assistant"):
                rec.build_sft_token_labels(tok, msg, tools=tools, max_seq_len=2, strict_no_truncation=False)

    def test_token_boundary_and_double_encoding_fail_closed(self):
        class Unstable(QwenMock):
            def encode(self, text, **kwargs):
                ids = super().encode(text)
                if text.endswith("<|im_start|>assistant\n"):
                    ids[-1] = 42
                return ids
        msg = rec.build_round2_inference_messages([], dict(speaker="A", text="B"), THINK, QUERY, "result")
        msg.append(dict(role="assistant", content=ANSWER))
        with self.assertRaisesRegex(ValueError, "prefix token"):
            rec.build_sft_token_labels(Unstable(), msg, tools=rec.QWEN_SEARCH_MEMORY_TOOLS)
        class DoubleEncoded(QwenMock):
            def apply_chat_template(self, *args, **kwargs):
                return super().apply_chat_template(*args, **kwargs).replace(json.dumps(QUERY), json.dumps(json.dumps(QUERY)))
        with self.assertRaisesRegex(ValueError, "double-encoded"):
            rec.build_sft_token_labels(DoubleEncoded(), msg, tools=rec.QWEN_SEARCH_MEMORY_TOOLS)

    def test_parser(self):
        search = rec.parse_round1_output(THINK + "\n" + CALL)
        self.assertEqual((search["action"], search["query"], search["strict_format_ok"]), ("search_memory", QUERY, True))
        for call in (CALL.replace("search_memory", "wrong"), CALL.replace('"Alex"', '""').replace('"wedding"', '" "'),
                     CALL + CALL, CALL + "<answer>joy</answer>", "<tool_call>{",
                     CALL.replace(json.dumps(QUERY), json.dumps(json.dumps(QUERY)))):
            result = rec.parse_round1_output(THINK + "\n" + call)
            self.assertEqual(result["action"], "invalid")
            self.assertTrue(result["error"])
        for parse in (rec.parse_round1_output, rec.parse_round2_output):
            self.assertTrue(parse(ANSWER)["strict_format_ok"])
            self.assertEqual(parse(THINK.replace("Look", "<answer>fear</answer> Look") + "<answer>joy</answer>")["emotion"], "joy")
            for fallback in ('{"emotion":"joy"}', "output\njoy", "<answer>joy</answer>"):
                self.assertEqual(parse(fallback)["emotion"], "joy")
                self.assertFalse(parse(fallback)["strict_format_ok"])
            for invalid in (THINK, "yikes", "<answer>calm</answer>", "<answer>joy</answer><answer>fear</answer>"):
                self.assertIsNone(parse(invalid)["emotion"])

    def test_fold_isolation(self):
        path = DATA / bundle.RECOGNIZER
        vault = train.StandaloneGoldVault.load(DATA / bundle.VAULT)
        for f, count in enumerate((1925, 1893, 1934)):
            with patch.object(vault, "get_gold", wraps=vault.get_gold) as spy:
                rows = train.select_training_rows(iter_jsonl(path), "recognizer", f, vault)
                self.assertEqual(len(rows), count)
                for call in spy.call_args_list:
                    self.assertEqual(call.kwargs, {"exclude_fold": f})
                    self.assertNotEqual(vault.fold_of(call.args[0]), f)
        row = next(iter_jsonl(path))
        with self.assertRaisesRegex(ValueError, "fold mismatch"):
            train.select_training_rows([{**row, "fold": (row["fold"] + 1) % 3}], "recognizer", 0, vault)

    def test_writer_reference_is_independent_and_readonly(self):
        with TemporaryDirectory() as tmp:
            source, ref = Path(tmp) / "W_0", Path(tmp) / "writer_sft_ref"
            source.mkdir()
            path = source / "adapter_model.safetensors"
            path.write_bytes(b"adapter")
            train.copy_readonly_reference(source, ref)
            copied = ref / path.name
            self.assertEqual(copied.read_bytes(), b"adapter")
            self.assertFalse(ref.stat().st_mode & 0o222)
            self.assertFalse(copied.stat().st_mode & 0o222)
            path.write_bytes(b"changed")
            self.assertEqual(copied.read_bytes(), b"adapter")

    @unittest.skipUnless(scorer.HAS_TORCH, "PyTorch is optional")
    def test_torch_padding_and_assistant_loss(self):
        import torch
        items = [dict(total_tokens=3, input_ids=[1, 2, 3], attention_mask=[1, 1, 1], labels=[-100, 2, 3]),
                 dict(total_tokens=2, input_ids=[4, 5], attention_mask=[1, 1], labels=[-100, 5])]
        batch = train.collate(items, 0, "cpu")
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1], [1, 1, 0]])
        self.assertEqual(batch["labels"].tolist(), [[-100, 2, 3], [-100, 5, -100]])
        logits = torch.randn(2, 2, 8, requires_grad=True)
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch["labels"][:, 1:].flatten()).backward()
        self.assertEqual(logits.grad[1, 1].abs().sum().item(), 0.)

    @unittest.skipUnless(scorer.HAS_TORCH and scorer.HAS_PEFT and scorer.HAS_TRANSFORMERS,
                         "Torch, PEFT and Transformers are optional")
    def test_tiny_qwen_lora_training_and_reload(self):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        with TemporaryDirectory() as tmp:
            base, adapter = Path(tmp) / "base", Path(tmp) / "adapter"
            config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                 max_position_embeddings=64)
            Qwen2ForCausalLM(config).save_pretrained(base)
            model = get_peft_model(Qwen2ForCausalLM.from_pretrained(base), LoraConfig(
                task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=list(train.DEFAULT_LORA_TARGET_MODULES)))
            ids = torch.tensor([[1, 2, 3, 4]])
            model(input_ids=ids, labels=torch.tensor([[-100, -100, 3, 4]])).loss.backward()
            torch.optim.AdamW(p for p in model.parameters() if p.requires_grad).step()
            expected = train._validation_logits(model, ids)
            model.save_pretrained(adapter)
            restored = PeftModel.from_pretrained(Qwen2ForCausalLM.from_pretrained(base), adapter)
            self.assertTrue(torch.equal(expected, train._validation_logits(restored, ids)))


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        if FAST_016_DIR.is_dir():
            path = Path(cls.temp.name) / "snapshot.json"
            cls.info = rec.export_composite_store_snapshot(path)
        else:
            path = DATA / bundle.SNAPSHOT
        cls.store = rec.load_composite_store_snapshot(path)

    @unittest.skipUnless(FAST_016_DIR.is_dir(), "Original 016/023 disk stores are local export inputs")
    def test_disk_snapshot_equivalence(self):
        original = load_composite_store()
        self.assertEqual((self.info["fast_records"], self.info["character_cards"]), (3552, 199))
        self.assertEqual(original.fast_records, self.store.fast_records)
        self.assertEqual(original.character_cards, self.store.character_cards)
        row = next(r for r in iter_jsonl(DEFAULT_PROTOCOL_DIR / "train_1to1_replayed_2876.jsonl")
                   if r["searched"] and r["recalled_card_ids"] and r["recalled_fast_records"])
        kwargs = dict(target_order=row["target_order"], current_scene_pk=row["scene_pk"], target_season=row["season"],
                      top_k=7, **{k: v for k, v in infer.RETRIEVAL.items() if k != "bm25_slots"})
        a, b = (retrieve(s, row["query"], **kwargs) for s in (original, self.store))
        self.assertEqual(json.dumps(asdict(a)).encode(), json.dumps(asdict(b)).encode())
        self.assertEqual(row["tool_output"], format_retrieval_tool_output(b, current_season=row["season"],
                                                                         current_episode=row["episode"]))
        record = b.fast_records[0].record
        replacement = replace(record, what_happened="A replacement.")
        with self.assertRaises(TypeError):
            self.store.save_fast_record(replacement)
        overlay = self.store.with_replaced_fast_record(record.record_id, replacement)
        self.assertIn(replacement, list(overlay.visible_fast_records(row["target_order"])))
        self.assertIn(record, list(self.store.visible_fast_records(row["target_order"])))

    def test_noncausal_hit_rejected(self):
        r = next(x for x in self.store.fast_records if not x.skipped)
        result = RetrievalResult(parse_search_query(QUERY), [], [RetrievedFastRecord(r, "bm25", 1., [], [])])
        row = dict(sample_id="fixture", target_order=r.end_order, scene_pk=r.end_scene_pk+1, season=3, episode=5)
        with patch.object(infer, "retrieve", return_value=result):
            with self.assertRaisesRegex(AssertionError, "Noncausal fast"):
                infer.replay(row, QUERY, self.store)
            with self.assertRaisesRegex(AssertionError, "Noncausal fast"):
                infer.replay({**row, "target_order": r.end_order+1, "scene_pk": r.end_scene_pk}, QUERY, self.store)
            result.fast_records = []
            result.character_cards = [self.store.character_cards[0]]
            with self.assertRaisesRegex(AssertionError, "Noncausal card"):
                infer.replay({**row, "season": result.character_cards[0].season_end}, QUERY, self.store)

    def test_three_fold_oof_resume_bootstrap_and_scorer(self):
        card = self.store.character_cards[0]
        record = next(r for r in self.store.fast_records if not r.skipped)
        query = {"people": [card.character], "keywords": record.keywords[:1] or ["friend"]}
        call = "<tool_call>" + json.dumps(dict(name="search_memory", arguments=query)) + "</tool_call>"
        # Interleave folds so merging by filenames would break the original order.
        rows = [dict(sample_id=str(i), fold=i % 3, season=9, episode=i % 3 + 1,
                     episode_group=f"S09E0{i % 3 + 1}", scene_pk=99999, target_order=99999,
                     local_dialogue=[], target={"speaker": "P", "text": f"line\x85{i}"},
                     gold_emotion="fear" if i == 4 else "joy", exp014_needs_long_history=i % 2 == 0,
                     protocol_sha256="fixture") for i in range(9)]
        results = []
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for fold in range(3):
                seen = []
                def generate(prompts):
                    raws = []
                    for messages in prompts:
                        user = json.loads(messages[1]["content"])
                        self.assertEqual(set(user), {"local_dialogue", "target"})
                        i = int(user["target"]["text"].partition("\x85")[2])
                        self.assertEqual(i % 3, fold)
                        if len(messages) == 2:
                            seen.append(i)
                            raws.append(THINK + call if i < 3 else ("bad" if i == 4 else ANSWER))
                        else:
                            self.assertEqual(messages[-1]["role"], "tool")
                            self.assertIn("[Character Card", messages[-1]["content"])
                            raws.append("bad" if i == 0 else ANSWER)
                    return raws
                kwargs = dict(batch_size=2, signature="fixture")
                if fold == 0:
                    def interrupted(prompts):
                        if len(seen) == 2 and len(prompts[0]) == 2:
                            raise InterruptedError("simulated interruption")
                        return generate(prompts)
                    with self.assertRaises(InterruptedError):
                        infer.run_fold(rows, fold, out, self.store, lambda: interrupted, **kwargs)
                got = infer.run_fold(rows, fold, out, self.store, lambda: generate, **kwargs)
                self.assertEqual(seen, [i for i in range(9) if i % 3 == fold])
                self.assertEqual(got, infer.run_fold(rows, fold, out, self.store, self.fail, **kwargs))
                results.extend(got)
            summary = infer.publish_oof(rows, results, out, iterations=100)
            self.assertEqual(summary["bootstrap"]["num_episode_groups"], 3)
            self.assertEqual(summary["bootstrap"]["num_iters"], 100)
            self.assertEqual(summary["overall"]["accuracy"], 7/9)
            self.assertEqual(summary["overall"]["r2_invalid"], 1)
            self.assertEqual(summary["overall"]["r1_invalid"], 1)
            self.assertEqual(summary["overall"]["search_rate"], 1/3)
            self.assertEqual(summary["overall"]["macro_f1"], (14 / 15) / 7)
            self.assertEqual(summary["slices"]["gold_non_neutral"]["count"], 9)
            path = out / "train_all_mem_from_sft_9.jsonl"
            parsed = train_scorer.load_scorer_dataset(path, mode="memory")
            report = read_json(out / "train_all_mem_from_sft_9_summary.json")
            self.assertEqual(report["dataset_sha256"], bundle.file_hash(path))
            for original, exported, normalized in zip(rows, iter_jsonl(path), parsed, strict=True):
                self.assertEqual({k: exported[k] for k in original}, original)
                self.assertTrue(set(infer.MEM_FIELDS).issubset(exported))
                for view in ("full", "no_fast", "dialog_only", "drop_one_fast"):
                    output = scorer.transform_memory_view(normalized["tool_output"], view, rng=random.Random(42))
                    text = scorer.render_scorer_input(normalized["local_dialogue"], normalized["target"],
                                                      tool_output=output, view="with_memory").text
                    self.assertIn("line\x85", text)
            with self.assertRaisesRegex(ValueError, "coverage"):
                infer.publish_oof(rows, results[:-1], out)
            with self.assertRaisesRegex(ValueError, "fold mismatch"):
                infer.infer_batch(rows, 1, self.store, self.fail)

    def test_full_population_cli_and_cpu_merge(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            if DATA == DEFAULT_PROTOCOL_DIR:
                inputs = root / "bundle"
                manifest = bundle.export_bundle(inputs)
            else:
                inputs = DATA
                manifest = read_json(inputs / "bundle_manifest.json")
            for name, entry in manifest["files"].items():
                self.assertEqual(bundle.file_hash(inputs / name), entry["sha256"])
            eval_rows = list(iter_jsonl(inputs / bundle.EVAL))
            if DATA == DEFAULT_PROTOCOL_DIR:
                for old, new in zip(iter_jsonl(bundle.DIALOG_DIR / bundle.DIALOG), eval_rows, strict=True):
                    self.assertEqual(new, {**old, "scene_pk": new["scene_pk"], "target_order": new["target_order"]})
            for f in range(3):
                path = root / f"checkpoint_fold{f}"
                path.mkdir()
                adapter = path / "adapter_model.safetensors"
                adapter.write_bytes(bytes([f]))
                config = path / "adapter_config.json"
                config.write_text("{}", encoding="utf-8")
                write_json(path / "sft_meta.json", dict(task="recognizer", fold=f, reload_max_abs_diff=0.,
                    data_sha256=bundle.FROZEN_SHA256[bundle.RECOGNIZER], vault_sha256=bundle.FROZEN_SHA256[bundle.VAULT],
                    template_version=rec.RECOGNIZER_TEMPLATE_VERSION, adapter_sha256=bundle.file_hash(adapter),
                    adapter_config_sha256=bundle.file_hash(config)))
            loaded = []
            def factory(model, checkpoint, max_len, max_new):
                loaded.append(checkpoint.name)
                first = True
                def generate(prompts):
                    nonlocal first
                    result = [ANSWER] * len(prompts)
                    if first:
                        result[0] = THINK + CALL
                        first = False
                    return result
                return generate
            out = root / "oof"
            args = ["--eval-data", str(inputs / bundle.EVAL), "--memory-snapshot", str(inputs / bundle.SNAPSHOT),
                    "--vault", str(inputs / bundle.VAULT), "--checkpoint-dir", str(root), "--out-dir", str(out)]
            with patch.object(infer, "HAS_TORCH", True), patch.object(infer, "make_generator", factory):
                infer.main(args + ["--limit", "32"])
                smoke = list(iter_jsonl(out / "smoke_32_all/oof_recognizer_sft_32.jsonl"))
                self.assertEqual(len(smoke), 32)
                self.assertEqual({r["fold"] for r in smoke}, {0, 1, 2})
                loaded.clear()
                infer.main(args + ["--batch-size", "256"])
            self.assertEqual(loaded, [f"checkpoint_fold{f}" for f in range(3)])
            path = out / "train_all_mem_from_sft_9638.jsonl"
            before = bundle.file_hash(path)
            with patch.object(infer, "make_generator", side_effect=AssertionError("CPU merge loaded a model")):
                infer.main(args + ["--merge-oof"])
            self.assertEqual(bundle.file_hash(path), before)
            summary = read_json(out / "oof_recognizer_sft_9638_summary.json")
            self.assertEqual(summary["bootstrap"]["num_iters"], 10000)
            self.assertEqual(summary["bootstrap"]["num_episode_groups"], 129)
            self.assertEqual(summary["overall"]["searched"], 3)
            self.assertEqual([s["count"] for s in summary["by_fold"].values()], [3224, 3183, 3231])
            scorer_rows = train_scorer.load_scorer_dataset(path, mode="memory")
            self.assertEqual([r["sample_id"] for r in scorer_rows], [r["sample_id"] for r in eval_rows])
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                infer.check_checkpoint(root / "checkpoint_fold0", 1, bundle.FROZEN_SHA256[bundle.VAULT])


if __name__ == "__main__":
    unittest.main()
