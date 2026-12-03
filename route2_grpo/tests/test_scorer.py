"""Unit tests for Route 2 single-forward 7-class linear-head scorer and 3-fold OOF pipeline.

All pure-Python tests run on CPU-only hosts without torch/transformers/peft under
`python -W error`. Torch-dependent forward/head/checkpoint/optimizer tests are guarded
with `@unittest.skipUnless(HAS_TORCH, ...)` for one-command verification on GPU hosts.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import io
import json
import math
from pathlib import Path
import py_compile
import random
import re
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from memory_engine.prompts import EMOTIONS, EMOTION_CRITERIA
from route2_grpo.models import scorer as sc
from route2_grpo.protocol import episode_manifest as ep
from route2_grpo.training import export_dialog_scorer_data as exp_mod
from route2_grpo.training import train_scorer as tr

if sc.HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


class _WhitespaceMockTokenizer:
    """Deterministic lightweight tokenizer for pure-Python truncation tests."""

    _TOKEN_RE = re.compile(r"<\|[^|]+\|>|\w+|[^\w\s]", re.UNICODE)

    def __init__(self, *, chat_template: str | None = None, inject_think: bool = False) -> None:
        self.chat_template = chat_template
        self._inject_think = inject_think

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False and add_generation_prompt is True
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        parts.append("<|im_start|>assistant\n")
        if self._inject_think:
            parts.append("<think>\n")
        return "".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [idx for idx, _ in enumerate(self._TOKEN_RE.findall(text), start=1)]


def _extract_user_payload(rendered_text: str) -> dict:
    match = re.search(
        r"<\|im_start\|>user\n(.*?)<\|im_end\|>\n<\|im_start\|>assistant\n$",
        rendered_text,
        flags=re.S,
    )
    if match is None:
        raise AssertionError(f"Could not extract ChatML user block from: {rendered_text!r}")
    return json.loads(match.group(1))


def _make_oof_row(
    *,
    sample_id: str,
    fold: int,
    season: int,
    episode: int,
    episode_group_name: str,
    gold_emotion: str,
    logits: list[float],
    exp014_pos: bool,
    token_len: int = 256,
) -> dict:
    max_l = max(logits)
    exps = [math.exp(x - max_l) for x in logits]
    lse = max_l + math.log(sum(exps))
    log_probs = [x - lse for x in logits]
    pred_idx = max(range(len(EMOTIONS)), key=lambda i: logits[i])
    gold_idx = sc.EMOTION_TO_ID[gold_emotion]
    return {
        "sample_id": sample_id,
        "fold": fold,
        "season": season,
        "episode": episode,
        "episode_group": episode_group_name,
        "gold_emotion": gold_emotion,
        "pred_emotion": EMOTIONS[pred_idx],
        "logits": logits,
        "log_probs": log_probs,
        "gold_log_prob": log_probs[gold_idx],
        "input_sha256": sc.compute_input_sha256(f"dummy:{sample_id}"),
        "token_len": token_len,
        "exp014_needs_long_history": exp014_pos,
    }


class ScorerPurePythonTests(unittest.TestCase):
    def test_all_modules_compile_cleanly(self) -> None:
        route2_root = Path(__file__).resolve().parents[1]
        files = [
            route2_root / "models" / "__init__.py",
            route2_root / "models" / "scorer.py",
            route2_root / "training" / "__init__.py",
            route2_root / "training" / "export_dialog_scorer_data.py",
            route2_root / "training" / "train_scorer.py",
            route2_root / "tests" / "test_scorer.py",
        ]
        for path in files:
            self.assertTrue(path.is_file(), f"Missing expected module: {path}")
            py_compile.compile(str(path), doraise=True)

    def test_system_prompt_is_english_v2_no_cot_no_think_no_leak(self) -> None:
        prompt = sc.SCORER_SYSTEM_PROMPT
        self.assertIsNone(re.search(r"[\u4e00-\u9fff]", prompt), "System prompt must be 100% English")
        for forbidden in ("<think>", "</think>", "reason", "gold_emotion", "014", "search_memory"):
            self.assertNotIn(forbidden.lower(), prompt.lower())
        self.assertNotRegex(prompt, r"S\d{2}E\d{2}")
        self.assertEqual(
            sc.EMOTIONS, ("neutral", "joy", "sadness", "anger", "surprise", "fear", "disgust")
        )
        # Verify exact v2 criteria verbatim and in canonical emotion order.
        positions = []
        for label in EMOTIONS:
            snippet = f"- {label}: {EMOTION_CRITERIA[label]}"
            self.assertIn(snippet, prompt)
            positions.append(prompt.index(snippet))
        self.assertEqual(positions, sorted(positions))

    def test_memory_first_layout_places_memory_before_target_and_protects_truncation(self) -> None:
        dialogue = [{"speaker": "Nadia", "text": "Did you actually tell him about the job?"}]
        target = {"speaker": "Nadia", "text": "Unbelievable. Really, just unbelievable."}
        tool_out = "Current position: S03E15\n\n[BM25 #1 | 1 episode earlier]\n# S03E14_sc02\n" + ("memory " * 400)

        legacy_dialog = sc.render_scorer_input(dialogue, target, view="dialog_only", prompt_layout="legacy")
        mf_dialog = sc.render_scorer_input(dialogue, target, view="dialog_only", prompt_layout="memory_first")
        mf_empty = sc.render_scorer_input(dialogue, target, tool_output=None, view="with_memory", prompt_layout="memory_first")
        self.assertEqual(legacy_dialog.text, mf_dialog.text)
        self.assertEqual(legacy_dialog.text, mf_empty.text)
        self.assertEqual(mf_dialog.template_version, sc.SCORER_TEMPLATE_VERSION_MEMFIRST)

        mf_full = sc.render_scorer_input(dialogue, target, tool_output=tool_out, view="with_memory", prompt_layout="memory_first")
        self.assertIn(tool_out, mf_full.text)  # raw Markdown, not JSON-escaped
        self.assertLess(mf_full.text.index("[BM25 #1"), mf_full.text.index('"local_dialogue"'))
        self.assertLess(mf_full.text.index('"local_dialogue"'), mf_full.text.index('"target"'))
        dialog_suffix = json.dumps({"local_dialogue": dialogue, "target": target}, ensure_ascii=False)
        self.assertTrue(mf_full.text.endswith(dialog_suffix + "<|im_end|>\n<|im_start|>assistant\n"))

        # Truncation must keep protected local_dialogue + target intact while trimming only tool_output.
        counter = lambda s: len(s.split())
        base_len = counter(mf_dialog.text)
        mf_trunc = sc.render_scorer_input(
            dialogue, target, tool_output=tool_out, view="with_memory",
            token_counter=counter, max_seq_len=base_len + 40, prompt_layout="memory_first",
        )
        self.assertTrue(mf_trunc.truncated)
        self.assertLessEqual(mf_trunc.token_len, base_len + 40)
        self.assertTrue(mf_trunc.text.endswith(dialog_suffix + "<|im_end|>\n<|im_start|>assistant\n"))
        self.assertIn(sc.MEMORY_TRUNCATION_MARKER.strip(), mf_trunc.text)

    def test_dialog_only_and_with_memory_wrapper_strictly_aligned(self) -> None:
        dialogue = [
            {"speaker": "Nadia", "text": "Did you actually tell him about the job?"},
            {"speaker": "Lucas", "text": "I was going to wait until dinner."},
        ]
        target = {"speaker": "Nadia", "text": "Unbelievable. Really, just unbelievable."}
        tool_out = (
            "Current position: S03E15\n\n"
            "[Character Card | end of S02, previous season]\n# S02_end:Nadia\n"
            "- Character: Nadia\n\n## Traits & Habits\n- Guards career plans.\n\n"
            "[BM25 #1 | 1 episode earlier]\n# S03E14_sc02\n## What Happened\nNadia asked Lucas to keep quiet."
        )

        dialog_res = sc.render_scorer_input(dialogue, target, view="dialog_only")
        mem_empty_res = sc.render_scorer_input(dialogue, target, tool_output=None, view="with_memory")
        mem_blank_res = sc.render_scorer_input(dialogue, target, tool_output="", view="with_memory")
        mem_full_res = sc.render_scorer_input(dialogue, target, tool_output=tool_out, view="with_memory")

        # Empty/None memory degenerates byte-for-byte identically to dialog_only.
        self.assertEqual(dialog_res.text, mem_empty_res.text)
        self.assertEqual(dialog_res.text, mem_blank_res.text)
        self.assertEqual(dialog_res.input_sha256, mem_empty_res.input_sha256)

        # Wrapper and system block are 100% identical between dialog_only and with_memory.
        sys_prefix = f"<|im_start|>system\n{sc.SCORER_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
        self.assertTrue(dialog_res.text.startswith(sys_prefix))
        self.assertTrue(mem_full_res.text.startswith(sys_prefix))
        self.assertTrue(dialog_res.text.endswith("<|im_end|>\n<|im_start|>assistant\n"))
        self.assertTrue(mem_full_res.text.endswith("<|im_end|>\n<|im_start|>assistant\n"))
        self.assertNotIn("<think>", dialog_res.text)
        self.assertNotIn("<think>", mem_full_res.text)

        dialog_payload = _extract_user_payload(dialog_res.text)
        mem_payload = _extract_user_payload(mem_full_res.text)
        self.assertEqual(list(dialog_payload.keys()), ["local_dialogue", "target"])
        self.assertEqual(list(mem_payload.keys()), ["local_dialogue", "target", "tool_output"])
        self.assertEqual(dialog_payload["local_dialogue"], mem_payload["local_dialogue"])
        self.assertEqual(dialog_payload["target"], mem_payload["target"])
        self.assertEqual(mem_payload["tool_output"], tool_out)

        # Passing tool_output into dialog_only must raise ValueError.
        with self.assertRaises(ValueError):
            sc.render_scorer_input(dialogue, target, tool_output=tool_out, view="dialog_only")

        # Hashing is deterministic and sensitive to any text change.
        self.assertEqual(len(dialog_res.input_sha256), 64)
        self.assertEqual(dialog_res.input_sha256, sc.compute_input_sha256(dialog_res.text))
        self.assertNotEqual(dialog_res.input_sha256, mem_full_res.input_sha256)

        # HuggingFace tokenizer.apply_chat_template path aligns with ChatML and blocks <think>.
        tok = _WhitespaceMockTokenizer(chat_template="chatml")
        tok_rendered = sc.render_scorer_input(dialogue, target, view="dialog_only", tokenizer=tok)
        self.assertEqual(tok_rendered.text, dialog_res.text)
        self.assertEqual(tok_rendered.input_sha256, dialog_res.input_sha256)
        self.assertIsNotNone(tok_rendered.token_len)

        bad_tok = _WhitespaceMockTokenizer(chat_template="thinking", inject_think=True)
        with self.assertRaises(ValueError):
            sc.render_scorer_input(dialogue, target, view="dialog_only", tokenizer=bad_tok)

    def test_truncation_protects_v2_local_dialogue_and_target(self) -> None:
        tok = _WhitespaceMockTokenizer(chat_template="chatml")
        dialogue = [
            {"speaker": "Elena", "text": f"Turn {i}: keeping track of our exact local conversation."}
            for i in range(6)
        ]
        target = {"speaker": "Owen", "text": "Wait, are you seriously telling me this right now?"}
        base = sc.render_scorer_input(dialogue, target, view="dialog_only", tokenizer=tok)
        assert base.token_len is not None

        # Extreme memory text exceeding budget.
        huge_memory = (
            "Current position: S05E08\n\n"
            "[Character Card | end of S04, previous season]\n"
            "Elena cares deeply about honesty.\n\n"
            + "\n".join(f"[BM25 #{i}] Episode detail number {i} with repeated context words." for i in range(1, 200))
        )
        budget = base.token_len + 60
        truncated = sc.render_scorer_input(
            dialogue, target, tool_output=huge_memory, view="with_memory", tokenizer=tok, max_seq_len=budget
        )
        self.assertTrue(truncated.truncated)
        self.assertIsNotNone(truncated.token_len)
        assert truncated.token_len is not None
        self.assertLessEqual(truncated.token_len, budget)
        self.assertGreater(truncated.kept_tool_output_chars, 0)
        self.assertLess(truncated.kept_tool_output_chars, len(huge_memory))

        # Verify v2 criteria, local_dialogue, and target are 100% verbatim intact.
        for definition in EMOTION_CRITERIA.values():
            self.assertIn(definition, truncated.text)
        payload = _extract_user_payload(truncated.text)
        self.assertEqual(payload["local_dialogue"], dialogue)
        self.assertEqual(payload["target"], target)
        self.assertIn(sc.MEMORY_TRUNCATION_MARKER.strip(), payload["tool_output"])

        # Tight budget where base fits but even marker doesn't fit -> drops memory, keeps base verbatim.
        tight = sc.render_scorer_input(
            dialogue, target, tool_output=huge_memory, view="with_memory", tokenizer=tok, max_seq_len=base.token_len
        )
        self.assertTrue(tight.truncated)
        self.assertEqual(tight.kept_tool_output_chars, 0)
        self.assertEqual(tight.text, base.text)

        # Protected base exceeding max_seq_len must raise ValueError (never truncate protected content).
        with self.assertRaises(ValueError):
            sc.render_scorer_input(
                dialogue, target, view="dialog_only", tokenizer=tok, max_seq_len=base.token_len - 1
            )

    def test_transform_memory_view_all_four_modes(self) -> None:
        tool_out = (
            "Current position: S04E10\n\n"
            "[Character Card | end of S03, previous season]\n"
            "# S03_end:Nadia\n\n## Traits & Habits\n- Guarded.\n\n## Relationships\n- Close to Elena.\n\n"
            "[Character Card | end of S03, previous season]\n"
            "# S03_end:Lucas\n\n## Traits & Habits\n- Impulsive.\n\n"
            "[BM25 #1 | 2 episodes earlier]\n# S04E08_sc01\n\n## What Happened\nFirst BM25 scene.\n\n"
            "[BM25 #2 | 1 episode earlier]\n# S04E09_sc03\n\n## What Happened\nSecond BM25 scene.\n\n"
            "[Recent Update #1 | earlier in current episode]\n# S04E10_sc01\n\n## What Happened\nRecent scene."
        )
        pos, cards, fasts = sc.parse_tool_output_sections(tool_out)
        self.assertEqual(pos, "Current position: S04E10")
        self.assertEqual(len(cards), 2)
        self.assertEqual(len(fasts), 3)

        self.assertEqual(sc.transform_memory_view(tool_out, "full"), tool_out)
        self.assertIsNone(sc.transform_memory_view(tool_out, "dialog_only"))

        no_fast = sc.transform_memory_view(tool_out, "no_fast")
        assert no_fast is not None
        self.assertIn("Current position: S04E10", no_fast)
        self.assertIn("# S03_end:Nadia", no_fast)
        self.assertIn("# S03_end:Lucas", no_fast)
        self.assertLess(no_fast.index("S03_end:Nadia"), no_fast.index("S03_end:Lucas"))
        self.assertNotIn("[BM25", no_fast)
        self.assertNotIn("[Recent Update", no_fast)

        # Drop BM25 #1 specifically by finding a seed that picks index 0.
        rng = random.Random(0)
        dropped = sc.transform_memory_view(tool_out, "drop_one_fast", rng=rng)
        assert dropped is not None
        _, dropped_cards, dropped_fasts = sc.parse_tool_output_sections(dropped)
        self.assertEqual(dropped_cards, cards)
        self.assertEqual(len(dropped_fasts), 2)
        # If BM25 #1 was dropped, remaining BM25 must renumber to #1.
        bm25_blocks = [b for b in dropped_fasts if b.startswith("[BM25 #")]
        if len(bm25_blocks) == 1:
            self.assertTrue(bm25_blocks[0].startswith("[BM25 #1 |"))

        # MemoryViewMixConfig validation & sampling
        mix = tr.MemoryViewMixConfig()
        sample_rng = random.Random(123)
        counts = Counter(mix.sample_view(sample_rng) for _ in range(4000))
        self.assertEqual(set(counts), {"full", "no_fast", "dialog_only", "drop_one_fast"})
        with self.assertRaises(ValueError):
            tr.MemoryViewMixConfig(0.5, 0.2, 0.2, 0.2)

    def test_gold_label_vault_fold_isolation_with_frozen_024(self) -> None:
        manifest = ep.read_json(exp_mod.DEFAULT_MANIFEST_PATH)
        vault = ep.GoldLabelVault.load(exp_mod.DEFAULT_VAULT_PATH)
        fold_map = manifest["fold_of_sample"]

        # Pick 30 real samples across all 3 folds.
        sample_rows = []
        for f in (0, 1, 2):
            f_ids = [sid for sid, fl in fold_map.items() if fl == f][:10]
            for sid in f_ids:
                sample_rows.append(
                    {
                        "sample_id": sid,
                        "fold": f,
                        "season": 1,
                        "episode": 1,
                        "episode_group": "S01E01",
                        "local_dialogue": [],
                        "target": {"speaker": "Nadia", "text": "Hi."},
                        "gold_emotion": vault.get_gold(sid),
                    }
                )

        for held_out in (0, 1, 2):
            train_items, eval_items = tr.prepare_fold_split(sample_rows, vault, fold=held_out)
            self.assertEqual(len(train_items), 20)
            self.assertEqual(len(eval_items), 10)
            self.assertTrue(all(item["fold"] != held_out for item in train_items))
            self.assertTrue(all(item["fold"] == held_out for item in eval_items))
            self.assertTrue(all("gold_emotion" not in item for item in train_items))
            self.assertTrue(all("gold_emotion" not in item for item in eval_items))
            self.assertTrue(all("label_id" in item for item in train_items))
            self.assertTrue(all("label_id" not in item for item in eval_items))
            for item in eval_items:
                with self.assertRaises(PermissionError):
                    vault.get_gold(item["sample_id"], exclude_fold=held_out)

        # StandaloneGoldVault enforces identical isolation and rejects mismatched fold.
        standalone = tr.StandaloneGoldVault.from_dataset_rows(sample_rows)
        with self.assertRaises(PermissionError):
            standalone.get_gold(sample_rows[0]["sample_id"], exclude_fold=sample_rows[0]["fold"])
        with self.assertRaises(PermissionError):
            standalone.get_gold("MELD:test:dia0:utt0")
        bad_rows = [dict(sample_rows[0], fold=(sample_rows[0]["fold"] + 1) % 3)]
        with self.assertRaises(ValueError):
            tr.load_label_vault(bad_rows, vault_path=exp_mod.DEFAULT_VAULT_PATH)

    def test_jsonl_line_by_line_safe_against_nel_and_unicode_linebreaks(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tricky.jsonl"
            rows = [
                {"sample_id": "a", "text": "Wait\x85what did you say?"},
                {"sample_id": "b", "text": "Line\u2028sep and\u2029para."},
                {"sample_id": "c", "text": "Normal\nescaped newline."},
            ]
            written = exp_mod.write_jsonl_atomic(path, rows)
            self.assertEqual(written, 3)
            # Demonstrate why str.splitlines() would corrupt this file.
            self.assertGreater(len(path.read_text(encoding="utf-8").splitlines()), 3)
            # Line-by-line iter_jsonl preserves exact 3 records verbatim.
            reloaded = list(exp_mod.iter_jsonl(path))
            self.assertEqual(reloaded, rows)

    def test_export_dialog_scorer_dataset_end_to_end(self) -> None:
        all_targets = ep.load_train_targets(with_gold=False)
        # Include S06E15 & S06E16 (shared script group) plus targets from every fold.
        manifest = ep.read_json(exp_mod.DEFAULT_MANIFEST_PATH)
        fold_map = manifest["fold_of_sample"]
        selected = []
        seen_sids: set[str] = set()
        for season, episode in [(6, 15), (6, 16)]:
            t = next(x for x in all_targets if (x.season, x.episode) == (season, episode))
            selected.append(t)
            seen_sids.add(t.sample_id)
        for f in (0, 1, 2):
            for t in all_targets:
                if fold_map[t.sample_id] == f and t.sample_id not in seen_sids:
                    selected.append(t)
                    seen_sids.add(t.sample_id)
                    if sum(fold_map[x.sample_id] == f for x in selected) >= 4:
                        break

        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "export_out"
            summary = exp_mod.export_dialog_scorer_dataset(out_dir=out_dir, targets=selected)
            data_path = out_dir / summary["dataset_file"]
            summary_path = out_dir / f"train_all_dialog_{len(selected)}_summary.json"
            self.assertTrue(data_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertEqual(summary["total_samples"], len(selected))
            self.assertEqual(summary["protocol_sha256"], manifest["protocol_sha256"])
            self.assertEqual(summary["template_version"], sc.SCORER_TEMPLATE_VERSION)

            exported_rows = list(exp_mod.iter_jsonl(data_path))
            self.assertEqual(len(exported_rows), len(selected))
            required_keys = {
                "sample_id",
                "fold",
                "season",
                "episode",
                "episode_group",
                "local_dialogue",
                "target",
                "gold_emotion",
                "exp014_needs_long_history",
                "protocol_sha256",
            }
            for row in exported_rows:
                self.assertEqual(set(row.keys()), required_keys)
                self.assertIn(row["gold_emotion"], EMOTIONS)
                self.assertIs(type(row["exp014_needs_long_history"]), bool)
                self.assertLessEqual(len(row["local_dialogue"]), 12)

            # Verify S06E15 and S06E16 map to the same episode_group and fold.
            s6e15 = next(r for r in exported_rows if (r["season"], r["episode"]) == (6, 15))
            s6e16 = next(r for r in exported_rows if (r["season"], r["episode"]) == (6, 16))
            self.assertEqual(s6e15["episode_group"], "S06E15")
            self.assertEqual(s6e16["episode_group"], "S06E15")
            self.assertEqual(s6e15["fold"], s6e16["fold"])

            # Verify train_scorer can load exported JSONL directly and resolve protocol_sha256.
            loaded = tr.load_scorer_dataset(data_path, mode="dialog_only")
            self.assertEqual(len(loaded), len(selected))
            self.assertEqual(
                tr.resolve_protocol_sha256(loaded, data_path=data_path),
                manifest["protocol_sha256"],
            )

        # Refuses to write inside the read-only 024 protocol directory.
        with self.assertRaises(ValueError):
            exp_mod.export_dialog_scorer_dataset(
                out_dir=exp_mod.DEFAULT_PROTOCOL_DIR / "forbidden_subdir",
                targets=selected[:3],
            )

    def test_length_bucket_batches_and_head_metadata_validation(self) -> None:
        lengths = [100 + (i * 37) % 500 for i in range(95)]
        b1 = tr.build_length_bucket_batches(lengths, batch_size=4, bucket_size_mult=8, seed=42, epoch=0)
        b2 = tr.build_length_bucket_batches(lengths, batch_size=4, bucket_size_mult=8, seed=42, epoch=0)
        b_next = tr.build_length_bucket_batches(lengths, batch_size=4, bucket_size_mult=8, seed=42, epoch=1)
        self.assertEqual(b1, b2)
        self.assertNotEqual(b1, b_next)
        flat = [idx for batch in b1 for idx in batch]
        self.assertEqual(sorted(flat), list(range(len(lengths))))
        self.assertEqual(len(b1), math.ceil(len(lengths) / 4))

        eval_batches = tr.build_length_bucket_batches(lengths, batch_size=4, shuffle=False)
        eval_flat = [idx for batch in eval_batches for idx in batch]
        self.assertEqual(
            [lengths[i] for i in eval_flat],
            sorted(lengths, reverse=True),
        )

        valid_meta = {
            "hidden_size": 3584,
            "num_classes": 7,
            "emotions": list(EMOTIONS),
            "template_version": sc.SCORER_TEMPLATE_VERSION,
            "protocol_sha256": "a" * 64,
            "fold": 0,
        }
        sc.validate_head_metadata(valid_meta, expected_protocol_sha256="a" * 64, expected_fold=0)
        for bad in (
            {**valid_meta, "emotions": list(reversed(EMOTIONS))},
            {**valid_meta, "template_version": "wrong_v0"},
            {**valid_meta, "protocol_sha256": "b" * 64},
            {**valid_meta, "fold": 1},
            {**valid_meta, "hidden_size": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sc.validate_head_metadata(bad, expected_protocol_sha256="a" * 64, expected_fold=0)

        # FlashAttention-2 must never be selected for float32 dtype under auto resolution.
        self.assertEqual(sc.resolve_attn_implementation("auto", torch_dtype="float32"), "sdpa")
        self.assertEqual(sc.resolve_attn_implementation("sdpa"), "sdpa")

    def test_disable_backbone_training_hooks_ignores_missing_hook(self) -> None:
        class _DummyBase:
            def __init__(self) -> None:
                self.gc_disabled = 0

            def disable_input_require_grads(self) -> None:
                # Matches transformers.PreTrainedModel behavior when enable_input_require_grads
                # was never called (e.g. --no-gradient-checkpointing) or already removed.
                raise AttributeError("'Qwen2Model' object has no attribute '_require_grads_hook'")

            def gradient_checkpointing_disable(self) -> None:
                self.gc_disabled += 1

        class _DummyWrapper:
            def __init__(self, base: _DummyBase) -> None:
                self.backbone = base

        base = _DummyBase()
        sc.disable_backbone_training_hooks(_DummyWrapper(base))
        self.assertEqual(base.gc_disabled, 1)

    def test_merge_oof_metrics_and_129_episode_bootstrap(self) -> None:
        rng = random.Random(7)
        per_fold_rows: dict[int, list[dict]] = {0: [], 1: [], 2: []}
        all_rows_better: list[dict] = []
        all_rows_worse: list[dict] = []

        # Create exactly 129 episode_groups (43 per fold) with 3 samples each = 387 samples.
        for g_idx in range(129):
            fold = g_idx % 3
            season = (g_idx // 15) + 1
            episode = (g_idx % 15) + 1
            ep_grp = f"S{season:02d}E{episode:02d}"
            for u in range(3):
                sid = f"MELD:train:dia{g_idx}:utt{u}"
                gold = EMOTIONS[(g_idx * 3 + u) % len(EMOTIONS)]
                gold_i = sc.EMOTION_TO_ID[gold]
                exp014_pos = (u == 0)

                # Stronger logits
                logits_a = [rng.uniform(-1.0, 0.2) for _ in range(7)]
                logits_a[gold_i] = 2.0 if (g_idx + u) % 4 != 0 else -0.5
                row_a = _make_oof_row(
                    sample_id=sid,
                    fold=fold,
                    season=season,
                    episode=episode,
                    episode_group_name=ep_grp,
                    gold_emotion=gold,
                    logits=logits_a,
                    exp014_pos=exp014_pos,
                    token_len=200 + u * 25,
                )
                per_fold_rows[fold].append(row_a)
                all_rows_better.append(row_a)

                # Weaker logits on identical sample_ids & episode_groups
                logits_b = [rng.uniform(-0.5, 0.5) for _ in range(7)]
                logits_b[gold_i] = 0.6 if (g_idx + u) % 2 == 0 else -0.8
                row_b = _make_oof_row(
                    sample_id=sid,
                    fold=fold,
                    season=season,
                    episode=episode,
                    episode_group_name=ep_grp,
                    gold_emotion=gold,
                    logits=logits_b,
                    exp014_pos=exp014_pos,
                    token_len=200 + u * 25,
                )
                all_rows_worse.append(row_b)

        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            oof_paths = []
            for f in (0, 1, 2):
                p = out_dir / f"oof_preds_fold{f}.jsonl"
                exp_mod.write_jsonl_atomic(p, per_fold_rows[f])
                oof_paths.append(p)

            summary = tr.merge_oof_predictions(
                oof_paths,
                out_dir,
                mode="dialog_only",
                expected_total=387,
                bootstrap_iters=500,
                bootstrap_seed=42,
                protocol_sha256="p" * 64,
            )
            self.assertEqual(summary["total_samples"], 387)
            self.assertEqual(summary["num_episode_groups"], 129)
            self.assertEqual(set(summary["by_fold"]), {"0", "1", "2"})
            self.assertEqual(
                set(summary["slices"]),
                {
                    "gold_neutral",
                    "gold_non_neutral",
                    "exp014_positive",
                    "exp014_negative",
                    "exp014_positive_neutral",
                    "exp014_positive_non_neutral",
                },
            )
            cm = summary["overall"]["confusion_matrix"]["matrix"]
            self.assertEqual(len(cm), 7)
            self.assertEqual(sum(sum(r) for r in cm), 387)
            self.assertEqual(summary["overall"]["confusion_matrix"]["labels"], list(EMOTIONS))
            for emotion in EMOTIONS:
                cls = summary["overall"]["per_class"][emotion]
                self.assertEqual(set(cls), {"precision", "recall", "f1", "support", "predicted", "tp", "mean_nll"})

            # Bootstrap 95% CIs are well-ordered and deterministic.
            boot = summary["episode_bootstrap"]
            self.assertEqual(boot["num_episode_groups"], 129)
            self.assertEqual(boot["num_iters"], 500)
            for metric in ("weighted_f1", "macro_f1", "accuracy", "mean_nll"):
                m = boot["metrics"][metric]
                self.assertLessEqual(m["ci_95_low"], m["point_estimate"])
                self.assertLessEqual(m["point_estimate"], m["ci_95_high"])
            boot_repeat = tr.episode_cluster_bootstrap(all_rows_better, num_iters=500, seed=42)
            self.assertEqual(boot, boot_repeat)

            # Paired episode bootstrap detects stronger model cleanly.
            paired = tr.paired_episode_bootstrap(all_rows_better, all_rows_worse, num_iters=500, seed=42)
            self.assertEqual(paired["num_episode_groups"], 129)
            d_fair = paired["deltas_a_minus_b"]["mean_gold_log_prob"]
            self.assertGreater(d_fair["point_estimate"], 0.0)
            self.assertGreater(d_fair["ci_95_low"], 0.0)
            self.assertLess(paired["deltas_a_minus_b"]["mean_nll"]["point_estimate"], 0.0)

            # CLI --merge-oof works end-to-end.
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                tr.main(
                    [
                        "--merge-oof",
                        "--out-dir",
                        str(out_dir),
                        "--mode",
                        "dialog_only",
                        "--expected-total",
                        "387",
                        "--bootstrap-iters",
                        "100",
                    ]
                )
            cli_summary = json.loads(stdout_buf.getvalue())
            self.assertEqual(cli_summary["total_samples"], 387)
            self.assertTrue((out_dir / "oof_dialog_387.jsonl").is_file())
            self.assertTrue((out_dir / "oof_dialog_387_summary.json").is_file())

            # Reject duplicate sample_id across folds.
            dup_fold2 = [per_fold_rows[0][0], *per_fold_rows[2][1:]]
            dup_path = out_dir / "oof_preds_fold2_dup.jsonl"
            exp_mod.write_jsonl_atomic(dup_path, dup_fold2)
            with self.assertRaises(ValueError):
                tr.merge_oof_predictions(
                    [oof_paths[0], oof_paths[1], dup_path],
                    out_dir,
                    expected_total=387,
                    bootstrap_iters=10,
                )

            # Reject corrupted pred_emotion != argmax(logits).
            bad_row = dict(all_rows_better[0])
            bad_row["pred_emotion"] = "disgust" if bad_row["pred_emotion"] != "disgust" else "joy"
            with self.assertRaises(ValueError):
                tr.validate_oof_row(bad_row)


@unittest.skipUnless(sc.HAS_TORCH, "requires torch (run on GPU host to verify model stack)")
class ScorerTorchTests(unittest.TestCase):
    class _TinyBF16Backbone(nn.Module if sc.HAS_TORCH else object):  # type: ignore[misc]
        def __init__(self, vocab_size: int = 64, hidden_size: int = 32, *, bf16_output: bool = True):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.proj = nn.Linear(hidden_size, hidden_size)
            self.bf16_output = bf16_output
            self.config = type("Cfg", (), {"hidden_size": hidden_size})()

        def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
            del attention_mask, use_cache, return_dict
            h = self.proj(self.embed(input_ids))
            if self.bf16_output:
                h = h.to(dtype=torch.bfloat16)
            return type("Out", (), {"last_hidden_state": h})()

    def test_extract_last_non_pad_hidden_right_and_left_padding(self) -> None:
        hidden = torch.arange(2 * 5 * 4, dtype=torch.float32).view(2, 5, 4)
        # Row 0 right-padded (last non-pad idx = 2), Row 1 left-padded (last non-pad idx = 4).
        mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], dtype=torch.long)
        last = sc.extract_last_non_pad_hidden(hidden, mask)
        self.assertTrue(torch.equal(last[0], hidden[0, 2]))
        self.assertTrue(torch.equal(last[1], hidden[1, 4]))

        with self.assertRaises(ValueError):
            sc.extract_last_non_pad_hidden(hidden, torch.tensor([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0]]))

    def test_fp32_head_and_loss_with_bf16_backbone(self) -> None:
        torch.manual_seed(42)
        backbone = self._TinyBF16Backbone(vocab_size=64, hidden_size=32, bf16_output=True)
        model = sc.LinearHeadScorer(backbone, hidden_size=32)
        input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long)
        labels = torch.tensor([0, 3], dtype=torch.long)

        out = model(input_ids=input_ids, attention_mask=mask, labels=labels)
        self.assertEqual(out["logits"].shape, (2, 7))
        self.assertEqual(out["logits"].dtype, torch.float32)
        self.assertEqual(out["log_probs"].dtype, torch.float32)
        self.assertEqual(out["loss"].dtype, torch.float32)

        # Backward flows cleanly through both head and backbone.
        out["loss"].backward()
        self.assertIsNotNone(model.classifier.weight.grad)
        self.assertIsNotNone(model.backbone.proj.weight.grad)

        # Direct call with BF16 logits must be rejected.
        with self.assertRaises(TypeError):
            sc.compute_scorer_loss(out["logits"].detach().to(torch.bfloat16), labels)

    def test_checkpoint_save_reload_and_forward_consistency(self) -> None:
        torch.manual_seed(7)
        backbone_a = self._TinyBF16Backbone(vocab_size=64, hidden_size=32, bf16_output=True)
        model_a = sc.LinearHeadScorer(backbone_a, hidden_size=32)
        input_ids = torch.tensor([[2, 4, 6, 0], [1, 3, 5, 7]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long)

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt_fold0"
            model_a.save_checkpoint(
                ckpt,
                fold=0,
                protocol_sha256="f" * 64,
                mode="dialog_only",
                base_model_name_or_path="tiny-mock",
            )
            self.assertTrue((ckpt / "classifier_head.pt").is_file())
            self.assertTrue((ckpt / "scorer_metadata.json").is_file())

            # Reload backbone + head into a brand-new LinearHeadScorer.
            backbone_b = self._TinyBF16Backbone(vocab_size=64, hidden_size=32, bf16_output=True)
            backbone_b.load_state_dict(
                torch.load(ckpt / "lora_adapter" / "backbone_state.pt", map_location="cpu", weights_only=True)
            )
            model_b = sc.LinearHeadScorer(backbone_b, hidden_size=32)
            meta = model_b.load_head_checkpoint(
                ckpt, expected_protocol_sha256="f" * 64, expected_fold=0
            )
            self.assertEqual(meta["emotions"], list(EMOTIONS))
            self.assertEqual(meta["template_version"], sc.SCORER_TEMPLATE_VERSION)

            diffs = sc.verify_checkpoint_forward_consistency(model_a, model_b, input_ids, mask)
            self.assertLessEqual(diffs["max_abs_diff_logits"], 1e-6)
            self.assertLessEqual(diffs["max_abs_diff_log_probs"], 1e-6)

            with self.assertRaises(ValueError):
                model_b.load_head_checkpoint(ckpt, expected_fold=1)

    def test_optimizer_param_groups_scheduler_and_grad_accum_equivalence(self) -> None:
        torch.manual_seed(99)
        backbone_full = self._TinyBF16Backbone(vocab_size=64, hidden_size=16, bf16_output=False)
        model_full = sc.LinearHeadScorer(backbone_full, hidden_size=16)

        backbone_acc = self._TinyBF16Backbone(vocab_size=64, hidden_size=16, bf16_output=False)
        model_acc = sc.LinearHeadScorer(backbone_acc, hidden_size=16)
        model_acc.load_state_dict(model_full.state_dict())

        groups = tr.build_optimizer_param_groups(
            model_full, lora_lr=5e-5, head_lr=3e-4, weight_decay=0.01
        )
        by_name = {g["group_name"]: g for g in groups}
        self.assertEqual(by_name["lora_decay"]["lr"], 5e-5)
        self.assertEqual(by_name["head_decay"]["lr"], 3e-4)
        self.assertEqual(by_name["head_no_decay"]["weight_decay"], 0.0)

        opt = torch.optim.AdamW(groups)
        sched = tr.build_lr_scheduler(opt, total_steps=20, warmup_ratio=0.1, scheduler_type="cosine")
        lrs = []
        for _ in range(20):
            opt.step()
            sched.step()
            lrs.append(opt.param_groups[0]["lr"])
        self.assertLess(lrs[-1], lrs[2])

        # Verify sample-weighted sum-loss accumulation matches exact full-batch mean gradient
        # even when micro-batches have uneven sizes (2 + 1 = 3).
        input_ids = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.long)
        mask = torch.ones_like(input_ids)
        labels = torch.tensor([0, 2, 5], dtype=torch.long)

        model_full.zero_grad()
        loss_full = model_full(input_ids, mask, labels, loss_reduction="mean")["loss"]
        loss_full.backward()

        model_acc.zero_grad()
        (model_acc(input_ids[:2], mask[:2], labels[:2], loss_reduction="sum")["loss"] / 3.0).backward()
        (model_acc(input_ids[2:], mask[2:], labels[2:], loss_reduction="sum")["loss"] / 3.0).backward()

        for (n1, p1), (n2, p2) in zip(model_full.named_parameters(), model_acc.named_parameters()):
            self.assertEqual(n1, n2)
            assert p1.grad is not None and p2.grad is not None
            self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5))

    def test_disable_training_hooks_prevents_inference_hook_crash(self) -> None:
        backbone = self._TinyBF16Backbone(vocab_size=64, hidden_size=16, bf16_output=True)
        hook_handle = backbone.embed.register_forward_hook(lambda _m, _i, out: out.requires_grad_(True))
        backbone.disable_input_require_grads = hook_handle.remove  # type: ignore[attr-defined]
        model = sc.LinearHeadScorer(backbone, hidden_size=16)

        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        mask = torch.ones_like(input_ids)
        model.eval()
        sc.disable_backbone_training_hooks(model)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=mask)
        self.assertEqual(out["logits"].shape, (1, 7))
        self.assertEqual(out["logits"].dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
