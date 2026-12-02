"""CPU-only Step 5 regression tests. All writes are scoped to TemporaryDirectory."""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_engine.prompts import EMOTIONS, format_retrieval_tool_output
from memory_engine.retriever import RetrievalResult, RetrievedFastRecord, parse_search_query
from memory_engine.schema import FastMemoryRecord
from memory_engine.store import MemoryStore
from route2_grpo.models import scorer
from route2_grpo.protocol.episode_manifest import digest, episode_group, load_composite_store, read_json, write_json
from route2_grpo.training import run_step5_loo as step
from route2_grpo.training.export_dialog_scorer_data import DEFAULT_PROTOCOL_DIR, iter_jsonl, write_jsonl_atomic


def scene(rid, *, season=1, episode=1, people=None, keywords=None, summary=None):
    return FastMemoryRecord(record_id=rid, season=season, episode=episode, file_id=1,
                            start_scene_pk=1, end_scene_pk=1, start_scene_id=1, end_scene_id=1,
                            start_order=1, end_order=2, present=people or [rid], mentioned=[],
                            keywords=keywords or [rid], status="ongoing", what_happened=summary or rid,
                            emotion_relation=["Concerned."])


def fixture():
    store = MemoryStore()
    for rid in ("burst", "stable", "group1", "group2", "dev", "test", "unmapped", "skip"):
        r = scene(rid)
        if rid.startswith("group"):
            r = replace(r, present=["Alex", "Bob"])
        if rid == "skip":
            r = replace(r, skipped=True)
        store.save_fast_record(r)

    def row(sid, fold, ids):
        query = dict(people=["Alex"], keywords=["recital"])
        hits = [RetrievedFastRecord(store._fast[rid], "bm25", 1., [], []) for rid in ids]
        output = format_retrieval_tool_output(RetrievalResult(parse_search_query(query), [], hits),
                                              current_season=3, current_episode=fold + 1)
        return dict(sample_id=sid, season=3, episode=fold+1, fold=fold, episode_group=f"S03E{fold+1:02d}",
                    local_dialogue=[], target=dict(speaker="Alex", text=sid), query=query, searched=bool(ids),
                    recalled_fast_records=[dict(record_id=rid, slot_source="bm25", score=1.,
                                                matched_people=[], matched_keywords=[]) for rid in ids],
                    recalled_card_ids=[], tool_output=output if ids else None, gold_emotion="POISON")

    rows = [row("full", 0, list(store._fast)[:7]), row("again", 0, ["burst"]), row("skiphit", 0, ["skip"]),
            row("twice", 0, ["burst"]), row("cold", 1, ["burst", "stable"]), row("direct", 1, []),
            row("last", 2, ["stable"])]
    allowed = ["burst", "stable", "group1", "group2", "blind1", "blind2"]
    manifest = dict(writer_train_ids=allowed, writer_sources={
        rid: dict(split=rid if rid in {"dev", "test", "unmapped"} else "train", skipped=rid == "skip")
        for rid in set(store._fast) | set(allowed)},
        fold_of_sample={r["sample_id"]: r["fold"] for r in rows})
    manifest["protocol_sha256"] = digest(manifest)
    for r in rows:
        r.update(protocol_sha256=manifest["protocol_sha256"], cohort_sha256="mock-run")
    return rows, store, manifest


class RecordingScorer:
    def __init__(self):
        self.events = []
        self.fail_on = None

    def __call__(self, batch):
        if any(x["target"]["text"] == self.fail_on for x in batch):
            raise InterruptedError("simulated failure during forward pass")
        preds = []
        for x in batch:
            if set(x) != {"local_dialogue", "target", "tool_output"}:
                raise AssertionError("non-blind score inputs")
            sid, output = x["target"]["text"], x["tool_output"]
            self.events.append(("score", sid))
            ids = set(re.findall(r"^# (\w+)$", output, re.M))
            logp = (-4 + (.8 if sid != "cold" else 0.) * ("burst" in ids)
                    + .6 * ("stable" in ids) + .9 * bool(ids & {"group1", "group2"})
                    - .3 * ("dev" in ids))
            other = math.log((1 - 2 * math.exp(logp)) / 5)
            preds.append(dict(log_probs=[logp, logp] + [other] * 5, input_sha256=digest(x)))
        return preds


class Step5Tests(unittest.TestCase):
    def test_blind_grouping(self):
        group = step.group_same_event_records
        params = inspect.signature(group).parameters
        self.assertEqual(list(params), ["records", "max_episode_gap", "min_jaccard"])
        self.assertEqual(params["max_episode_gap"].kind, inspect.Parameter.KEYWORD_ONLY)
        a = scene("a", people=["jo", "BOB"], summary="taxi", keywords=["coins"])
        b = scene("b", people=["Bob"], summary="booking trains", keywords=["tickets"])
        b = replace(b, mentioned=["Jo"])
        c = scene("c", people=["JO"], episode=4, summary="booked train", keywords=["ticket"])
        d = replace(c, record_id="d", season=2)
        e = replace(c, record_id="e", present=["Kai"])
        f = replace(c, record_id="f", episode=8)
        self.assertEqual(group([c, d, a, e, f, b]), [["c", "a", "b"]])
        self.assertEqual(group([c, b], max_episode_gap=2), [])
        # Same-episode shared keyword stem alone, with low overall Jaccard.
        self.assertEqual(group([a, replace(a, record_id="x", present=["Jo"], keywords=["coin"],
                                          what_happened="one two three four")], min_jaccard=1), [["a", "x"]])
        x = scene("x", people=["Jo"], summary="the and to", keywords=["red"])
        y = replace(x, record_id="y", keywords=["blue"])
        self.assertEqual(group([x, y]), [])
        self.assertEqual(group([x, replace(y, what_happened="red green yellow", episode=4)]), [["x", "y"]])
        self.assertEqual(group([x, replace(y, what_happened="red green yellow", episode=4)], min_jaccard=.251), [])

    def test_real_replay_all_rows(self):
        store = load_composite_store()
        counts = Counter()
        for row in iter_jsonl(DEFAULT_PROTOCOL_DIR / "train_1to1_replayed_2876.jsonl"):
            counts["rows"] += 1
            requests = step.build_ablation_requests_for_row(row, store)
            hits = row["recalled_fast_records"]
            if not row["searched"] or not hits:
                self.assertEqual(requests, [])
                continue
            baseline, *ablations = requests
            self.assertEqual(baseline["kind"], "baseline")
            self.assertEqual(baseline["tool_output"].encode(), row["tool_output"].encode())
            ids = [h["record_id"] for h in hits]
            groups = step.group_same_event_records([store._fast[rid] for rid in ids])
            self.assertEqual([(v["kind"], v["ablated_record_ids"]) for v in ablations],
                             [("single_loo", [rid]) for rid in ids] + [("group_loo", g) for g in groups])
            header, cards, fast = scorer.parse_tool_output_sections(baseline["tool_output"])
            counts["with_cards"] += bool(cards)
            counts["group_loo"] += len(groups)
            for view in ablations:
                removed = view["ablated_record_ids"]
                kept = [block for rid, block in zip(ids, fast, strict=True) if rid not in removed]
                h, c, f = scorer.parse_tool_output_sections(view["tool_output"])
                self.assertEqual((header, cards), (h, c))
                # Only slot ordinals can change in surviving blocks.
                self.assertEqual(f, scorer._renumber_fast_blocks(kept))
        self.assertEqual(counts["rows"], 2876)
        self.assertGreater(counts["with_cards"], 0)
        self.assertGreater(counts["group_loo"], 0)

    def test_reconstruction_rejects_mismatch(self):
        rows, store, _ = fixture()
        with self.assertRaisesRegex(AssertionError, "Baseline"):
            step.build_ablation_requests_for_row({**rows[0], "tool_output": "stale"}, store)
        self.assertEqual(step.build_ablation_requests_for_row({"searched": True, "recalled_fast_records": []}, store), [])

    def test_fold_resume_aggregation_and_cpu_merge(self):
        rows, store, manifest = fixture()
        score_fn = RecordingScorer()
        test = self

        class Vault:
            def get_gold(self, sid, *, exclude_fold):
                test.assertIn(("score", sid), score_fn.events)
                test.assertEqual(exclude_fold, (manifest["fold_of_sample"][sid] + 1) % 3)
                score_fn.events.append(("gold", sid))
                return "neutral" if sid == "full" else "joy"

        with TemporaryDirectory() as temp:
            out = Path(temp)

            def run(batch, fold):
                return step.run_fold_loo(batch, fold, store, Vault(), score_fn, out, signature="mock", batch_size=2)

            with self.assertRaises(AssertionError):
                run(rows, 0)
            self.assertEqual(score_fn.events, [])
            f0 = [r for r in rows if r["fold"] == 0]
            score_fn.fail_on = "skiphit"
            with self.assertRaises(InterruptedError):
                run(f0, 0)
            first_batch = out / ".batches/fold0/mock/00000.jsonl"
            self.assertEqual([r["sample_id"] for r in iter_jsonl(first_batch)], ["full", "again"])
            self.assertFalse(first_batch.with_name("00002.jsonl").exists())
            self.assertFalse((out / "step5_loo_fold0.jsonl").exists())
            self.assertLess(max(i for i,e in enumerate(score_fn.events) if e[0] == "score"),
                            min(i for i,e in enumerate(score_fn.events) if e[0] == "gold"))
            score_fn.fail_on = None
            score_fn.events.clear()
            results = []
            for fold in range(3):
                part = run([r for r in rows if r["fold"] == fold], fold)
                self.assertEqual(part, list(iter_jsonl(out / f"step5_loo_fold{fold}.jsonl")))
                results += part
            self.assertFalse(any(sid in {"full", "again", "direct"} for _, sid in score_fn.events))
            full = results[0]
            self.assertEqual(full["gold_emotion"], "neutral")
            self.assertEqual(len(full["group_loo"]), 1)
            group = full["group_loo"][0]
            self.assertEqual(group["record_ids"], ["group1", "group2"])
            self.assertAlmostEqual(group["u_ig"], .9)
            self.assertAlmostEqual(group["u_per_source"], .45)
            self.assertEqual(len(full["baseline"]["input_sha256"]), 64)
            summary, queues = step.aggregate_loo_and_build_curriculum(results, manifest=manifest, queue_size=1000)
            stats = summary["by_source"]
            burst, stable, grouped = [stats[r] for r in ("burst", "stable", "group1")]
            self.assertEqual((burst["exposure_count"], burst["episode_support"]), (4, 2))
            self.assertAlmostEqual(burst["mean_abs_u"], .4)  # equal episode weight despite three hits in fold 0
            self.assertAlmostEqual(burst["score"], .4 * 2/4)
            self.assertAlmostEqual(stable["score"], .6 * 3/5)
            self.assertGreater(stable["score"], burst["score"])
            self.assertAlmostEqual(grouped["group_prorated_abs_u"], .45)
            self.assertAlmostEqual(grouped["score"], .45/3)
            self.assertEqual(grouped["single_only_score"], 0.)
            self.assertAlmostEqual(burst["positive_u_sum"], 2.4)
            self.assertAlmostEqual(burst["non_neutral_u_sum"], 1.6)
            self.assertAlmostEqual(burst["neutral_u_sum"], .8)
            self.assertAlmostEqual(stats["dev"]["negative_u_sum"], -.3)
            self.assertTrue(summary["has_meaningful_signal"])
            self.assertFalse(summary["loo_near_zero"])
            self.assertEqual(summary["count"], sum(len(r["single_loo"]) for r in results))
            self.assertAlmostEqual(summary["std"]**2, summary["variance"])
            self.assertLess(summary["p01"], 0.)
            self.assertGreater(summary["p99"], 0.)
            self.assertEqual(set(queues), {"curriculum_80_20", "curriculum_single_loo_80_20",
                                           "curriculum_freq_only", "curriculum_uniform"})
            allowed = set(manifest["writer_train_ids"])
            for rid in ("test", "dev", "unmapped", "skip"):
                self.assertFalse(stats[rid]["writer_eligible"])
                self.assertGreater(stats[rid]["exposure_count"], 0)
            for queue in queues.values():
                self.assertEqual(len(queue), 1000)
                self.assertLessEqual(set(queue), allowed)
            blind = {"blind1", "blind2"}
            for key in ("curriculum_80_20", "curriculum_single_loo_80_20"):
                self.assertEqual(sum(r in blind for r in queues[key]), 200)
            self.assertIn("group1", queues["curriculum_80_20"])
            self.assertNotIn("group1", queues["curriculum_single_loo_80_20"])
            self.assertTrue(blind.isdisjoint(queues["curriculum_freq_only"]))
            self.assertEqual(allowed, set(queues["curriculum_uniform"]))
            self.assertLess(abs(queues["curriculum_freq_only"].count("burst") / 1000 - 4/9), .05)

            protocol_file = out / "manifest.json"
            write_json(protocol_file, manifest)
            args = ["--merge-only", "--out-dir", temp, "--protocol-manifest", str(protocol_file), "--queue-size", "1000"]
            with patch.object(step, "make_scorer_evaluator", side_effect=AssertionError("GPU called")):
                step.main(args)
            self.assertEqual(read_json(out / "step5_curriculum_80_20.json"), queues)
            self.assertEqual(list(iter_jsonl(out / "step5_loo_attribution.jsonl")), list(stats.values()))
            self.assertEqual(read_json(out / "step5_loo_summary.json")["loo_variance"], summary["variance"])
            write_jsonl_atomic(out / "step5_loo_fold2.jsonl", [])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                step.main(args)

    def test_empty_signal_and_invalid_whitelist(self):
        manifest = dict(writer_train_ids=["a", "b"])
        summary, queues = step.aggregate_loo_and_build_curriculum([], manifest=manifest, queue_size=5)
        self.assertEqual(summary["exploration_draws"], 5)
        self.assertFalse(summary["has_meaningful_signal"])
        self.assertIsNone(summary["loo_near_zero"])
        for queue in queues.values():
            self.assertEqual(len(queue), 5)
            self.assertLessEqual(set(queue), {"a", "b"})
        with self.assertRaisesRegex(ValueError, "whitelist"):
            step.aggregate_loo_and_build_curriculum([], manifest=dict(writer_train_ids=["bad"],
                writer_sources={"bad": dict(split="test", skipped=False)}))

    def test_cli_with_frozen_protocol_snapshot_and_train_vault(self):
        protocol_path = DEFAULT_PROTOCOL_DIR / "protocol_manifest.json"
        protocol = read_json(protocol_path)
        snapshot, = DEFAULT_PROTOCOL_DIR.parent.glob("026_*/bundle/composite_memory_016_023.json")
        selected = {}
        for r in iter_jsonl(DEFAULT_PROTOCOL_DIR / "train_1to1_replayed_2876.jsonl"):
            if r["recalled_fast_records"] and r["fold"] not in selected:
                dialogue = json.loads(r["round2_user_payload"])
                selected[r["fold"]] = dict(**r, target=dialogue["target"], local_dialogue=dialogue["local_dialogue"],
                                           episode_group=episode_group(r["season"], r["episode"]),
                                           protocol_sha256=protocol["protocol_sha256"])
            if len(selected) == 3:
                break
        self.assertEqual(set(selected), {0, 1, 2})
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for fold in range(3):
                ckpt = root / f"checkpoint_fold{fold}"
                ckpt.mkdir()
                (ckpt / "classifier_head.pt").write_bytes(bytes([fold]))
            write_jsonl_atomic(root / "inputs.jsonl", selected.values())
            args = ["--protocol-manifest", str(protocol_path), "--vault", str(DEFAULT_PROTOCOL_DIR / "train_gold_vault.json"),
                    "--memory-snapshot", str(snapshot), "--mem-data", str(root / "inputs.jsonl"), "--limit", "1",
                    "--out-dir", temp, "--scorer-dir", temp]
            with patch.object(step, "make_scorer_evaluator", return_value=RecordingScorer()) as factory:
                step.main(args)
                self.assertEqual([c.kwargs["expected_fold"] for c in factory.call_args_list], [0, 1, 2])
            with patch.object(step, "make_scorer_evaluator", side_effect=AssertionError("rescored on resume")):
                step.main(args)
            summary = read_json(root / "step5_loo_summary.json")
            self.assertEqual(summary["sample_count"], 3)
            self.assertEqual(summary["writer_train_count"], 1892)
            self.assertEqual(summary["count"], sum(len(r["recalled_fast_records"]) for r in selected.values()))
            queues = read_json(root / "step5_curriculum_80_20.json")
            allowed = set(protocol["writer_train_ids"])
            for queue in queues.values():
                self.assertEqual(len(queue), 2048)
                self.assertLessEqual(set(queue), allowed)

    def test_evaluator_buckets_and_restores_order_without_gpu(self):
        inputs = [dict(local_dialogue=[], target=dict(speaker="A", text=t), tool_output="evidence")
                  for t in ("longest target", "s", "medium")]
        batches = []

        class Tensor(list):
            def to(self, device):
                return self

            def float(self):
                return self

            def tolist(self):
                return list(self)

        class Tokenizer:
            def encode(self, text, **kwargs):
                return range(len(text))

            def __call__(self, texts, **kwargs):
                batches.append(list(map(len, texts)))
                return dict(input_ids=Tensor(map(len, texts)), attention_mask=Tensor())

        def model(input_ids, attention_mask):
            return dict(log_probs=Tensor([[float(-length)] * 7 for length in input_ids]))

        torch = SimpleNamespace(inference_mode=nullcontext, autocast=lambda *a, **kw: nullcontext(), bfloat16="bf16")
        tokenizer = Tokenizer()
        with patch.dict(sys.modules, torch=torch), patch.object(scorer, "HAS_TORCH", True), patch.object(
                scorer, "load_lora_scorer", return_value=(model, tokenizer, {"mode": "memory"})) as load:
            evaluate = step.make_scorer_evaluator("ckpt", "model", expected_fold=2, expected_protocol_sha256="p",
                                                  batch_size=2)
            outputs = evaluate(inputs)
            load.assert_called_once_with("ckpt", "model", expected_fold=2, expected_protocol_sha256="p",
                                         device="cuda", is_trainable=False, attn_implementation="sdpa",
                                         torch_dtype="bfloat16")
        expected = [scorer.render_scorer_input(**x, view="with_memory", tokenizer=tokenizer) for x in inputs]
        self.assertEqual([x["input_sha256"] for x in outputs], [r.input_sha256 for r in expected])
        self.assertEqual([x["log_probs"] for x in outputs], [[-r.token_len] * 7 for r in expected])
        self.assertEqual(batches, [[expected[1].token_len, expected[2].token_len], [expected[0].token_len]])


if __name__ == "__main__":
    unittest.main()
