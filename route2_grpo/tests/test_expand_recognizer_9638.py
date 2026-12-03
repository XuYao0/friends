"""Unit tests for Route 2 full 9,638 recognizer SFT expansion (027)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from route2_grpo.data import blind_queries, codex_clean, expand_recognizer_9638 as exp, round2_cot
from route2_grpo.data.sft_output import encode
from route2_grpo.protocol.episode_manifest import GoldLabelVault, jsonl_rows


class TestExpandRecognizer9638(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = exp.verify_024_inputs()
        cls.all_targets, cls.missing_targets, cls.missing_ids, cls.audit = exp.load_missing_targets()
        cls.vault = GoldLabelVault.load(exp.EXP024_DIR / "train_gold_vault.json")

    def test_frozen_population_and_canonical_order(self):
        self.assertEqual(len(self.all_targets), 9638)
        self.assertEqual(len(self.missing_targets), 6762)
        self.assertEqual(len(self.missing_ids), 6762)
        ids_024 = {r["sample_id"] for r in jsonl_rows(exp.EXP024_DIR / "sft_recognizer_2876.jsonl")}
        self.assertEqual(len(ids_024), 2876)
        self.assertTrue(ids_024.isdisjoint(self.missing_ids))
        self.assertEqual(ids_024 | self.missing_ids, {t.sample_id for t in self.all_targets})
        ids_025 = [r["sample_id"] for r in jsonl_rows(exp.EXP025_DIALOG)]
        self.assertEqual(ids_025, [t.sample_id for t in self.all_targets])

    def test_resilient_runner_propagates_launch_interval_and_cooldown(self):
        calls = []

        def fake_base(system_prompt, user_prompt, **kwargs):
            calls.append(kwargs)
            return dict(
                returncode=1,
                timed_out=False,
                latency_s=1.2,
                text="",
                usage={},
                response_model=None,
                event_errors=["429 Too Many Requests"],
                raw_events=[],
                stderr="",
                stdout="",
            )

        with patch.object(codex_clean, "_note_rate_limit_cooldown") as mock_cd:
            runner = exp.make_resilient_codex_runner(
                stage_label="test",
                launch_interval_s=12.5,
                rate_limit_cooldown_s=77.0,
                log_every=0,
                base_runner=fake_base,
            )
            resp = runner("sys", "usr", model="gpt-6.2-astra")
            self.assertEqual(calls[0]["min_launch_interval_s"], 12.5)
            mock_cd.assert_called_once_with(77.0)
            self.assertEqual(resp["returncode"], 1)

    def test_auto_resume_recovers_and_stops_on_zero_progress(self):
        done = [0]

        def flaky():
            if done[0] < 2:
                done[0] += 1
                raise RuntimeError("transient outage")
            return {"ok": True}

        with patch.object(exp.time, "sleep"):
            res = exp.run_with_auto_resume("flaky", flaky, lambda: done[0], max_zero_progress_retries=2)
        self.assertEqual(res, {"ok": True})

        def stuck():
            raise RuntimeError("permanent failure")

        with patch.object(exp.time, "sleep"), self.assertRaisesRegex(RuntimeError, "permanent failure"):
            exp.run_with_auto_resume("stuck", stuck, lambda: 5, max_zero_progress_retries=2)

    def test_smoke_end_to_end_reuses_step1a_and_passes_strict_audit(self):
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "027"
            s1a_seen = []

            def mock_step1a(system, prompt, **kwargs):
                batch = json.loads(prompt)
                decisions = []
                for idx, item in enumerate(batch):
                    sid = item["sample_id"]
                    s1a_seen.append(sid)
                    if idx % 2 == 0:
                        decisions.append(
                            dict(sample_id=sid, action="search_memory", people=["Nadia"], keywords=["coffee"])
                        )
                    else:
                        decisions.append(
                            dict(sample_id=sid, action="direct", emotion="neutral", reason="Calm remark.")
                        )
                return dict(
                    returncode=0,
                    timed_out=False,
                    latency_s=0.1,
                    text=encode(decisions),
                    usage={"output_tokens": 10},
                    response_model="mock",
                    event_errors=[],
                    raw_events=[{"type": "turn.completed"}],
                    stderr="",
                    stdout="ok",
                )

            def mock_step1b(system, prompt, **kwargs):
                batch = json.loads(prompt)
                answers = []
                for idx, item in enumerate(batch):
                    sid = item["sample_id"]
                    gold = self.vault.get_gold(sid)
                    if system == round2_cot.PASS_A_SYSTEM_PROMPT:
                        answers.append(dict(sample_id=sid, reason="Earlier context may clarify the tone."))
                    elif system == round2_cot.PASS_B_SYSTEM_PROMPT:
                        wrong = next(e for e in round2_cot.EMOTIONS if e != gold)
                        pred = wrong if idx == 0 else gold
                        answers.append(dict(sample_id=sid, reason="The wording indicates this reaction.", emotion=pred))
                    else:
                        self.assertEqual(system, round2_cot.PASS_C_SYSTEM_PROMPT)
                        self.assertEqual(item["target_emotion"], gold)
                        answers.append(dict(sample_id=sid, reason="The immediate wording aligns smoothly.", emotion=gold))
                return dict(
                    returncode=0,
                    timed_out=False,
                    latency_s=0.1,
                    text=encode(answers),
                    usage={"output_tokens": 20},
                    response_model="mock",
                    event_errors=[],
                    raw_events=[{"type": "turn.completed"}],
                    stderr="",
                    stdout="ok",
                )

            report = exp.run_smoke_30(
                out_dir,
                smoke_n=6,
                step1a_batch_size=3,
                pass_a_batch_size=3,
                pass_b_batch_size=3,
                pass_c_batch_size=3,
                workers=2,
                launch_interval_s=0.0,
                step1a_runner=mock_step1a,
                step1b_runner=mock_step1b,
            )
            self.assertEqual(report["smoke_n"], 6)
            self.assertEqual(report["validation"]["rows_validated"], 6)
            self.assertEqual(report["validation"]["strict_format_rate"], 1.0)
            self.assertTrue(report["zero_gold_leakage_verified"])
            self.assertEqual(len(s1a_seen), 6)
            # Re-running Step 1a with limit=6 must hit checkpoints and make 0 new calls!
            never = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should resume from checkpoint"))
            resumed = exp.run_step1a_missing(out_dir, limit=6, batch_size=3, workers=2, runner=never)
            self.assertEqual(resumed["selected"], 6)

    def test_merge_9638_preserves_024_and_canonical_order(self):
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "027"
            exp.ensure_frozen_protocol_copies(out_dir)
            # Build 6,762 lightweight valid direct SFT rows in 024 exact schema
            path_6762 = out_dir / "sft_recognizer_6762.jsonl"
            with path_6762.open("w", encoding="utf-8") as stream:
                for t in self.missing_targets:
                    sid = t.sample_id
                    gold = self.vault.get_gold(sid)
                    fold = self.manifest["fold_of_sample"][sid]
                    reason = "The speaker responds in a clear conversational manner."
                    user = {"local_dialogue": [], "target": t.actor_input()}
                    msgs = [
                        {"role": "system", "content": round2_cot.SFT_SYSTEM_PROMPT},
                        {"role": "user", "content": encode(user)},
                        {"role": "assistant", "content": encode({"reason": reason, "emotion": gold})},
                    ]
                    row = {
                        "sample_id": sid,
                        "fold": fold,
                        "season": t.season,
                        "episode": t.episode,
                        "searched": False,
                        "query_source": "step1a_v2",
                        "cot_source": "blind_correct",
                        "gold_emotion": gold,
                        "blind_emotion": gold,
                        "blind_correct": True,
                        "search_reason": None,
                        "final_reason": reason,
                        "est_total_chars": len(encode(msgs)),
                        "messages": msgs,
                    }
                    stream.write(encode(row) + "\n")

            summary = exp.merge_and_validate_9638(out_dir)
            self.assertEqual(summary["total"], 9638)
            self.assertEqual(summary["validation"]["rows_validated"], 9638)
            self.assertEqual(summary["validation"]["strict_format_rate"], 1.0)
            self.assertEqual(summary["by_source"]["024_reused"]["total"], 2876)
            self.assertEqual(summary["by_source"]["027_new"]["total"], 6762)
            self.assertEqual(summary["by_exp014"]["014_positive"]["total"], 1438)
            self.assertEqual(summary["by_exp014"]["014_negative"]["total"], 8200)
            merged_rows = list(jsonl_rows(out_dir / "sft_recognizer_9638.jsonl"))
            self.assertEqual([r["sample_id"] for r in merged_rows], [t.sample_id for t in self.all_targets])
            rows_024 = {r["sample_id"]: r for r in jsonl_rows(exp.EXP024_DIR / "sft_recognizer_2876.jsonl")}
            for row in merged_rows:
                if row["sample_id"] in rows_024:
                    self.assertEqual(row, rows_024[row["sample_id"]])


if __name__ == "__main__":
    unittest.main()
