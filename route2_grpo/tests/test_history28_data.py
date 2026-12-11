import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from route2_grpo.history28.data import check_inputs, local_primary, read_votes, reconstruct
from route2_grpo.history28.preflight import local_targets


class HistoryDataTest(unittest.TestCase):
    def test_prefix_excludes_headings_future_and_other_scenes(self):
        events = [({"type": "scene"}, "Spoiler")]
        for i in range(1, 16):
            events.append(({"type": "dialogue", "line_no": 2 * i, "utterance_id": i}, f"A: {i}"))
            events.append(({"type": "action", "line_no": 2 * i + 1}, f"Action {i}"))
        script = {
            "S01E01_sc01": [({"type": "scene"}, "Title only")],
            "S01E01_sc02": events,
            "S01E01_sc03": [({"type": "dialogue", "line_no": 32, "utterance_id": 16}, "B: Next")],
        }
        scenes, targets, counts = reconstruct(script, {"S01E01_sc02_U14", "S01E01_sc03_U16"})
        self.assertEqual(counts["skipped_empty_scenes"], 1)
        self.assertEqual([scene["order"] for scene in scenes], [0, 1])
        self.assertEqual(scenes[0]["lines"][0], "A: 1")
        self.assertEqual(targets["S01E01_sc02_U14"]["context"], scenes[0]["lines"][1:26])
        self.assertEqual(targets["S01E01_sc03_U16"]["context"], [])
        events.reverse()
        with self.assertRaisesRegex(ValueError, "out of order"):
            reconstruct(script, set())

    def test_votes_are_projected_and_parity_allows_only_names(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "rows.jsonl"
            vote = {
                "id": "u", "local": {"sol": {"primary": "anger"}}, "sources": ["ignored"],
                "history": {"sol": {"primary": "joy"}, "gemini": {"primary": "abstain"}},
            }
            path.write_text(json.dumps(vote) + "\n")
            self.assertEqual(read_votes(path, ["joy", "anger"]),
                             {"u": {"id": "u", "sol": "joy", "sol_local": "anger", "gemini": None}})
            path.write_text((json.dumps(vote) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate ID"):
                read_votes(path, ["joy", "anger"])
            old = {"id": "u", "input": {"target": "MNCA: Hi.", "preceding_lines": ["PHOE: Hey!"]}}
            path.write_text(json.dumps(old) + "\n")
            row = {"id": "u", "target": "CLARA: Hi.", "context": ["TESS: Hey!"]}
            self.assertEqual(check_inputs(path, [row])["names_only"], 1)
            row["context"].append("Extra line")
            with self.assertRaisesRegex(ValueError, "context difference"):
                check_inputs(path, [row])

    def test_missing_or_abstaining_sol_local_never_uses_gemini(self):
        labels = ["joy", "anger"]
        for sol in (None, {}, {"primary": "abstain"}, {"primary": None}):
            row = {"id": "u", "local": {"sol": sol, "gemini": {"primary": "anger"}}}
            self.assertIsNone(local_primary(row, labels))
        self.assertIsNone(local_primary({"id": "u"}, labels))
        self.assertEqual(local_targets(None, [{"id": "a", "sol_local": "joy"},
                                              {"id": "b", "sol_local": None},
                                              {"id": "c", "sol_local": "abstain"}], labels),
                         {"a": 0, "b": None, "c": None})

    def test_original_inventory_join_uses_id_and_checks_history(self):
        from hashlib import sha256
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "058" / "data"
            data.mkdir(parents=True)
            rel = Path("Friends_history_051_057/train/votes.jsonl")
            (root / rel).parent.mkdir(parents=True)
            ballots = [{"id": uid, "local": {"sol": {"primary": label}},
                        "history": {"sol": {"primary": "joy"}, "gemini": {"primary": "anger"}}}
                       for uid, label in [("b", "abstain"), ("a", "anger")]]
            raw = "".join(json.dumps(row) + "\n" for row in ballots).encode()
            (root / rel).write_bytes(raw)
            (data / "manifest.json").write_text(json.dumps({"source_sha256": {str(rel): sha256(raw).hexdigest()}}))
            votes = [{"id": "a", "sol": "joy"}, {"id": "b", "sol": "joy"}]
            self.assertEqual(local_targets(data, votes, ["joy", "anger"]), {"a": 1, "b": None})
            votes[0]["sol"] = "anger"
            with self.assertRaisesRegex(ValueError, "history labels"):
                local_targets(data, votes, ["joy", "anger"])
