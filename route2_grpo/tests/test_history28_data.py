import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from route2_grpo.history28.data import check_inputs, read_votes, reconstruct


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
            self.assertEqual(read_votes(path, ["joy"]), {"u": {"id": "u", "sol": "joy", "gemini": None}})
            path.write_text((json.dumps(vote) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate ID"):
                read_votes(path, ["joy"])
            old = {"id": "u", "input": {"target": "MNCA: Hi.", "preceding_lines": ["PHOE: Hey!"]}}
            path.write_text(json.dumps(old) + "\n")
            row = {"id": "u", "target": "CLARA: Hi.", "context": ["TESS: Hey!"]}
            self.assertEqual(check_inputs(path, [row])["names_only"], 1)
            row["context"].append("Extra line")
            with self.assertRaisesRegex(ValueError, "context difference"):
                check_inputs(path, [row])
