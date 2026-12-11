"""Teacher action isolation and training-split guards."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from route2_grpo.history28.supervision import load_teachers


class SupervisionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.train = [
            dict(id="S01E01_sc01_U1", episode="S01E01", order=0, context=[], target="A: Again?"),
            dict(id="S01E01_sc02_U2", episode="S01E01", order=1, context=[], target="A: Hi!"),
        ]
        self.scenes = [
            dict(id="S01E01_sc01", episode="S01E01", order=0, lines=["A: Again?", "B: A reply."]),
            dict(id="S01E01_sc02", episode="S01E01", order=1, lines=["A: Hi!"]),
            dict(id="S01E02_sc01", episode="S01E02", order=2, lines=["A: Held out."]),
        ]
        self.writer = [
            dict(id=self.scenes[0]["id"], final="A reacts to a repeated event."),
            dict(id=self.scenes[1]["id"], final="SKIP", reason=None),
        ]
        self.retriever = [
            dict(id=self.train[0]["id"], reason=None,
                 final='{"action":"search_memory","people":["A"],"keywords":["prior event"]}'),
            dict(id=self.train[1]["id"], reason="Archived explanation.", final="SKIP"),
        ]
        self.freeze()

    def freeze(self):
        for name, files in (("manifest.json", {"train": self.train, "scenes": self.scenes}),
                            ("teachers.json", {"writer_sft": self.writer, "retriever_sft": self.retriever})):
            hashes = {}
            for stem, rows in files.items():
                path = self.data / f"{stem}.jsonl"
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                hashes[path.name] = sha256(path.read_bytes()).hexdigest()
            (self.data / name).write_text(json.dumps({"output_sha256": hashes}), encoding="utf-8")

    def test_action_only_even_when_archived_explanation_exists(self):
        for role, rows in (("writer", self.writer), ("retriever", self.retriever)):
            actions = load_teachers(self.data, role)
            self.assertEqual(list(actions.values()), [{"id": r["id"], "final": r["final"]} for r in rows])

    def test_reject_wrong_training_scope_even_with_refreshed_manifest(self):
        self.writer[0]["id"] = self.scenes[2]["id"]
        self.retriever.pop()
        self.freeze()
        for role in ("writer", "retriever"):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "training"):
                load_teachers(self.data, role)

    def test_reject_changed_sources_and_malformed_actions(self):
        (self.data / "writer_sft.jsonl").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_teachers(self.data, "writer")
        self.writer[0]["final"] = "<think>x</think>SKIP"
        self.retriever[0]["final"] = '{"action":"search_memory","emotion":"joy"}'
        self.freeze()
        for role in ("writer", "retriever"):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "invalid"):
                load_teachers(self.data, role)

    def test_reject_duplicate_ids_and_extra_fields(self):
        self.writer.append(self.writer[0])
        self.retriever[0]["sol_local"] = "anger"
        self.freeze()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_teachers(self.data, "writer")
        with self.assertRaisesRegex(ValueError, "expected only"):
            load_teachers(self.data, "retriever")
