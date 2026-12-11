import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from route2_grpo.history28.supplement import export, import_answers, load_teachers


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class SupplementTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = root = Path(tmp.name)
        self.work = root / "packet"
        self.answers = root / "answers.jsonl"
        self.first, self.second = "S01E01_sc01", "S01E01_sc02"
        self.train = [
            {"id": self.first + "_U1", "episode": "S01E01", "order": 0, "context": [], "target": "A: Again?"},
            {"id": self.second + "_U2", "episode": "S01E01", "order": 1, "context": [], "target": "A: Hi!"},
        ]
        self.scenes = [
            {"id": self.first, "episode": "S01E01", "order": 0, "lines": ["A: Again?", "B: Future reply."]},
            {"id": self.second, "episode": "S01E01", "order": 1, "lines": ["A: Hi!"]},
            {"id": "S01E02_sc01", "episode": "S01E02", "order": 2, "lines": ["A: Held out."]},
        ]
        self.writer = [{"id": self.first, "final": "A reacts to a repeated event.", "reason": None},
                       {"id": self.second, "final": "SKIP", "reason": None}]
        self.retriever = [
            {"id": self.train[0]["id"], "reason": None,
             "final": '{"action":"search_memory","people":["A"],"keywords":["prior event"]}'},
            {"id": self.train[1]["id"], "reason": "A simply says hello.", "final": "SKIP"},
        ]
        self.freeze()

    def freeze(self):
        for name, files in (("manifest.json", {"train": self.train, "scenes": self.scenes}),
                            ("teachers.json", {"writer_sft": self.writer, "retriever_sft": self.retriever})):
            hashes = {}
            for stem, rows in files.items():
                path = self.data / f"{stem}.jsonl"
                write(path, rows)
                hashes[path.name] = sha256(path.read_bytes()).hexdigest()
            (self.data / name).write_text(json.dumps({"output_sha256": hashes}), encoding="utf-8")

    def packet(self, role):
        count = export(self.data, role, self.work)
        questions = read(self.work / "questions.jsonl")
        self.assertEqual(count, len(questions))
        replies = [{"qid": q["qid"], "action": q["action"], "reason": "Grounded explanation."}
                   for q in reversed(questions)]
        write(self.answers, replies)
        return questions, replies

    def test_retriever_projects_local_input_and_preserves_known_reason(self):
        with self.assertRaisesRegex(ValueError, "1 missing"):
            load_teachers(self.data, "retriever")
        (q,), _ = self.packet("retriever")
        self.assertEqual(q, {"qid": q["qid"], "action": "SEARCH", "context": [], "target": "A: Again?"})
        self.assertNotIn("S01", q["qid"])
        self.assertEqual(import_answers(self.data, "retriever", self.work, self.answers), 1)
        merged = list(load_teachers(self.data, "retriever").values())
        self.assertEqual(merged, [{**self.retriever[0], "reason": "Grounded explanation."}, self.retriever[1]])
        self.assertEqual(read(self.data / "retriever_sft.jsonl"), self.retriever)
        with self.assertRaises(FileExistsError):
            import_answers(self.data, "retriever", self.work, self.answers)
        path = self.data / "retriever_reasons.jsonl"
        [row] = read(path)
        write(path, [{**row, "id": self.train[1]["id"]}])
        with self.assertRaisesRegex(ValueError, "existing reasons"):
            load_teachers(self.data, "retriever")

    def test_writer_uses_original_actions_without_supplements(self):
        self.assertEqual(list(load_teachers(self.data, "writer").values()), self.writer)
        with self.assertRaisesRegex(ValueError, "Only Retriever"):
            export(self.data, "writer", self.work)
        with self.assertRaisesRegex(ValueError, "Only Retriever"):
            import_answers(self.data, "writer", self.work, self.answers)

    def test_retriever_integrity_after_join(self):
        self.packet("retriever")
        import_answers(self.data, "retriever", self.work, self.answers)
        path = self.data / "retriever_reasons.jsonl"
        rows = read(path)
        rows[0]["reason"] = "Changed after import."
        write(path, rows)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_teachers(self.data, "retriever")

    def test_reject_bad_replies_before_writing_any_rows(self):
        _, (a,) = self.packet("retriever")
        invalid = [[], [a, a], [{**a, "qid": "wrong"}], [{**a, "label": "anger"}],
                   [{**a, "action": "SKIP"}]]
        invalid.extend([{**a, "reason": bad}] for bad in [None, " ", "</think>", "<|im_end|>"])
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                write(self.answers, rows)
                import_answers(self.data, "retriever", self.work, self.answers)
            self.assertFalse((self.data / "retriever_reasons.jsonl").exists())

    def test_reject_changed_question_and_stale_action(self):
        (q,), _ = self.packet("retriever")
        path = self.work / "questions.jsonl"
        write(path, [{**q, "context": ["Future reply."]}])
        with self.assertRaisesRegex(ValueError, "modified packet"):
            import_answers(self.data, "retriever", self.work, self.answers)
        write(path, [q])
        self.retriever[0]["final"] = self.retriever[0]["final"].replace("prior event", "new query")
        self.freeze()
        with self.assertRaisesRegex(ValueError, "stale"):
            import_answers(self.data, "retriever", self.work, self.answers)

    def test_reject_wrong_training_scope_even_with_refreshed_manifest(self):
        self.writer[0]["id"] = self.scenes[2]["id"]
        self.retriever.pop()
        self.freeze()
        for role in ("writer", "retriever"):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "training"):
                load_teachers(self.data, role)
        write(self.data / "train.jsonl", self.train[:1])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            export(self.data, "retriever", self.work)
