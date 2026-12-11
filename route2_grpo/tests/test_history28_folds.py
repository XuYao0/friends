import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from route2_grpo.history28.preflight import load_reader_aux, reward_folds


class RewardFoldTests(unittest.TestCase):
    def test_folds_keep_episodes_intact_and_ignore_labels_and_input_order(self):
        questions = [
            {"id": f"episode{ep}_U{n}", "episode": f"episode{ep}"}
            for ep, size in enumerate((5, 5, 4, 3, 2, 2))
            for n in range(size)
        ]
        folds = reward_folds(questions)
        self.assertEqual(folds, reward_folds([dict(r, sol="changed") for r in reversed(questions)]))
        self.assertEqual(Counter(folds.values()), {"A": 7, "B": 7, "C": 7})
        for ep in {r["episode"] for r in questions}:
            self.assertEqual(len({folds[r["id"]] for r in questions if r["episode"] == ep}), 1)

    def test_shared_reader_questions_join_by_id_and_only_expose_dialogue(self):
        aux, votes = [], []
        for n in range(339):
            episode = f"E{n % 45:02d}"
            uid = f"{episode}_U{n}"
            aux.append(dict(id=uid, episode=episode, order=n, context=[], target="Hi.", reference="hidden"))
            votes.append(dict(id=uid, sol=["anger", "joy"][n % 2], sol_local="neutral", gemini="neutral"))
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            for filename, items in (("test.jsonl", aux), ("test_labels.jsonl", reversed(votes))):
                (data / filename).write_text("".join(json.dumps(r) + "\n" for r in items))
            rows, targets = load_reader_aux(data, ["anger", "joy"], [])
            self.assertEqual(rows[0], {k: v for k, v in aux[0].items() if k != "reference"})
            self.assertEqual(targets[aux[1]["id"]], 1)
            with self.assertRaisesRegex(ValueError, "episode split"):
                load_reader_aux(data, ["anger", "joy"], [dict(id="E00_other", episode="E00")])
