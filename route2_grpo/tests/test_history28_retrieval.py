"""Fixtures for structured recall, causal retrieval and writer pairing."""
import json
import unittest

from route2_grpo.history28.retrieval import Index, future_groups, parse_query, parse_summary


def scene(i, *lines, episode="train"):
    return {"id": f"s{i}", "episode": episode, "order": i, "lines": list(lines)}


def question(i):
    return {"id": f"q{i}", "episode": "train", "order": i, "target": "Clara: Huh?", "context": []}


def search(*keywords, people=()):
    return {"action": "search_memory", "people": list(people), "keywords": list(keywords)}


def orders(hits):
    return [c["order"] for c in hits]


class ActionTests(unittest.TestCase):
    def test_059_output_including_people_only(self):
        self.assertEqual(parse_query("  SKIP\n"), {"action": "SKIP"})
        for obj in (search("Paul's watch on the floor", "Clara's evening with Paul",
                           "why Paul left his watch", people=["Clara", "Paul", "Nadia"]),
                    search(people=["Caleb"]), search("what happened to Chi Chi"),
                    search(*["x"] * 6, people=["A", "B", "C", "D"])):
            self.assertEqual(parse_query(json.dumps(obj)), obj)

    def test_invalid_output_is_distinct_from_skipping(self):
        bad = [search(), search(*["a"] * 7), search(people=["a"] * 5), search("  "),
               search(1), dict(search("day"), people="Anna"), dict(search("day"), emotion="joy"),
               {"action": "SKIP"}, {"action": "direct"}, [], None]
        for text in [*map(json.dumps, bad), None, "", "skip", "search Anna", "SKIP\n{}",
                     '{"action":"direct","action":"search_memory","people":["A"],"keywords":[]}',
                     r'{"action":"search_memory","people":[],"keywords":["\u003cthink\u003e"]}']:
            with self.subTest(raw=text), self.assertRaises(ValueError):
                parse_query(text)

    def test_free_summary_or_bare_skip(self):
        prose = "Nadia decides to skip the party.\nClara doesn't know why."
        self.assertEqual(parse_summary(f"  {prose}\n"), prose)
        self.assertEqual(parse_summary("SKIP"), "SKIP")
        for raw in (None, 0, "", "  ", "123", "跳过", "Clara 开心。", "SKIP.", "S K I P",
                    "SKIP\nA plan.", "A plan.\nSKIP", "<think>try</think>A plan.",
                    "A plan.<|im_end|>", '{"summary":"A plan."}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_summary(raw)


class RetrievalTests(unittest.TestCase):
    def test_exact_bank_coverage_and_unique_scenes(self):
        a, b = scene(0), scene(1)
        for invalid in ({}, {"s0": ""}, {"s0": "OK", "s1": "SKIP"}, {"s0": -1}):
            with self.assertRaises(ValueError):
                Index([a], invalid)
        for duplicate in (dict(b, id="s0"), dict(b, order=0)):
            with self.assertRaises(ValueError):
                Index([a, duplicate], {s["id"]: "SKIP" for s in (a, duplicate)})

    def test_literal_phrases_parts_people_and_recency(self):
        bank = {"s0": "Paul’s watch went missing.", "s1": "Paul's spare watch.",
                "s2": "Paul called.", "s3": "Paul called Paul.", "s4": "Paula wore watches.",
                "s5": "Mrs. Harlow was here.", "s6": "SKIP"}
        idx = Index([scene(i) for i in reversed(range(7))], bank)
        row = question(7)
        act = search("PAUL'S WATCH", "Paul's watch", people=["Paul"])
        self.assertEqual(orders(idx.search(row, act, k=10)), [0, 1, 3, 2])
        self.assertEqual(orders(idx.search(row, search(people=["Mrs. Harlow"]))), [5])
        self.assertEqual(orders(idx.search(row, search("watch"))), [1, 0])
        for q in (search("watch.*"), search("Paul|Clara"), search("SKIP"), {"action": "SKIP"}):
            self.assertEqual(idx.search(row, q), [])
        self.assertEqual(idx.search(row, act, k=1),
                         [{"id": "s0", "order": 0, "episode": "train", "text": bank["s0"]}])

    def test_only_finished_scenes_and_optional_episode_filter(self):
        scenes = [scene(0, episode="other"), scene(1), scene(2), scene(3), scene(4)]
        bank = {s["id"]: "Lost ticket." for s in scenes}
        row, act = question(3), search("ticket")
        idx = Index(scenes, bank)
        prefix = Index(scenes[:3], {s["id"]: bank[s["id"]] for s in scenes[:3]})
        self.assertEqual(idx.search(row, act), prefix.search(row, act))
        self.assertEqual(orders(idx.search(row, act)), [2, 1, 0])
        self.assertEqual(orders(idx.search(row, act, same_episode=True)), [2, 1])
        self.assertEqual(idx.search(row, act, k=0), [])
        self.assertEqual(idx.search(question(0), act), [])

    def test_single_replacement_matches_rebuild_and_does_not_mutate_bank(self):
        scenes = [scene(0, episode="other"), *[scene(i) for i in range(1, 8)]]
        bank = {"s0": "SKIP", "s1": "Train ticket.", "s2": "Clara got a ticket.",
                "s3": "Clara.", "s4": "Clara's train ticket.", "s5": "SKIP",
                "s6": "Train ticket.", "s7": "SKIP"}
        idx = Index(scenes, bank)
        row, act = question(6), search("train ticket", "Clara's", people=["Clara"])
        original = idx.search(row, act)
        for sid in bank:
            for text in ("SKIP", "Unrelated.", "Clara’s train ticket.", "Tickets for Clara."):
                rebuilt = Index(scenes, {**bank, sid: text})
                for same in (False, True):
                    for k in (1, 3, 20):
                        with self.subTest(scene=sid, text=text, k=k, same_episode=same):
                            self.assertEqual(
                                idx.search(row, act, k, same_episode=same, replace=(sid, text)),
                                rebuilt.search(row, act, k, same_episode=same))
        self.assertEqual(idx.search(row, act), original)
        with self.assertRaises(ValueError):
            idx.search(row, act, replace=("missing", "SKIP"))

    def test_pairs_only_use_full_training_script_and_frozen_training_queries(self):
        scenes = [scene(0, "Long line " * 80 + "ticket"), scene(1, "ticket", episode="test"),
                  scene(2, "Clara: Huh?"), scene(3, "ticket"), scene(10, "ticket")]
        rows = [question(i) for i in range(3, 11)]
        queries = {row["id"]: search("ticket") for row in rows}
        queries["q5"] = {"action": "SKIP"}
        pairs = future_groups(scenes, rows, queries, limit=10)
        self.assertEqual(set(pairs), {"s0", "s3"})
        self.assertEqual({r["order"] for r in pairs["s0"]}, {3, 4, 6, 7, 8, 9, 10})
        self.assertEqual({r["order"] for r in pairs["s3"]}, {4, 6, 7, 8, 9, 10})
        polluted = [dict(r, gold="ticket", nominated_scene="s2") for r in rows]
        subset = future_groups(scenes, rows, queries)
        self.assertEqual(subset, future_groups(scenes[::-1], polluted[::-1], queries))
        self.assertTrue(all(len(group) == 2 for group in subset.values()))
        with self.assertRaises(ValueError):
            future_groups(scenes, rows, {})
        self.assertEqual(future_groups(scenes, rows, queries, limit=0), {})
        self.assertEqual(future_groups(scenes, [], {}), {})


if __name__ == "__main__":
    unittest.main()
