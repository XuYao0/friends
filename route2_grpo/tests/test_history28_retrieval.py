"""Small, label-free fixtures for the history28 retrieval contract."""
import unittest

from route2_grpo.history28.retrieval import (
    Index, blocks, cards_from_choices, fixed_query, future_groups, parse_query, static_choice,
)


def scene(i, *lines, episode="train"):
    return {"id": f"s{i}", "episode": episode, "order": i, "lines": list(lines)}


def question(i, target="ticket", context=()):
    return {"id": f"q{i}", "episode": "train", "order": i, "target": target, "context": list(context)}


class ExtractTests(unittest.TestCase):
    def test_spread_contiguous_verbatim_and_bounded(self):
        lines = [f"Clara: line {i}." for i in range(60)]
        source = scene(0, *lines)
        options = blocks(source)
        self.assertEqual(len(options), 8)
        self.assertEqual(options, blocks(source))
        self.assertIn(lines[0], options[0])
        self.assertIn(lines[-1], options[-1])
        self.assertTrue(any(lines[25] in text for text in options))
        for text in options:
            self.assertIn(text, "\n".join(lines))
            self.assertLessEqual(len(text.splitlines()), 3)
            self.assertLessEqual(len(text), 420)
        self.assertEqual(blocks(scene(1, "x" * 800, "Clara: end.")), ["x" * 420, "Clara: end."])

    def test_empty_and_static_choice(self):
        empty = scene(0, " ", "\t")
        self.assertEqual(blocks(empty), [])
        self.assertEqual(static_choice(empty), -1)
        source = scene(1, "Oh", "yeah", "ok", "Clara: secret concert tickets", "well")
        picked = blocks(source)[static_choice(source)]
        self.assertIn("secret concert tickets", picked)
        self.assertEqual(cards_from_choices([empty, source]),
                         [{"id": "s1", "order": 1, "text": picked}])
        self.assertEqual(static_choice(scene(2, "yes")), 0)

    def test_exact_choice_map_and_unique_input(self):
        a, b = scene(0, "a"), scene(1, "b")
        self.assertEqual(cards_from_choices([a, b], {"s0": -1, "s1": 0}),
                         [{"id": "s1", "order": 1, "text": "b"}])
        for bad in ({}, {"s0": 0, "s1": 0}, {"s0": -2}, {"s0": 1}, {"s0": True}, {"s0": 0.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cards_from_choices([a], bad)
        for duplicate in [dict(b, order=0), dict(b, id="s0")]:
            with self.assertRaises(ValueError):
                cards_from_choices([a, duplicate])


class RetrievalTests(unittest.TestCase):
    def test_model_output_and_local_only_query(self):
        self.assertEqual(parse_query("  Clara, CALEB clara beach taxi hotel ticket train "),
                         "clara caleb beach taxi hotel ticket")
        for raw in ("", "  ", "SKIP", "Skip garage", ".*", "x|y", "query: X", "1",
                    "a\nprint('x')", "<tool>", None, "a" * 10000):
            self.assertEqual(parse_query(raw), "")
        row = question(3, "Clara: How is the ticket?", ["Nolan: Yeah, lost my ticket."])
        self.assertEqual(fixed_query(row), "clara ticket nolan lost")
        self.assertEqual(fixed_query(dict(row, gold="ignored", history=["else"])), fixed_query(row))

    def test_overlap_then_recency_and_literal_words(self):
        sources = [scene(0, "Clara TICKET"), scene(1, "ticket ticket ticket"),
                   scene(2, "Clara"), scene(3, "tickets ticketing"), scene(4, "ticket Clara")]
        idx = Index(list(reversed(cards_from_choices(sources))))
        row = question(4)
        self.assertEqual([c["order"] for c in idx.search(row, "TICKET, ticket Clara")], [0, 2, 1])
        self.assertEqual([c["order"] for c in idx.search(row, "ticket", k=1)], [1])
        for q in ("", "skip", "tick", "ticket.*", "concert"):
            self.assertEqual(idx.search(row, q), [])

    def test_all_controls_invariant_to_current_and_future(self):
        row = question(11)
        sources = [scene(i, "Clara ticket") for i in range(0, 11, 2)]
        prefix = Index(cards_from_choices(sources))
        extended = Index(cards_from_choices(sources + [scene(11, "ticket"), scene(12, "ticket")]))
        self.assertEqual([c["order"] for c in extended.recent(row)], [10, 8, 6])
        for method, args in (("recent", ()), ("random", ()), ("search", ("ticket",))):
            run = getattr(extended, method)
            self.assertEqual(run(row, *args), getattr(prefix, method)(row, *args))
            self.assertEqual(run(row, *args, k=0), [])
            self.assertEqual(run(question(0), *args), [])
            hits = run(row, *args, k=100)
            self.assertEqual(sorted(c["order"] for c in hits), list(range(0, 11, 2)))

    def test_writer_pairs_use_only_earlier_training_sources_and_future_train_questions(self):
        scenes = [scene(0, "ticket"), scene(1, "ticket", episode="test"), scene(2, "hotel"),
                  scene(3, "ticket"), scene(10, "ticket")]
        rows = [question(i) for i in range(3, 11)]
        groups = future_groups(scenes, rows, limit=3)
        self.assertEqual(set(groups), {"s0", "s3"})
        for sid, group in groups.items():
            self.assertEqual(len({r["id"] for r in group}), 3)
            self.assertTrue(all(r["order"] > int(sid[1:]) for r in group))
        self.assertEqual(groups, future_groups(scenes[::-1], rows[::-1], limit=3))
        polluted = [dict(r, gold="hotel", nominated_scene="s2") for r in rows]
        self.assertEqual({k: [r["id"] for r in v] for k, v in groups.items()},
                         {k: [r["id"] for r in v] for k, v in future_groups(scenes, polluted, limit=3).items()})
        self.assertEqual(future_groups(scenes, rows, limit=0), {})
        self.assertEqual(future_groups(scenes, []), {})


if __name__ == "__main__":
    unittest.main()
