"""Direct Writer and Retriever turns using a minimal Qwen3 template fixture."""

import json
import unittest

from route2_grpo.history28.actions import parse_completion, prompt_ids, sft_tokens


SCENE = {"lines": ["Pat: I forgot!", "(Kim looks away.)", "Kim: You promised."]}
ROW = {"context": SCENE["lines"][:-1], "target": SCENE["lines"][-1]}
SUMMARY = "Pat forgot a promise. Kim reminds Pat of it."
SEARCH = '{"action":"search_memory","people":["Kim","Pat"],"keywords":["promise"]}'
END = "<|im_end|>"
EMPTY = "<think>\n\n</think>\n\n"


class Template:
    eos_token_id = 0
    prefix = EMPTY

    def encode(self, text):
        return list(map(ord, text.replace(END, "\x00")))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids)).replace("\x00", END)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if not tokenize or enable_thinking is not False:
            raise AssertionError("Expected tokenized input with thinking disabled")
        self.messages = messages
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}{END}\n" for m in messages[:2])
        text += "<|im_start|>assistant\n"
        if add_generation_prompt:
            text += self.prefix
        else:
            text += EMPTY + messages[-1]["content"] + END + "\n"
        return self.encode(text)


class ActionTests(unittest.TestCase):
    def test_only_admissible_fields_enter_the_prompt_without_truncation(self):
        tok = Template()
        long_scene = {"lines": [*SCENE["lines"], "Pat: " + "yes " * 2000, "Kim: Fine."]}
        for role, fields in (("writer", long_scene), ("retriever", ROW), ("retriever", dict(ROW, context=[]))):
            row = dict(fields, id="hidden_id", future="hidden_scene", sol="hidden_label",
                       sol_local="hidden_local", reason="hidden_note", gemini="hidden_vote")
            prompt = prompt_ids(tok, role, row)
            self.assertEqual([m["role"] for m in tok.messages], ["system", "user"])
            self.assertEqual(json.loads(tok.messages[-1]["content"]), fields)
            self.assertNotIn("hidden_", tok.decode(prompt))

    def test_only_action_and_one_eos_are_supervised(self):
        tok = Template()
        for role, row, final, action in (
            ("writer", SCENE, SUMMARY, SUMMARY),
            ("writer", SCENE, "SKIP", "SKIP"),
            ("retriever", ROW, SEARCH, json.loads(SEARCH)),
            ("retriever", ROW, "SKIP", {"action": "SKIP"}),
        ):
            with self.subTest(role=role, final=final):
                prompt, target = sft_tokens(tok, role, row, final)
                self.assertEqual(tok.messages[-1], {"role": "assistant", "content": final})
                self.assertTrue(tok.decode(prompt).endswith(EMPTY))
                self.assertEqual(tok.decode(target), final + END)
                self.assertEqual(prompt, prompt_ids(tok, role, row))
                self.assertEqual(parse_completion(tok, target, role), {"final": final, "action": action})

    def test_reject_thinking_and_incomplete_or_multiple_actions(self):
        tok = Template()
        for role in ("writer", "retriever"):
            for text in ("<think>x</think>SKIP" + END, EMPTY + "SKIP" + END,
                         "SKIP", "SKIP" + END + END, "SKIP\nSKIP" + END, END):
                with self.subTest(role=role, text=text), self.assertRaises(ValueError):
                    parse_completion(tok, tok.encode(text), role)

    def test_reject_template_without_prefilled_empty_block(self):
        tok = Template()
        tok.prefix = ""
        for role, row in (("writer", SCENE), ("retriever", ROW)):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "empty thinking block"):
                prompt_ids(tok, role, row)
