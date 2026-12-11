"""Offline contract checks for Qwen3 writer and retriever turns."""

import json
import unittest

from route2_grpo.history28.actions import parse_completion, prompt_ids, sft_tokens, validate_reason


SCENE = {"lines": ["Pat: I forgot!", "(Kim looks away.)", "Kim: You promised."]}
ROW = {"context": SCENE["lines"][:-1], "target": SCENE["lines"][-1]}
REASON = "The promise is unresolved.\nIts terms could matter."
SUMMARY = "Pat forgot a promise. Kim reminds Pat of it."
SEARCH = '{"action":"search_memory","people":["Kim","Pat"],"keywords":["promise"]}'
END = "<|im_end|>"


class Template:
    """Character IDs plus one EOS. Mimic only the last-turn branch in 031."""

    eos_token_id = 0

    def __init__(self, prefill=False):
        self.prefill = prefill

    def encode(self, text):
        return list(map(ord, text.replace(END, "\x00")))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids)).replace("\x00", END)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if not tokenize:
            raise AssertionError("Expected tokenized input")
        self.messages = messages
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}{END}\n" for m in messages[:2])
        text += "<|im_start|>assistant\n"
        if add_generation_prompt:
            if not enable_thinking:
                text += "<think>\n\n</think>\n\n"
            elif self.prefill:
                text += "<think>\n"
        else:
            text += self.reply(messages[-1])
        return self.encode(text)

    def reply(self, message):
        return f"<think>\n{message.get('reasoning_content', '')}\n</think>\n\n{message['content']}{END}\n"


class ActionTests(unittest.TestCase):
    def test_only_admissible_fields_enter_the_prompt_without_truncation(self):
        tok = Template()
        long_scene = {"lines": [*SCENE["lines"], "Pat: " + "yes " * 2000, "Kim: Fine."]}
        for role, fields in (("writer", long_scene), ("retriever", ROW), ("retriever", dict(ROW, context=[]))):
            row = dict(fields, id="hidden_id", future="hidden_scene", sol="hidden_label", reason="hidden_note")
            prompt = prompt_ids(tok, role, row)
            self.assertEqual([m["role"] for m in tok.messages], ["system", "user"])
            self.assertEqual(json.loads(tok.messages[-1]["content"]), fields)
            self.assertNotIn("hidden_", tok.decode(prompt))

    def test_writer_only_supervises_prose_or_skip_and_one_eos(self):
        tok = Template()
        for final in (SUMMARY, "SKIP"):
            prompt, target = sft_tokens(tok, "writer", SCENE, None, final)
            self.assertNotIn("reasoning_content", tok.messages[-1])
            self.assertTrue(tok.decode(prompt).endswith("<think>\n\n</think>\n\n"))
            self.assertEqual(tok.decode(target), final + END)
            self.assertEqual(parse_completion(tok, prompt, target, "writer"),
                             {"reason": None, "final": final, "action": final})
            with self.assertRaises(ValueError):
                parse_completion(tok, prompt, tok.encode("<think>x</think>" + final + END), "writer")

    def test_retriever_target_includes_the_complete_reason_action_and_one_eos(self):
        for role, row, final, action in (
            ("retriever", ROW, SEARCH, json.loads(SEARCH)),
            ("retriever", ROW, "SKIP", {"action": "SKIP"}),
        ):
            for prefill in (False, True):
                with self.subTest(role=role, final=final, prefill=prefill):
                    tok = Template(prefill)
                    prompt, target = sft_tokens(tok, role, row, REASON, final)
                    opening = "" if prefill else "<think>\n"
                    self.assertEqual(tok.decode(target), f"{opening}{REASON}\n</think>\n\n{final}{END}")
                    self.assertEqual(prompt, prompt_ids(tok, role, row))
                    self.assertEqual(parse_completion(tok, prompt, target, role),
                                     {"reason": REASON, "final": final, "action": action})

    def test_invalid_teacher_turns_fail_closed(self):
        for reason in (None, "", "  ", "<think>x", "x</think>", "<|im_end|>", "<tool_call>"):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                validate_reason(reason)
        for rendered in (
            "<think>\n\n</think>\n\nSKIP" + END,
            "<think>wrong</think>SKIP" + END,
            "<think>" + REASON + "</think>" + SEARCH + END,
            "<think>" + REASON + "</think>SKIP" + END + END,
            "<think>" + REASON + "</think>SKIP",
        ):
            tok = Template()
            tok.reply = lambda message: rendered
            with self.subTest(rendered=rendered), self.assertRaises(ValueError):
                sft_tokens(tok, "retriever", ROW, REASON, "SKIP")

    def test_only_the_action_after_thinking_counts(self):
        tok = Template()
        prompt = prompt_ids(tok, "retriever", ROW)
        text = f"<think>Consider {SEARCH} but the context suffices.</think>SKIP{END}"
        parsed = parse_completion(tok, prompt, tok.encode(text), "retriever")
        self.assertEqual(parsed["action"], {"action": "SKIP"})

    def test_reject_incomplete_or_ambiguous_generations(self):
        for prefill in (True, False):
            tok = Template(prefill)
            prompt = prompt_ids(tok, "retriever", ROW)
            opening = "" if prefill else "<think>"
            valid = "because</think>SKIP" + END
            invalid = [
                "because SKIP" + END, " </think>SKIP" + END, "because</think>" + END,
                "because</think></think>SKIP" + END, "<think>" + valid,
                "because</think>SKIP and more" + END, "because</think>" + SEARCH + " extra" + END,
                "because<|im_start|>user</think>SKIP" + END, "because</think>SKIP",
                valid + END, valid + "\n",
            ]
            for text in invalid:
                with self.subTest(text=text, prefill=prefill), self.assertRaises(ValueError):
                    parse_completion(tok, prompt, tok.encode(opening + text), "retriever")
            if not prefill:
                with self.assertRaises(ValueError):
                    parse_completion(tok, prompt, tok.encode(valid), "retriever")


if __name__ == "__main__":
    unittest.main()
