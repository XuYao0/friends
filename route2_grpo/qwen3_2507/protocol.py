"""Shared model-visible turns, token boundaries and strict completion scoring."""

import json
from dataclasses import dataclass

from route2_grpo.qwen3.data import EMOTIONS, SYSTEM, dumps, messages

DIRECT, REASON, THINK = "instruct_direct", "instruct_reason", "thinking_2507"
FORMATS = {
    DIRECT: 'Return only a JSON object with "emotion" (one of the seven lowercase labels).',
    REASON: SYSTEM.split("\n")[-1],
    THINK: 'Give a short English explanation in your thinking block. After the block return only a JSON object with "emotion" (one of the seven lowercase labels).',
}


def turns(row, mode):
    chat = messages(row)  # Explicit input allowlist shared with 031.
    chat[0]["content"] = SYSTEM.rsplit("\n", 1)[0] + "\n" + FORMATS[mode]
    return chat


@dataclass
class Prefix:
    text: str
    ids: list
    open_think: bool


def prefix(tok, row, mode):
    chat = turns(row, mode)
    text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    opened = text.rstrip().endswith("<think>")
    if opened and mode != THINK:
        raise ValueError("Instruct protocol received a Thinking tokenizer")
    return Prefix(text, ids, opened)


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj


def parse(raw, mode, open_think=False):
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if mode == THINK:
        if open_think and not text.startswith("<think>"):
            text = "<think>" + text
        if not text.startswith("<think>") or text.count("<think>") != 1 or text.count("</think>") != 1:
            return None
        thought, text = text[len("<think>") :].split("</think>")
        if not thought.strip():
            return None
    try:
        obj = json.loads(text, object_pairs_hook=unique_keys)
    except ValueError:
        return None
    keys = {"reason", "emotion"} if mode == REASON else {"emotion"}
    if not isinstance(obj, dict) or obj.keys() != keys or obj["emotion"] not in EMOTIONS:
        return None
    if mode == REASON and not (isinstance(obj["reason"], str) and obj["reason"].strip()):
        return None
    return obj["emotion"]


def reward(raw, gold, mode, open_think):
    return float(gold in EMOTIONS and parse(raw, mode, open_think) == gold)


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def sft_tokens(tok, row, mode):
    p = prefix(tok, row, mode)
    label, reason = row["gold_emotion"], row["final_reason"]
    answer = dumps({"emotion": label})
    assistant = {"role": "assistant", "content": answer}
    if mode == REASON:
        assistant["content"] = dumps({"reason": reason, "emotion": label})
    suffix = assistant["content"]
    if mode == THINK:
        assistant["reasoning_content"] = reason
        suffix = ("" if p.open_think else "<think>\n") + reason + "\n</think>\n\n" + answer
    full = tok.apply_chat_template(
        turns(row, mode) + [assistant], tokenize=False, add_generation_prompt=False
    )
    expected = p.text + suffix + tok.eos_token
    if full not in (expected, expected + "\n"):
        raise ValueError(f"Assistant template changed the teacher text: {row['sample_id']}")
    ids = tok.encode(expected, add_special_tokens=False)
    if (
        ids[: len(p.ids)] != p.ids
        or ids[-1] != tok.eos_token_id
        or decode(tok, ids) != expected
        or decode(tok, ids[len(p.ids) : -1]) != suffix
        or reward(suffix, label, mode, p.open_think) != 1
    ):
        raise ValueError(f"Invalid prefix, supervision boundary or teacher format: {row['sample_id']}")
    return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=[-100] * len(p.ids) + ids[len(p.ids) :])
