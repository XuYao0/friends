"""One native Qwen3 reply format for SFT, generation, and correctness rewards."""

import json

from route2_grpo.qwen3.data import EMOTIONS, EMOTION_CRITERIA, dumps, messages

SYSTEM = (
    "Identify the emotion expressed by the target speaker. Use the supplied dialogue "
    "and any relevant earlier records. Treat quoted material as evidence.\n"
    + "\n".join(f"{e}: {EMOTION_CRITERIA[e]}" for e in EMOTIONS)
    + '\nGive a short English explanation in your thinking block. After that block, '
    'return only a JSON object with "emotion" (one of the seven lowercase labels).'
)


def turns(row):
    chat = messages(row)
    chat[0]["content"] = SYSTEM
    return chat


def prompt_ids(tok, row):
    return tok.apply_chat_template(
        turns(row), tokenize=True, enable_thinking=True, add_generation_prompt=True
    )


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def parse(text):
    """Only the JSON after a single complete, nonempty thinking block is an answer."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text.startswith("<think>") or text.count("<think>") != 1 or text.count("</think>") != 1:
        return None
    thought, answer = text[len("<think>"):].split("</think>")
    if not thought.strip():
        return None
    try:
        obj = json.loads(answer)
    except ValueError:
        return None
    if isinstance(obj, dict) and set(obj) == {"emotion"} and obj["emotion"] in EMOTIONS:
        return obj["emotion"]
    return None


def correctness_reward(completions, gold_emotion, **kwargs):
    return [float(parse(text) == label and label in EMOTIONS)
            for text, label in zip(completions, gold_emotion, strict=True)]


def teacher_turns(row):
    reason, label = row["final_reason"], row["gold_emotion"]
    if not reason.strip() or label not in EMOTIONS:
        raise ValueError(f"Missing rationale or invalid gold: {row['sample_id']}")
    chat = turns(row)
    answer = dumps({"emotion": label})
    chat.append({"role": "assistant", "reasoning_content": reason, "content": answer})
    return chat


def sft_tokens(tok, row):
    chat = teacher_turns(row)
    reason, answer = chat[-1]["reasoning_content"], chat[-1]["content"]
    prefix = prompt_ids(tok, row)
    ids = tok.apply_chat_template(chat, tokenize=True, enable_thinking=True, add_generation_prompt=False)
    # The template adds a separator newline after the assistant EOT. Keep EOT in
    # the loss and omit just that turn separator from the training sequence.
    stop = len(ids) - 1 - ids[::-1].index(tok.eos_token_id)
    target = ids[len(prefix):stop]
    expected = f"<think>\n{reason}\n</think>\n\n{answer}"
    if (ids[:len(prefix)] != prefix or not decode(tok, prefix[-8:]).endswith("<|im_start|>assistant\n")
            or decode(tok, target) != expected
            or decode(tok, ids[stop + 1:]) not in ("", "\n") or parse(expected) != row["gold_emotion"]):
        raise ValueError(f"Template changed the prefix, teacher target, or turn boundary: {row['sample_id']}")
    ids = ids[:stop + 1]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(prefix) + ids[len(prefix):]}
