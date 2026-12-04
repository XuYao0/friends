"""Inspect actual model inputs and loss-bearing token IDs, without loading weights."""

from collections import Counter

from route2_grpo.qwen3.data import EMOTIONS
from .protocol import correctness_reward, decode, parse, prompt_ids, sft_tokens, teacher_turns


def inspect(tok, rows):
    counts = Counter()
    shown = set()
    for row in rows:
        item = sft_tokens(tok, row)
        ids, labels = item["input_ids"], item["labels"]
        prefix = prompt_ids(tok, row)
        selected = [token for token in labels if token != -100]
        if (ids[:len(prefix)] != prefix or labels[:len(prefix)] != [-100] * len(prefix)
                or selected != ids[len(prefix):] or selected[-1] != tok.eos_token_id):
            raise ValueError(f"Incorrect loss mask: {row['sample_id']}")
        reply = decode(tok, selected[:-1])
        gold = row["gold_emotion"]
        if parse(reply) != gold or correctness_reward([reply], [gold]) != [1.0]:
            raise ValueError(f"Teacher reply failed reward: {row['sample_id']}")
        counts[row["has_memory"]] += 1
        if row["has_memory"] in shown:
            continue
        shown.add(row["has_memory"])
        rendered = tok.apply_chat_template(teacher_turns(row), tokenize=False, enable_thinking=True,
                                           add_generation_prompt=False)
        if rendered.rstrip("\n") != decode(tok, ids):
            raise ValueError(f"Rendered text and actual training tokens differ: {row['sample_id']}")
        print(f"\n=== {row['sample_id']}  has_memory={row['has_memory']} ===")
        print(f"[full rendered training chat]\n{rendered}")
        print(f"[inference prefix end / {len(prefix)} masked tokens] {decode(tok, prefix)[-48:]!r}")
        print(f"[supervised tokens / {len(selected)} tokens]\n{decode(tok, selected)}")
        print(f"[source final_reason]\n{row['final_reason']}")
        print(f"[gold={gold} parsed={parse(reply)} reward=1]")
    wrong = next(e for e in EMOTIONS if e != gold)
    broken = [reply.split("</think>")[0], '<think></think>{"emotion":"joy"}',
              '<think>{"emotion":"joy"}</think>unparseable', '{"emotion":"joy"}']
    if (len(shown) != 2 or correctness_reward([reply], [wrong]) != [0.0]
            or any(parse(text) is not None for text in broken)
            or any(correctness_reward(broken, ["joy"] * len(broken)))):
        raise ValueError("Format or negative reward check failed")
    print(f"\nPASS  rows={len(rows)}  with_memory={counts[True]}  without_memory={counts[False]}  "
          "correct_reward=1  wrong_reward=0  malformed_reward=0")
