"""A query is an action. Search results and padding never get policy credit."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import GenerationConfig

from .policy import head_logits
from .retrieval import fixed_query, parse_query


@dataclass
class Turn:
    prompt: list[int]
    response: list[int]

    def ids(self):
        return self.prompt + self.response


@dataclass
class Trace:
    uid: str
    query: str
    search: Turn | None
    cards: list[dict]
    reasoning: Turn
    sequence: list[int]
    closed: bool


def pad(seqs, pad_id, device, left=False):
    n = max(map(len, seqs))
    x = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, seq in enumerate(seqs):
        start = n - len(seq) if left else 0
        x[i, start:start + len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, start:start + len(seq)] = 1
    return x.to(device), mask.to(device)


def action_batch(turns, pad_id, device):
    ids, mask = pad([t.ids() for t in turns], pad_id, device)
    offsets = torch.tensor([len(t.prompt) for t in turns], device=device)
    actions = mask.bool() & (torch.arange(ids.size(1), device=device) >= offsets[:, None])
    return ids, mask, actions


def local(row):
    # Only these two strings can pass from an utterance into a prompt.
    return "Dialogue:\n" + "\n".join(row["context"]) + "\nTarget:\n" + row["target"]


def chunks(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


class Reader:
    def __init__(self, model, tok, labels, *, reason_tokens=96, query_tokens=18, batch=8,
                 temperature=1.0, head_path=None, max_length=4096):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.labels = labels
        self.head = torch.nn.Linear(model.config.hidden_size, len(labels)).to(self.device)
        if head_path:
            self.head.load_state_dict(load_file(str(head_path)))
        self.tok, self.batch, self.temperature = tok, batch, temperature
        self.reason_tokens, self.query_tokens = reason_tokens, query_tokens
        self.pad_id, self.eos = tok.pad_token_id, tok.eos_token_id
        self.end = self.encode("</think>")
        self.start = self.encode("<think>\n")
        if len(self.end) != 1 or self.end[0] == tok.unk_token_id or self.pad_id is None:
            raise ValueError("Use the original Qwen3-4B tokenizer with a single </think> token")
        self.max_length = max_length
        self.instruction = (
            "Identify the speaker's foremost emotion at the target utterance, not the scene's mood. "
            "Earlier excerpts may be unrelated. Rely on the supplied evidence. "
            "Consider these labels: " + ", ".join(labels) + "."
        )

    def save(self, dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(dest, safe_serialization=True)
        save_file(self.head.state_dict(), str(dest / "head.safetensors"))

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def prompt(self, text, *, thinking):
        return self.tok.apply_chat_template([{"role": "user", "content": text}],
            add_generation_prompt=True, tokenize=True, enable_thinking=thinking)

    def query_prompt(self, row):
        return self.prompt(
            "You can search earlier scenes for clues to the speaker's present emotion. "
            "Output only 1 to 6 English search words separated by spaces, or SKIP if unnecessary. "
            "Use names or specific events.\n" + local(row), thinking=False)

    def reasoning_prompt(self, row, cards):
        memory = "\n".join(c["text"] for c in cards) or "(none)"
        text = (self.instruction + " Keep any reasoning brief, under 60 words.\nEarlier excerpts:\n"
                + memory + "\n" + local(row))
        # Only change the content between the same opening and closing delimiters.
        base = self.prompt(text, thinking=True)
        return base if base[-len(self.start):] == self.start else base + self.start

    @torch.no_grad()
    def generate(self, prompts, *, sample, limit, stop):
        if not prompts:
            return []
        if max(map(len, prompts)) + limit + 1 > self.max_length:
            raise ValueError("Input would overflow. Inspect the longest row before changing the cap.")
        config = GenerationConfig(
            do_sample=sample, num_beams=1, max_new_tokens=limit, use_cache=True,
            eos_token_id=stop, pad_token_id=self.pad_id, bos_token_id=self.tok.bos_token_id,
            temperature=self.temperature if sample else 1.0, top_k=0 if sample else 50,
            top_p=1.0, repetition_penalty=1.0,
        )
        result = [None] * len(prompts)
        for indices in chunks(sorted(range(len(prompts)), key=lambda i: len(prompts[i])), self.batch):
            ids, mask = pad([prompts[i] for i in indices], self.pad_id, self.device, left=True)
            output = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=config,
                                         use_model_defaults=False)
            for i, tokens in zip(indices, output[:, ids.size(1):].tolist()):
                # Count the sampled stop token once; no forced token ever enters the action mask.
                end = next((j + 1 for j, t in enumerate(tokens) if t in stop), len(tokens))
                result[i] = Turn(prompts[i], tokens[:end])
        return result

    def queries(self, rows, sample=False):
        actions = self.generate([self.query_prompt(row) for row in rows], sample=sample,
                                limit=self.query_tokens, stop=[self.eos])
        return [(parse_query(self.tok.decode(t.response, skip_special_tokens=True)), t) for t in actions]

    def traces(self, rows, index, mode, think, *, sample=False, queries=None, k=3):
        if queries is None:
            if mode == "query":
                queries = self.queries(rows, sample=sample)
            elif mode == "fixed":
                queries = [(fixed_query(row), None) for row in rows]
            elif mode in ("none", "random", "recent"):
                queries = [("", None)] * len(rows)
            else:
                raise ValueError(mode)
        assert len(queries) == len(rows)
        cards = []
        for row, (q, _) in zip(rows, queries):
            if mode == "none":
                chosen = []
            elif mode in ("random", "recent"):
                chosen = getattr(index, mode)(row, k=k)
            else:
                chosen = index.search(row, q, k=k)
            if any(c["order"] >= row["order"] for c in chosen):
                raise ValueError(f"Future or same scene returned for {row['id']}")
            cards.append(chosen)
        prompts = [self.reasoning_prompt(r, c) for r, c in zip(rows, cards)]
        if max(map(len, prompts)) + 1 > self.max_length:
            raise ValueError("Prompt too long; refusing to drop the target")
        turns = (self.generate(prompts, sample=sample, limit=self.reason_tokens,
                               stop=[self.end[0], self.eos]) if think else [Turn(p, []) for p in prompts])
        return [self.trace(row, q, action, chosen, turn)
                for row, (q, action), chosen, turn in zip(rows, queries, cards, turns)]

    def trace(self, row, q, action, chosen, turn):
        closed = turn.response[-1:] == self.end
        # EOS is a sampled action, never a classification position.
        seq = turn.prompt + (turn.response[:-1] if turn.response[-1:] == [self.eos] else turn.response)
        if not closed:
            seq = seq + self.end
        return Trace(row["id"], q, action, chosen, turn, seq, closed)

    def logits(self, traces):
        ids, mask = pad([t.sequence for t in traces], self.pad_id, self.device)
        return head_logits(self.model, self.head, ids, mask)

    @torch.no_grad()
    def logprobs(self, traces):
        return torch.cat([self.logits(b).float().log_softmax(-1) for b in chunks(traces, self.batch)])

    def record(self, t):
        return dict(id=t.uid, query=t.query,
                    raw_query=self.tok.decode(t.search.response) if t.search else None,
                    retrieved=[c["id"] for c in t.cards],
                    memory_chars=sum(len(c["text"]) for c in t.cards),
                    raw_reason=self.tok.decode(t.reasoning.response), reason_tokens=len(t.reasoning.response),
                    forced_close=bool(t.reasoning.response) and not t.closed)

    @torch.no_grad()
    def predict(self, rows, index, mode, think, *, queries=None):
        traces = self.traces(rows, index, mode, think, queries=queries)
        scores = self.logprobs(traces)
        return [dict(self.record(t), pred=self.labels[i], probs=p)
                for t, i, p in zip(traces, scores.argmax(-1).tolist(), scores.exp().tolist())]
