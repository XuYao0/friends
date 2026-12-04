"""Length-bucketed greedy decoding, preserving native tags and token counts."""

import gc
from time import perf_counter

import torch
from transformers import GenerationConfig

from .performance import fastest, representatives
from .protocol import decode, parse

GREEDY_KWARGS = {"do_sample": False, "num_beams": 1, "use_model_defaults": False}


class Decoder:
    def __init__(self, model, tok, max_new_tokens):
        self.model = model.eval()
        self.tok = tok
        self.tok.padding_side = "left"
        self.limit = max_new_tokens
        eos = model.generation_config.eos_token_id
        self.stops = {eos} if isinstance(eos, int) else set(eos)
        self.config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                       pad_token_id=tok.pad_token_id, eos_token_id=eos)
        self.open, self.close = tok.convert_tokens_to_ids(["<think>", "</think>"])
        if [decode(tok, [t]) for t in (self.open, self.close)] != ["<think>", "</think>"]:
            raise ValueError("Tokenizer does not preserve thinking markers as single tokens")

    @torch.inference_mode()
    def generate(self, rows, limit):
        batch = self.tok.pad({"input_ids": [ids for _, ids in rows]}, padding=True,
                             return_attention_mask=True, return_tensors="pt").to(self.model.device)
        width = batch.input_ids.shape[1]
        if width + limit > self.model.config.max_position_embeddings:
            raise ValueError("Prompt and reply budget exceed the model context")
        output = self.model.generate(**batch, generation_config=self.config, max_new_tokens=limit, **GREEDY_KWARGS)
        return output[:, width:].tolist()

    def record(self, sid, generated):
        end = next((i for i, token in enumerate(generated) if token in self.stops), len(generated))
        ids = generated[:end]
        raw = decode(self.tok, ids)
        thought = None
        closed = False
        if self.open in ids:
            start = ids.index(self.open) + 1
            stop = ids.index(self.close, start) if self.close in ids[start:] else end
            thought = stop - start
            closed = stop < end
        return dict(sample_id=sid, raw=raw, prediction=parse(raw), generated_tokens=end,
                    thinking_tokens=thought, think_closed=closed,
                    finish_reason="eos" if end < len(generated) else "length")

    def benchmark(self, ordered):
        probes = representatives(ordered, 32)
        self.generate(probes[:1], 4)
        first_tokens = {}

        def measure(size):
            work = 0
            changes = 0
            for offset in range(0, len(probes), size):
                batch = probes[offset:offset + size]
                for (sid, _), ids in zip(batch, self.generate(batch, 24), strict=True):
                    work += self.record(sid, ids)["generated_tokens"]
                    changes += first_tokens.setdefault(sid, ids[0]) != ids[0]
            if changes:
                print(f"batch={size}: first generated token differed on {changes}/{len(probes)} probes")
            return work

        self.batch, timings = fastest((4, 8, 16, 32), measure, "generated tokens")
        return {"batch": self.batch, "timings": timings}

    def predict(self, rows):
        result = []
        begin = perf_counter()
        while len(result) < len(rows):
            batch = rows[len(result):len(result) + self.batch]
            try:
                tokens = self.generate(batch, self.limit)
            except torch.cuda.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch //= 2
                print(f"Long generation exceeded GPU memory; retry batch={self.batch}", flush=True)
            else:
                result.extend(self.record(sid, ids) for (sid, _), ids in zip(batch, tokens, strict=True))
                continue
            gc.collect()
            torch.cuda.empty_cache()
        rate = sum(r["generated_tokens"] for r in result) / (perf_counter() - begin)
        print(f"{len(rows)} examples  {rate:.1f} generated tokens/s", flush=True)
        return result
