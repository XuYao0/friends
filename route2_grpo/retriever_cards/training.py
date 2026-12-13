"""063 uses the 061 policy prompt, masked targets, optimizer and sampler."""
from __future__ import annotations

import torch
from transformers import set_seed

from ..emotion_memory import actors
from ..emotion_memory.dataset import SEED
from ..emotion_memory.optimize import optimize
from ..history28.benchmark import _backward, _sample, _timed
from ..history28.generation import Turn, action_batch
from ..history28.policy import action_logps
from ..history28.preflight import load, rows, save
from ..history28.retrieval import parse_query
from ..history28.training import supervise_actions
from .reader import Feedback


def examples(corpus, tok):
    turns = []
    for row in corpus.train:
        text = corpus.teachers[row["id"]]["final"]
        prefix = actors.prompt(tok, "retriever", row)
        response = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        turn = Turn(prefix, response)
        if (len(response) > actors.LIMITS["retriever"]
                or actors.decoded(tok, turn, "retriever")["query"] != parse_query(text)):
            raise ValueError(f"Teacher would not round-trip at {row['id']}")
        turns.append(turn)
    return turns


def calibrate(model, tok, turns, path):
    """Compare real forward/backward passes without taking any optimizer steps."""
    if path.exists():
        return load(path)["micro"]
    lengths = [len(t.prompt) + len(t.response) for t in turns]
    sample = [turns[i] for i in _sample(lengths, 16)]
    sizes = [len(t.prompt) + len(t.response) for t in sample]
    device = next(model.parameters()).device

    def loss_for(indices):
        args = action_batch([sample[i] for i in indices], tok.pad_token_id, device)
        return -action_logps(model, *args).sum() / args[2].sum()

    probes = []
    loss_for([0]).backward()
    model.zero_grad(set_to_none=True)
    for micro in (1, 2, 4, 8):
        result = _timed(lambda: _backward(sizes, micro, 8192, [model], loss_for), [model])
        probes.append(dict(micro=micro, **result))
        print("063 SFT batch probe", probes[-1], flush=True)
        if not result["safe"]:
            break
    safe = [r for r in probes if r["safe"]]
    if not safe:
        raise RuntimeError("No safe training microbatch on policy GPU")
    micro = max(safe, key=lambda x: x["samples_s"])["micro"]
    save(path, dict(micro=micro, measurements=probes))
    torch.cuda.empty_cache()
    return micro


def sft(pipe, dest):
    turns = examples(pipe.corpus, pipe.tok)
    set_seed(SEED)
    model = pipe.make()
    smoke = pipe.args.action == "smoke"
    if smoke:
        turns = [turns[i] for i in _sample([len(t.prompt) for t in turns], 32)]
        micro, epochs = 1, 1
    else:
        micro = calibrate(model, pipe.tok, turns, dest / "batch.json")
        epochs = pipe.args.epochs
    print("063 Retriever SFT", len(turns), "examples, epochs", epochs, "micro", micro, flush=True)
    set_seed(SEED)
    supervise_actions(model, pipe.tok, turns, dest, role="retriever", epochs=epochs, micro=micro, budget=8192)
    n = sum(s["updated"] for s in rows(dest / "steps.jsonl"))
    if n != epochs * ((len(turns) + 15) // 16):
        raise RuntimeError("Incomplete SFT updates")
    return dict(rows=len(turns), updates=n, micro=micro, epochs=epochs)


def grpo(pipe, dest):
    a, corpus = pipe.args, pipe.corpus
    sft_dir = pipe.main / "retriever_sft"
    policy = pipe.make(sft_dir / "adapter")
    path = dest / "batch.json"
    if not path.exists():
        prompts = [actors.prompt(pipe.tok, "retriever", r) for r in corpus.train]
        sample = [prompts[i] for i in _sample(list(map(len, prompts)), 16)]
        actors.tune(policy, pipe.tok, "retriever", sample, path)
    batch = load(path)["batch"]
    # Leave headroom for the fixed reference and longer sampled actions.
    micro = min(load(sft_dir / "batch.json")["micro"], 2)
    reference = pipe.make(sft_dir / "adapter", train=False)
    feedback = Feedback(corpus, pipe.reader)
    print("063 Retriever GRPO", a.steps, "batches, micro", micro, "generate", batch, flush=True)
    stats = optimize("retriever", policy, reference, pipe.tok, corpus.train, feedback, dest,
                     steps=a.steps, micro=micro, batch=batch, patience=a.patience,
                     report=lambda **info: pipe.progress("retriever_grpo", "checkpoint", **info))
    return dict(stats, micro=micro, generate_batch=batch)
