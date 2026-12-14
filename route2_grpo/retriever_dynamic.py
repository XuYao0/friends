"""063 follow-up. Keep all modules hashed by the original run unchanged."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .emotion_memory.evaluation import questions, write_rows
from .history28 import metrics
from .history28.preflight import load, rows, save, sha
from .retriever_cards import evaluation
from .retriever_cards.data import Corpus
from .retriever_cards.pipeline import Experiment, check, release
from .retriever_cards.reader import Feedback, read, view

# Sampling budget counts questions, not queries or optimizer steps.
TARGET, PER_UPDATE, GROUP = 128, 4, 4
EXTRA = {"SFT": "retriever_sft", "Original": "retriever_grpo"}


def screen(feedback, items, groups):
    """Identical visible inputs must tie. Do not invent rewards or Reader receipts."""
    audit, selected = [], []
    for i, (row, group) in enumerate(zip(items, groups, strict=True)):
        candidates = [view(row, *feedback.corpus.search.retrieve(row, rec["query"]))
                      if rec["valid"] else None for rec in group]
        texts = [c.pop("text") for c in candidates if c]
        if len(set(texts)) >= 2:
            selected.append(i)
            audit.append(None)
        else:
            reason = "insufficient" if len(texts) < 2 else "identical"
            audit.append(dict(id=row["id"], candidates=candidates, active=[],
                              rewards=[None] * len(group), skipped=reason))
    if selected:
        scored = feedback([items[i] for i in selected], [groups[i] for i in selected])
        for i, record in zip(selected, scored, strict=True):
            audit[i] = record
    return audit


def collect(order, offset, limit, sample, feedback):
    """No policy update until the window closes. Never carry over stale rollouts."""
    turns, records, audit = [], [], []
    used = 0
    while used < limit and offset < len(order):
        chunk = order[offset:offset + limit - used]
        new_turns, new_records = sample(chunk)
        if len(new_turns) != len(new_records) or len(new_records) != GROUP * len(chunk):
            raise ValueError("Incomplete retriever generation")
        groups = [new_records[i:i+GROUP] for i in range(0, len(new_records), GROUP)]
        decisions = screen(feedback, chunk, groups)
        turns.extend(new_turns)
        records.extend(groups)
        audit.extend(decisions)
        used += sum(bool(r["active"]) for r in decisions)
        offset += len(chunk)
        print(f"063 sampled {offset}/{len(order)}, window {used}/{limit} active, "
              f"skipped Reader {sum('skipped' in r for r in decisions)}/{len(chunk)}", flush=True)
    return turns, records, audit


def credit(groups, audit, step):
    import torch
    from .history28.policy import advantages

    used = sum(bool(g["active"]) for g in audit)
    active, rollouts = [], []
    for j, (group, decision) in enumerate(zip(groups, audit, strict=True)):
        indices, rewards = decision["active"], decision["rewards"]
        scores = {}
        if indices:
            values = torch.tensor([[rewards[i] for i in indices]], dtype=torch.float32)
            scores = dict(zip(indices, advantages(values)[0].tolist(), strict=True))
        for k, rec in enumerate(group):
            if k in scores:
                active.append((j * GROUP + k, scores[k], 1 / (used * len(indices))))
            rollouts.append(dict(id=decision["id"], step=step, sample=k, reward=rewards[k],
                                 advantage=scores.get(k), **rec))
    return active, rollouts


def train(pipe, dest, *, feedback=None, order=None):
    """Default to the 063 ballots and shuffle. A fixed order is consumed once, including on resume."""
    from transformers import set_seed
    from .emotion_memory import actors
    from .emotion_memory.dataset import SEED
    from .emotion_memory.optimize import _backward, _checkpoint, _restore
    from .history28.training import Updates, schedule

    sft = pipe.main / "retriever_sft"
    # Reuse the generation calibration from the original 063 run, not the SFT microbatch.
    probe = load(pipe.main / "retriever_grpo/batch.json")
    save(dest / "batch.json", probe)
    micro = min(load(sft / "batch.json")["micro"], 2)
    model = pipe.make(sft / "adapter")
    reference = pipe.make(sft / "adapter", train=False)
    if feedback is None:
        feedback = Feedback(pipe.corpus, pipe.reader)
    if order is None:
        order = [row for chunk in schedule(pipe.corpus.train, PER_UPDATE) for row in chunk]
    set_seed(SEED)
    update = Updates(model, dest, 5e-6)
    logs, resume = dest / "batches", dest / "resume.pt"
    logs.mkdir(exist_ok=True)
    stats = dict(attempts=0, updates=0, groups=0, active_groups=0, identical=0,
                 insufficient=0, ties=0, invalid=0, target=TARGET, budget=len(order))
    if resume.exists():
        stats = _restore(model, update, resume)
        write_rows(update.path, (load(logs / f"{i:04}.json")["step"] for i in range(1, update.step + 1)))
        print("063 dynamic restored", stats, flush=True)

    def sample(chunk):
        prompts = [actors.prompt(pipe.tok, "retriever", row) for row in chunk]
        return actors.generate_rows(model, pipe.tok, "retriever", [p for p in prompts for _ in range(GROUP)],
                                    probe["batch"], sample=True)

    while stats["groups"] < len(order) and stats["active_groups"] < TARGET:
        step = update.step + 1
        limit = min(PER_UPDATE, TARGET - stats["active_groups"])
        turns, groups, audit = collect(order, stats["groups"], limit, sample, feedback)
        active, rollouts = credit(groups, audit, step)
        used = sum(bool(d["active"]) for d in audit)
        loss = _backward(model, reference, turns, active, pipe.tok, update, micro, beta=.04)
        invalid = sum(not r["valid"] for r in rollouts)
        update.record(len(turns), sum(len(t.response) for t in turns), update=bool(active),
                      policy_loss=loss, active_groups=used, groups=len(groups), malformed=invalid)
        stats.update(attempts=step, updates=update.updates)
        stats["active_groups"] += used
        stats["groups"] += len(groups)
        stats["invalid"] += invalid
        for d in audit:
            if not d["active"]:
                stats[d.get("skipped", "ties")] += 1
        last = json.loads(update.path.read_text().splitlines()[-1])
        save(logs / f"{step:04}.json", dict(step=last, rollouts=rollouts, credit=audit))
        _checkpoint(model, update, resume, stats)
        save(dest / "updates.json", stats)
        print("063 dynamic", stats, flush=True)
        if step == 1 or step % 4 == 0:
            pipe.progress("dynamic_grpo", "checkpoint", **stats)

    if not update.updates:
        raise RuntimeError("No informative training group. No adapter was exported.")
    save(dest / "updates.json", stats)
    model.save_pretrained(dest / "adapter", safe_serialization=True, save_embedding_layers=False)
    for key in ("credit", "rollouts"):
        write_rows(dest / f"{key}.jsonl", (dict(batch=i, **r) for i in range(1, update.step + 1)
                                            for r in load(logs / f"{i:04}.json")[key]))
    return dict(stats, target_reached=stats["active_groups"] == TARGET, micro=micro,
                generate_batch=probe["batch"])


def score(corpus, dest):
    test = questions(corpus)
    extra = {}
    for name in EXTRA:
        calls = rows(dest / f"{name}_queries.jsonl")
        if len(calls) != len(test):
            raise ValueError(f"Incomplete {name} queries")
        plan = evaluation.pairs(corpus, test, {q["id"]: q for q in calls})
        extra[name] = rows(dest / f"{name}.jsonl")
        for (_, expected), actual in zip(plan, extra[name], strict=True):
            if any(actual[k] != v for k, v in expected.items()):
                raise ValueError(f"Wrong {name} input at {expected['id']}")
    paired = evaluation.verify(corpus, test, dest)
    seen = {}
    for arm in (*extra.values(), *paired.values()):
        for pred in arm:
            key = (pred["id"], pred["text"])
            value = (pred["receipt"], pred["pred"], pred["probs"])
            if seen.setdefault(key, value) != value:
                raise ValueError(f"Reader cache mismatch at {pred['id']}")
    # Only read test labels after all four blind predictions have passed validation.
    summary = evaluation.score(corpus, dest)
    reports = load(dest / "metrics.json")
    for name, arm in extra.items():
        reports["conditions"][name] = metrics.score(corpus.data, arm)
    arms = {**extra, **paired}
    for a, b in (("SFT", "Original"), ("SFT", "WithCards"), ("Original", "WithCards")):
        delta = metrics.compare(corpus.data, arms[a], arms[b])
        reports["comparisons"][f"{a}->{b}"] = delta
        print(a, "->", b, "Sol WF1 pp", round(100 * delta["delta_weighted_f1"]["estimate"], 3),
              "corrected", delta["corrected"], "regressed", delta["regressed"], flush=True)
    reports["policies"] = dict(**EXTRA, WithCards="dynamic_grpo", NoCards="dynamic_grpo")
    summary["sol_weighted_f1_pct"] = {k: round(100 * v["sol"]["weighted_f1"], 3)
                                       for k, v in reports["conditions"].items()}
    save(dest / "metrics.json", reports)
    print("063 comparison", summary, flush=True)
    return summary


def compare(pipe, dest):
    from .emotion_memory.actors import greedy
    test = questions(pipe.corpus)
    plans = {}
    for name, source in {**EXTRA, "Dynamic": "dynamic_grpo"}.items():
        cache = dest / "searches" / name
        cache.mkdir(parents=True, exist_ok=True)
        save(cache / "batch.json", load(pipe.main / "retriever_grpo/batch.json"))
        plans[name] = greedy(pipe.make, pipe.tok, "retriever", test, pipe.main / source / "adapter",
                             cache, benchmark=True)
        release()
    evaluation.infer(pipe.corpus, pipe.reader, test, plans["Dynamic"], dest)
    for name in EXTRA:
        write_rows(dest / f"{name}_queries.jsonl", plans[name].values())
        arm = [b for _, b in evaluation.pairs(pipe.corpus, test, plans[name])]
        for start in range(0, len(arm), 32):
            read(pipe.reader, arm[start:start + 32])
            print("063", name, min(start + 32, len(arm)), "/", len(arm), flush=True)
        write_rows(dest / f"{name}.jsonl", arm)
    return score(pipe.corpus, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "dynamic", "score-dynamic"))
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8063")
    p.add_argument("--sync", action="store_true")
    args = p.parse_args()
    corpus = Corpus(args.experiment)
    if args.action == "score-dynamic":
        score(corpus, args.out / "main/dynamic_test")
        return
    origin = load(args.out / "config/source.json")
    args.epochs, args.steps = origin["epochs"], origin["steps"]
    if origin["smoke"]:
        raise ValueError("Formal 063 weights required")
    if args.action == "check":
        check(args, corpus)
        return
    pipe = Experiment(args, corpus)
    pipe.parent = sha(args.out / "config/source.json")
    for name in EXTRA.values():
        pipe.stage(name, None, require=True)
    # Keep both original stages immutable. The new policy starts from SFT, not Original.
    pipe.parent = dict(original=pipe.parent, sft=sha(pipe.main / "retriever_sft/complete.json"),
                       implementation=sha(Path(__file__)), target=TARGET, per_update=PER_UPDATE, group=GROUP)
    pipe.stage("dynamic_grpo", train)
    pipe.stage("dynamic_test", compare)


if __name__ == "__main__":
    main()
