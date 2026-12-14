"""Fresh groups, same SFT reference throughout, resumable Adam and sampler state."""
from __future__ import annotations

import json
import time

import torch
from transformers import set_seed

from ..history28.generation import action_batch, batches
from ..history28.policy import action_logps, advantages, grpo_loss
from ..history28.preflight import load, save
from ..history28.training import Updates, dump, schedule
from .actors import generate_rows, prompt
from .dataset import SEED

PROMPTS, GROUP = 4, 4
CHECKPOINT_INTERVAL = 8


def _checkpoint(model, update, path, stats):
    tmp = path.with_suffix(".part")
    torch.save({"params": {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
                "optimizer": update.optimizer.state_dict(), "stats": stats,
                "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}, tmp)
    tmp.replace(path)


def _restore(model, update, path):
    info = torch.load(path, map_location="cpu", weights_only=True)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != info["params"].keys():
        raise ValueError("Checkpoint LoRA layout changed")
    with torch.no_grad():
        for key, tensor in params.items():
            tensor.copy_(info["params"][key])
    update.optimizer.load_state_dict(info["optimizer"])
    torch.set_rng_state(info["cpu"])
    torch.cuda.set_rng_state(info["cuda"])
    stats = info["stats"]
    update.step, update.updates = stats["attempts"], stats["updates"]
    return stats


def _backward(model, reference, turns, active, tok, update, micro, beta):
    loss_sum = 0.
    lengths = [len(turns[i].prompt) + len(turns[i].response) for i, _, _ in active]
    for positions in batches(lengths, micro, 8192):
        part = [active[p] for p in positions]
        args = action_batch([turns[i] for i, _, _ in part], tok.pad_token_id, update.device)
        with torch.no_grad():
            ref = action_logps(reference, *args)
        lp = action_logps(model, *args)
        adv = torch.tensor([a for _, a, _ in part], device=update.device)
        weights = torch.tensor([w for _, _, w in part], device=update.device)
        loss = grpo_loss(lp, lp.detach(), ref, args[2], adv, beta=beta, weights=weights)
        loss.backward()
        loss_sum += float(loss.detach())
    return loss_sum


def optimize(role, model, reference, tok, items, feedback, folder, *, steps, micro, batch, patience, report,
             smoke=False, ordered=False):
    if ordered and len(items) < steps * PROMPTS:
        raise ValueError("Fixed GRPO order is too short for the requested batches")
    set_seed(SEED)
    reference.eval().requires_grad_(False)
    resume = folder / "resume.pt"
    logs = folder / "batches"
    logs.mkdir(exist_ok=True)
    update = Updates(model, folder, 5e-6)
    stats = dict(attempts=0, updates=0, active_groups=0, groups=0, invalid=0, ties=0,
                 insufficient=0, stagnant=0, distinct_inputs=0, changed_answers=0)
    if resume.exists():
        stats = _restore(model, update, resume)
        print(role, "restored through batch", update.step, flush=True)
        with update.path.open("w") as stream:
            for step in range(1, update.step + 1):
                dump(stream, load(logs / f"{step:04}.json")["step"])
    offset = update.step
    if patience and stats["stagnant"] >= patience:
        raise RuntimeError(f"{role} paused for inspection. Check updates.json and batches/.")
    plan = ((items[i:i + PROMPTS] for i in range(0, steps * PROMPTS, PROMPTS))
            if ordered else schedule(items, PROMPTS, steps=steps))
    for step, rows in enumerate(plan, start=1):
        if step <= offset:
            continue
        prompts = [prompt(tok, role, r) for r in rows]
        turns, records = generate_rows(model, tok, role, [p for p in prompts for _ in range(GROUP)],
                                       batch, sample=True)
        groups = [records[i:i+GROUP] for i in range(0, len(records), GROUP)]
        print(f"{role} GRPO {step}/{steps} sampled, waiting for A3B", flush=True)
        audit = feedback(rows, groups)
        used = sum(bool(g["active"]) for g in audit)
        active, rollouts = [], []
        for j, (candidates, g) in enumerate(zip(groups, audit, strict=True)):
            indices = g["active"]
            # Same input, same decision and a reward tie have different causes.
            views = g["questions"] if role == "writer" else [g]
            for field, counter in (("receipt", "distinct_inputs"), ("pred", "changed_answers")):
                stats[counter] += int(any(len({c[field] for c in view["candidates"] if c}) > 1
                                          for view in views))
            credit = {}
            if indices:
                rewards = torch.tensor([[g["rewards"][k] for k in indices]], dtype=torch.float32)
                credit = dict(zip(indices, advantages(rewards)[0].tolist(), strict=True))
            elif sum(r["valid"] for r in candidates) < 2:
                stats["insufficient"] += 1
            else:
                stats["ties"] += 1
            for k, record in enumerate(candidates):
                if k in credit:
                    active.append((j * GROUP + k, credit[k], 1. / (used * len(indices))))
                rollouts.append(dict(id=g["id"], step=step, sample=k, reward=g["rewards"][k],
                                     advantage=credit.get(k), **record))
        loss = _backward(model, reference, turns, active, tok, update, micro, beta=.04)
        invalid = sum(not r["valid"] for r in records)
        update.record(len(turns), sum(len(t.response) for t in turns), update=bool(active),
                      policy_loss=loss, active_groups=used, groups=len(rows), malformed=invalid)
        stats.update(attempts=step, updates=update.updates, active_groups=stats["active_groups"]+used,
                     groups=stats["groups"]+len(rows), invalid=stats["invalid"]+invalid,
                     stagnant=0 if active else stats["stagnant"]+1)
        last = json.loads(update.path.read_text().splitlines()[-1])
        save(logs / f"{step:04}.json", dict(step=last, rollouts=rollouts, credit=audit))
        save(folder / "updates.json", stats)
        stop = patience and stats["stagnant"] >= patience
        if step % CHECKPOINT_INTERVAL == 0 or step in (1, steps) or stop:
            _checkpoint(model, update, resume, stats)
            if step != steps or stop:
                elapsed = time.monotonic() - update.start
                report(**stats, budget=steps, paused=bool(stop),
                       eta_minutes=round(elapsed/(step-offset)*(steps-step)/60, 1))
        elapsed = time.monotonic() - update.start
        print(f"{role}: {update.updates}/{step} updates, {stats['active_groups']}/{stats['groups']} "
              f"active groups, ETA {elapsed/(step-offset)*(steps-step)/60:.1f} min", flush=True)
        if stop:
            raise RuntimeError(f"{role}: {patience} consecutive batches without updates, stopping before next stage")
    if update.updates:
        model.save_pretrained(folder / "adapter", safe_serialization=True, save_embedding_layers=False)
    elif smoke and stats["ties"]:
        # At least one group had two valid outputs. Keep the diagnostics, never export
        # unchanged SFT weights as a trained GRPO adapter.
        print(f"{role} smoke: scoring ran but no update passed the reward gap. "
              "No GRPO adapter saved.", flush=True)
    else:
        raise RuntimeError(f"{role} had no useful update")
    for key in ("rollouts", "credit"):
        with (folder / f"{key}.jsonl").open("w", encoding="utf-8") as stream:
            for i in range(1, steps + 1):
                for entry in load(logs / f"{i:04}.json")[key]:
                    dump(stream, dict(batch=i, **entry))
    return stats
