"""Two generative policies with separate LoRAs, plus a supervised classifier."""
from __future__ import annotations

import json
import random
import time

import torch
import torch.nn.functional as F

from .actions import prompt_ids
from .generation import action_batch, batches, decode, generate
from .policy import action_logps, advantages, grpo_loss


def schedule(rows, size, *, epochs=1, steps=None):
    if not rows or size < 1:
        raise ValueError("Training requires nonempty inputs and a positive group count")
    order = list(rows)
    rng = random.Random(42)
    emitted = 0
    for _ in range(steps if steps is not None else epochs):
        rng.shuffle(order)
        for i in range(0, len(order), size):
            yield order[i:i + size]
            emitted += 1
            if emitted == steps:
                return


def dump(stream, row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


class Updates:
    def __init__(self, model, out, rate, head=None):
        model.train()
        adapter = [p for p in model.parameters() if p.requires_grad]
        if not adapter or any(p.requires_grad and "lora_" not in name
                              for name, p in model.named_parameters()):
            raise ValueError("Only this stage's LoRA should be trainable on the base model")
        groups = [{"params": adapter, "lr": rate}]
        if head is not None:
            groups.append({"params": list(head.train().parameters()), "lr": rate * 5})
        self.params = [p for g in groups for p in g["params"]]
        self.optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
        self.optimizer.zero_grad(set_to_none=True)
        self.device = adapter[0].device
        self.path = out / "steps.jsonl"
        self.path.write_text("")
        self.start = time.monotonic()
        self.step = self.n = self.tokens = self.updates = 0

    def record(self, count, tokens, *, update=True, **stats):
        norm = 0.0
        if update:
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True))
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.updates += 1
        self.step += 1
        self.n += count
        self.tokens += tokens
        elapsed = time.monotonic() - self.start
        data = dict(step=self.step, updated=update, grad_norm=norm, samples=self.n,
                    seconds=elapsed, samples_s=self.n / elapsed, tokens_s=self.tokens / elapsed,
                    **stats)
        if self.device.type == "cuda":
            data["peak_GiB"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        with self.path.open("a", encoding="utf-8") as stream:
            dump(stream, data)
        print(self.path.parent.name, self.step, f"{self.n/elapsed:.2f} samples/s",
              f"{self.tokens/elapsed:.1f} tokens/s", "updated", update, stats, flush=True)


def supervise_actions(model, tok, examples, out, *, role, epochs, micro, budget, effective=16):
    """Weight Writer replies equally and Retriever response tokens equally."""
    if role not in ("writer", "retriever"):
        raise ValueError(f"Unknown SFT role {role}")
    update = Updates(model, out, 1e-4)
    for group in schedule(examples, effective, epochs=epochs):
        lengths = [len(t.prompt) + len(t.response) for t in group]
        # Normalize once per optimizer update, including every microbatch and EOS.
        response_tokens = sum(len(t.response) for t in group)
        loss_sum = 0.0
        for positions in batches(lengths, micro, budget):
            args = action_batch([group[i] for i in positions], tok.pad_token_id, update.device)
            lp = action_logps(model, *args)
            if role == "retriever":
                loss = -lp.sum() / response_tokens
            else:
                loss = -(lp.sum(-1) / args[2].sum(-1)).sum() / len(group)
            loss.backward()
            loss_sum += float(loss.detach())
        update.record(len(group), sum(lengths), assistant_nll=loss_sum)
    model.save_pretrained(out / "adapter", safe_serialization=True, save_embedding_layers=False)


def supervise_reader(reader, train, targets, queries, index, out, *, epochs, micro, budget, effective=16):
    """Fit one Reader on its assigned questions and their actual SFT Writer memory hits."""
    update = Updates(reader.model, out, 1e-4, reader.head)
    cards = {r["id"]: index.search(r, queries[r["id"]]) for r in train}
    with (out / "retrieval.jsonl").open("w", encoding="utf-8") as stream:
        for r in train:
            uid = r["id"]
            dump(stream, dict(id=uid, query=queries[uid], retrieved=[c["id"] for c in cards[uid]]))
    for group in schedule(train, effective, epochs=epochs):
        memories = [cards[r["id"]] for r in group]
        lengths = [len(reader.encode(r, m)) for r, m in zip(group, memories, strict=True)]
        ce = 0.0
        for positions in batches(lengths, micro, budget):
            rows = [group[i] for i in positions]
            logits = reader.logits(rows, [memories[i] for i in positions])
            y = torch.tensor([targets[r["id"]] for r in rows], device=reader.device)
            loss = F.cross_entropy(logits, y, reduction="sum") / len(group)
            loss.backward()
            ce += float(loss.detach())
        update.record(len(group), sum(lengths), ce=ce)
    reader.save(out / "adapter")


def group_credit(scores, valid):
    """Malformed responses are not SKIP samples. Tied groups must not move Adam."""
    if len(scores) != len(valid) or not all(torch.isfinite(torch.tensor(scores)).tolist()):
        raise ValueError("Invalid reward vector")
    positions = [i for i, ok in enumerate(valid) if ok]
    if len(positions) < 2:
        return {}
    rewards = torch.tensor([[scores[i] for i in positions]], dtype=torch.float32)
    if rewards.min() == rewards.max():
        return {}
    return dict(zip(positions, advantages(rewards)[0].tolist(), strict=True))


def train_policy(role, model, reference, tok, items, reward, out, *, limit, micro, budget,
                 batch, generate_budget, steps=64, prompts=4, group=4, beta=0.04):
    """One on-policy update per batch; no Reader, reward or other role gets a gradient."""
    if group < 2 or role not in ("writer", "retriever"):
        raise ValueError("Expected a generative policy and at least two actions")
    reference.eval().requires_grad_(False)
    ref_device = next(reference.parameters()).device
    update = Updates(model, out, 5e-6)
    action = "summary" if role == "writer" else "query"
    tied = insufficient = invalid = 0
    with (out / "rollouts.jsonl").open("w", encoding="utf-8") as log:
        for rows in schedule(items, prompts, steps=steps):
            inputs = [prompt_ids(tok, role, r) for r in rows]
            turns = generate(model, tok, [p for p in inputs for _ in range(group)],
                             sample=True, limit=limit, batch=batch, token_budget=generate_budget)
            records = [decode(tok, t, role) for t in turns]
            grouped = [records[i:i + group] for i in range(0, len(records), group)]
            # Invalid positions use an empty retrieval to keep rectangular batch shapes.
            # No reward or gradient is assigned to those positions.
            scores = reward(rows, [[record[action] for record in rs] for rs in grouped])
            active = []
            groups_used = 0
            for j, (row, rs, values) in enumerate(zip(rows, grouped, scores, strict=True)):
                valid = [r["valid"] for r in rs]
                invalid += group - sum(valid)
                credit = group_credit(values, valid)
                if credit:
                    groups_used += 1
                elif sum(valid) < 2:
                    insufficient += 1
                else:
                    tied += 1
                for k, record in enumerate(rs):
                    if k in credit:
                        active.append((turns[j * group + k], credit[k], 1.0 / len(credit)))
                    dump(log, dict(id=row["id"], step=update.step + 1, sample=k,
                                   reward=values[k] if valid[k] else None,
                                   advantage=credit.get(k), **record))
            log.flush()
            loss_sum = 0.0
            lengths = [len(t.prompt) + len(t.response) for t, _, _ in active]
            for pos in batches(lengths, micro, budget):
                part = [active[i] for i in pos]
                args = action_batch([x[0] for x in part], tok.pad_token_id, update.device)
                with torch.no_grad():
                    ref = action_logps(reference, *(t.to(ref_device) for t in args)).to(update.device)
                lp = action_logps(model, *args)
                adv = torch.tensor([a for _, a, _ in part], device=update.device)
                weights = torch.tensor([w for _, _, w in part], device=update.device) / groups_used
                # Fresh samples, no reuse across optimizer steps. old == current at this update.
                loss = grpo_loss(lp, lp.detach(), ref, args[2], adv, beta=beta, weights=weights)
                loss.backward()
                loss_sum += float(loss.detach())
            update.record(len(turns), sum(len(t.response) for t in turns), update=bool(active),
                          policy_loss=loss_sum, active_groups=groups_used, groups=len(rows),
                          malformed=sum(not r["valid"] for r in records))
    result = dict(attempts=update.step, updates=update.updates, zero_variance_groups=tied,
                  insufficient_valid_groups=insufficient, invalid_samples=invalid)
    (out / "updates.json").write_text(json.dumps(result, indent=2) + "\n")
    if not update.updates:
        raise RuntimeError(f"No valid {role} GRPO update. Check {out}/rollouts.jsonl and credit.jsonl.")
    model.save_pretrained(out / "adapter", safe_serialization=True, save_embedding_layers=False)
