"""Fixed-budget training; all labels passed here are train-only hard targets."""
import copy
import json
import random
import time

import torch
import torch.nn.functional as F

from .policy import advantages, action_logps, grpo_loss
from .reader import Turn, action_batch, chunks
from .retrieval import Index, blocks, fixed_query, future_groups


def schedule(rows, batch, epochs, limit=None):
    rng = random.Random(42)
    order = list(rows)
    n = 0
    for _ in range(epochs):
        rng.shuffle(order)
        for group in chunks(order, batch):
            if limit is not None and n >= limit:
                return
            yield group
            n += 1


def gold(reader, rows, targets):
    return torch.tensor([targets[r["id"]] for r in rows], device=reader.device)


class Updates:
    def __init__(self, reader, out, lr, *, tune_head=True):
        self.out = out
        self.params = [p for p in reader.model.parameters() if p.requires_grad]
        groups = [{"params": self.params, "lr": lr}]
        if tune_head:
            groups.append({"params": list(reader.head.parameters()), "lr": lr * 5})
        self.all_params = [p for group in groups for p in group["params"]]
        self.opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
        self.start = time.monotonic()
        self.n = self.step = 0
        out.mkdir(parents=True, exist_ok=True)
        (out / "steps.jsonl").write_text("")

    def update(self, n, **log):
        norm = torch.nn.utils.clip_grad_norm_(self.all_params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        self.n += n
        elapsed = time.monotonic() - self.start
        stats = dict(step=self.step, samples=self.n, seconds=elapsed,
                     samples_per_s=self.n / elapsed, grad_norm=float(norm), **log)
        if self.all_params[0].is_cuda:
            stats["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        with (self.out / "steps.jsonl").open("a") as f:
            print(json.dumps(stats, allow_nan=False), file=f)
        print(self.out.name, self.step, f"{self.n/elapsed:.2f} samples/s", log, flush=True)


def supervised(reader, rows, targets, index, mode, think, out, *, effective=16, micro=2,
               epochs=2, limit=None, query_only=False):
    update = Updates(reader, out, 1e-4, tune_head=not query_only)
    for group in schedule(rows, effective, epochs, limit):
        loss = 0.0
        if query_only:
            # Imitate only words derived from the visible target and its local prefix.
            turns = [Turn(reader.query_prompt(r), reader.encode(fixed_query(r) or "SKIP") + [reader.eos])
                     for r in group]
            for part in chunks(turns, micro):
                args = action_batch(part, reader.pad_id, reader.device)
                logp = action_logps(reader.model, *args)
                objective = -(logp.sum(1) / args[2].sum(1)).sum() / len(group)
                objective.backward()
                loss += float(objective.detach())
            update.update(len(group), keyword_nll=loss)
        else:
            traces = reader.traces(group, index, mode, think)
            y = gold(reader, group, targets)
            for i in range(0, len(traces), micro):
                logits = reader.logits(traces[i:i + micro])
                objective = F.cross_entropy(logits, y[i:i + micro], reduction="sum") / len(group)
                objective.backward()
                loss += float(objective.detach())
            update.update(len(group), ce=loss, clipped=sum(think and not t.closed for t in traces),
                          generated=sum(len(t.reasoning.response) for t in traces))
    reader.save(out / "adapter")


def train_policy(reader, rows, targets, index, out, *, steps=64, prompts=4,
                 group_size=4, micro=2, query_credit=True, beta=0.04):
    """One update per on-policy batch; the reference remains the keyword warm-start."""
    if group_size < 2:
        raise ValueError("GRPO needs at least two independent trajectories")
    reference = copy.deepcopy(reader.model).eval().requires_grad_(False)
    update = Updates(reader, out, 5e-6)
    with (out / "rollouts.jsonl").open("w") as f:
        for group in schedule(rows, prompts, steps, steps):
            repeated = [row for row in group for _ in range(group_size)]
            traces = reader.traces(repeated, index, "query", True, sample=True)
            y = gold(reader, repeated, targets)
            rewards = reader.logprobs(traces).gather(1, y[:, None]).view(len(group), group_size)
            adv = advantages(rewards).flatten()
            n = len(traces)
            for t, rew, a in zip(traces, rewards.flatten().tolist(), adv.tolist()):
                print(json.dumps(dict(reader.record(t), step=update.step + 1, logp=rew, advantage=a),
                                 allow_nan=False), file=f)
            f.flush()
            ce = rl = 0.0
            for i in range(0, n, micro):
                part = traces[i:i + micro]
                scale = len(part) / n
                # No gradients through sampled text. The classifier learns directly from the label.
                loss = F.cross_entropy(reader.logits(part), y[i:i + micro]) * scale
                loss.backward()
                ce += float(loss.detach())
                # Separate action means: turning off query credit leaves reasoning weight unchanged.
                for field in (("reasoning", "search") if query_credit else ("reasoning",)):
                    args = action_batch([getattr(t, field) for t in part], reader.pad_id, reader.device)
                    with torch.no_grad():
                        ref = action_logps(reference, *args, temperature=reader.temperature)
                    lp = action_logps(reader.model, *args, temperature=reader.temperature)
                    # We do not reuse trajectories after an optimizer step; old equals current.
                    obj = grpo_loss(lp, lp.detach(), ref, args[2], adv[i:i + micro], beta=beta) * scale
                    obj.backward()
                    rl += float(obj.detach())
            update.update(n, ce=ce, policy=rl, reward=float(rewards.mean()),
                          zero_std=int((rewards.std(1, correction=0) < 1e-6).sum()),
                          empty_query=sum(not t.query for t in traces),
                          generated=sum(len(t.search.response) + len(t.reasoning.response) for t in traces))
    reader.save(out / "adapter")


class WriterReward:
    """Compare one changed record against skipping it; never sample the frozen reader."""

    def __init__(self, reader, cards, targets, audit_path):
        self.reader = reader
        self.index = Index(cards)
        self.targets = targets
        self.queries = {}
        self.audit_path = audit_path
        self.audit_path.write_text("")

    def _shortlist(self, scene, row, query):
        # A single replacement can only promote the fourth-ranked unchanged record.
        return [c for c in self.index.search(row, query, k=4) if c["id"] != scene["id"]][:3]

    @torch.no_grad()
    def reachable(self, scenes, train, path):
        """Before any reward, remove pairs for which every write has the same visible text."""
        pairs = future_groups(scenes, train)
        inputs = {r["id"]: r for group in pairs.values() for r in group}
        for batch in chunks(list(inputs.values()), 128):
            self.queries.update({r["id"]: q for r, (q, _) in
                                 zip(batch, self.reader.queries(batch, sample=False))})
            print("writer: greedy queries", len(self.queries), "/", len(inputs), flush=True)
        by_id = {s["id"]: s for s in scenes}
        selected = {}
        for sid, questions in pairs.items():
            scene = by_id[sid]
            for row in questions:
                query = self.queries[row["id"]]
                base = self._shortlist(scene, row, query)
                skipped = "\n".join(c["text"] for c in base)
                for text in blocks(scene):
                    candidate = {"id": sid, "order": scene["order"], "text": text}
                    hits = Index(base + [candidate]).search(row, query)
                    if "\n".join(c["text"] for c in hits) != skipped:
                        selected.setdefault(sid, []).append(row)
                        break
        audit = dict(source_count=len(pairs), before=sum(map(len, pairs.values())),
                     eligible=len(selected), after=sum(map(len, selected.values())),
                     queries=self.queries,
                     kept={k: [r["id"] for r in group] for k, group in selected.items()})
        path.write_text(json.dumps(audit, ensure_ascii=False) + "\n")
        print("writer: reachable pairs", audit["after"], "/", audit["before"], flush=True)
        return selected

    @torch.no_grad()
    def __call__(self, scene, choices, future):
        if not future or any(r["order"] <= scene["order"] or r["id"] not in self.targets for r in future):
            raise ValueError("Writer credit requires future training questions")
        if self.reader.model.training:
            raise ValueError("Writer scoring requires eval mode")
        missing = [r for r in future if r["id"] not in self.queries]
        if missing:
            for r, (q, _) in zip(missing, self.reader.queries(missing, sample=False)):
                self.queries[r["id"]] = q
        base = {r["id"]: self._shortlist(scene, r, self.queries[r["id"]]) for r in future}
        options = blocks(scene)
        unique, references, returned = {}, {}, {}
        for c in dict.fromkeys([-1] + choices):
            extra = [] if c < 0 else [{"id": scene["id"], "order": scene["order"], "text": options[c]}]
            references[c] = []
            returned[c] = []
            for row in future:
                hits = Index(base[row["id"]] + extra).search(row, self.queries[row["id"]])
                key = (row["id"], "\n".join(h["text"] for h in hits) or "(none)")
                # Same model-visible prompt must be scored exactly once, including empty results.
                unique.setdefault(key, (row, hits))
                references[c].append(key)
                returned[c].append([h["id"] for h in hits])
        inputs = list(unique.values())
        prompts = [self.reader.reasoning_prompt(r, hits) for r, hits in inputs]
        turns = self.reader.generate(prompts, sample=False, limit=self.reader.reason_tokens,
                                     stop=[self.reader.end[0], self.reader.eos])
        traces = [self.reader.trace(r, self.queries[r["id"]], None, hits, t)
                  for (r, hits), t in zip(inputs, turns)]
        y = gold(self.reader, [r for r, _ in inputs], self.targets)
        values = self.reader.logprobs(traces).gather(1, y[:, None]).flatten().tolist()
        score = dict(zip(unique, values))
        delta = {c: [score[key] - score[skip] for key, skip in zip(keys, references[-1])]
                 for c, keys in references.items()}
        with self.audit_path.open("a") as f:
            print(json.dumps(dict(scene=scene["id"], future=[r["id"] for r in future],
                                  queries=[self.queries[r["id"]] for r in future], retrieved=returned,
                                  delta_logp=delta), allow_nan=False), file=f)
        return [sum(delta[c]) / len(future) for c in choices]
