"""Online Writer Dr. GRPO on a frozen causal retrieval bank, with fold-isolated rewards."""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields
import math
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any

from memory_engine.prompts import EMOTIONS
from memory_engine.store import _directory_lock
from route2_grpo.evaluation.rewrite_bank import checked_rewrite, generate_bank_rewrites, write_bank_snapshot
from route2_grpo.models import scorer as sc
from route2_grpo.models.recognizer import WRITER_TEMPLATE_VERSION, load_composite_store_snapshot
from route2_grpo.models.writer import build_writer_generation_messages, load_scene_specs, make_writer_generator
from route2_grpo.protocol.episode_manifest import digest, episode_group, file_hash, read_json, require, write_json
from route2_grpo.retrieval.prefix_index import CounterfactualDiff, FrozenPrefixIndex, QuerySpec
from route2_grpo.rewards.writer_outcome import compute_candidate_outcome_reward, score_writer_group
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic
from route2_grpo.training.train_recognizer_grpo import (
    _archive, _check_files, _restore_history, _save_policy, _tokenizer, compute_grpo_policy_loss,
    compute_sequence_token_logprobs, load_policy_and_ref_peft,
)
from route2_grpo.training.train_recognizer_sft import _validation_logits
from route2_grpo.training.train_scorer import StandaloneGoldVault, seed_everything

CHECKPOINT_GROUPS = {64, 128, 256, 512, 1024}


def _score_input(q, tool_output, sha):
    return dict(sample_id=q.sample_id, local_dialogue=q.local_dialogue, target=q.target,
                tool_output=tool_output, input_sha256=sha)


def _score_baseline(index, scorer_fn):
    by_fold = defaultdict(list)
    for q in index.queries:
        by_fold[q.fold].append(_score_input(q, q.baseline_tool_output, q.baseline_input_sha256))
    result = scorer_fn(by_fold)
    require(len(result) == len(index.queries) and all(
        result[q.sample_id]["input_sha256"] == q.baseline_input_sha256 for q in index.queries),
        "Scorer inputs disagree with frozen bank")
    return result


class ThreeFoldSharedScorer:
    """Three named adapters and three FP32 heads on one frozen decoder."""
    @classmethod
    def from_checkpoint_dir(cls, scorer_dir, model_name_or_path, *, expected_protocol_sha256,
                            device="cuda", offload_to_cpu=False, attn_implementation="sdpa",
                            max_seq_len=4608, batch_size=16):
        import torch
        from peft import PeftModel

        require(expected_protocol_sha256 and batch_size > 0 and max_seq_len > 0, "Invalid scorer configuration")
        self = cls()
        self.device = torch.device(device)
        self.offload_to_cpu = offload_to_cpu
        self.max_seq_len, self.batch_size = max_seq_len, batch_size
        self.tokenizer = sc._load_hf_tokenizer(model_name_or_path, trust_remote_code=False)
        backbone, _ = sc._load_hf_backbone(model_name_or_path, torch_dtype="bfloat16",
                                           attn_implementation=attn_implementation, trust_remote_code=False)
        sc._prepare_backbone_for_lora(backbone, gradient_checkpointing=False)
        self.heads = []
        for fold in range(3):
            path = Path(scorer_dir) / f"checkpoint_fold{fold}"
            head = torch.load(path / "classifier_head.pt", map_location="cpu", weights_only=True)
            sc.validate_head_metadata(head, expected_fold=fold, expected_protocol_sha256=expected_protocol_sha256)
            require(head["mode"] == "memory" and head["hidden_size"] == backbone.config.hidden_size,
                    f"Wrong memory scorer head for fold {fold}")
            if fold == 0:
                shared = PeftModel.from_pretrained(
                    backbone,
                    str(path / "lora_adapter"),
                    adapter_name=f"fold{fold}",
                    is_trainable=False,
                    autocast_adapter_dtype=True,
                )
                self.model = sc.LinearHeadScorer(shared, hidden_size=head["hidden_size"])
            else:
                sc.load_fp32_adapter(shared, path / "lora_adapter", f"fold{fold}", is_trainable=False)
            classifier = torch.nn.Linear(head["hidden_size"], len(EMOTIONS), dtype=torch.float32)
            require(all(t.dtype == torch.float32 for t in head["state_dict"].values()), "Expected FP32 head")
            classifier.load_state_dict(head["state_dict"], strict=True)
            self.heads.append(classifier.requires_grad_(False))
        self.model.classifier = self.heads[0]
        self.model.requires_grad_(False).eval()
        if not offload_to_cpu:
            self.model.to(self.device)
        return self

    def score_by_fold(self, items_by_fold: Mapping[int, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
        import torch
        require(all(type(f) is int and f in range(3) for f in items_by_fold), "Invalid scorer fold")
        result = {}
        try:
            if self.offload_to_cpu:
                self.model.to(self.device)
            with torch.inference_mode():
                for fold, items in items_by_fold.items():
                    if not items:
                        continue
                    self.model.backbone.set_adapter(f"fold{fold}")
                    # PEFT 0.14 set_adapter enables gradients on the selected LoRA.
                    self.model.backbone.requires_grad_(False)
                    self.model.classifier = self.heads[fold].to(self.device)
                    rendered = []
                    for item in items:
                        view = sc.render_scorer_input(item["local_dialogue"], item["target"],
                            tool_output=item["tool_output"], view="with_memory", tokenizer=self.tokenizer,
                            max_seq_len=self.max_seq_len)
                        require(item.get("input_sha256", view.input_sha256) == view.input_sha256,
                                f"Stale scorer input: {item['sample_id']}")
                        rendered.append((view, item["sample_id"]))
                    rendered.sort(key=lambda pair: pair[0].token_len)
                    for i in range(0, len(rendered), self.batch_size):
                        batch = rendered[i:i + self.batch_size]
                        tokens = self.tokenizer([v.text for v, _ in batch], padding=True,
                                                add_special_tokens=False, return_tensors="pt")
                        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                            output = self.model(input_ids=tokens.input_ids.to(self.device),
                                                attention_mask=tokens.attention_mask.to(self.device))
                        for (view, sid), lp in zip(batch, output["log_probs"].tolist(), strict=True):
                            require(sid not in result, f"Duplicate scoring request: {sid}")
                            result[sid] = dict(log_probs=lp, pred_emotion=EMOTIONS[lp.index(max(lp))],
                                               input_sha256=view.input_sha256)
        finally:
            if self.offload_to_cpu:
                self.model.cpu()
                for head in self.heads:
                    head.cpu()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        return result

    def score_all_queries_baseline(self, index: FrozenPrefixIndex) -> dict[str, dict[str, Any]]:
        return _score_baseline(index, self.score_by_fold)


def _assert_source(source, freeze_skip):
    if source.split != "train" or source.reference_record is None or (freeze_skip and source.reference_record.skipped):
        raise PermissionError(f"Ineligible training source: {source.record_id}")


def run_writer_group_step(source, index, baseline_scores, writer_gen_fn, scorer_fn, *, group_size=4,
                          freeze_skip=True, freeze_keywords=False, lambda_fact=.1, reward_scope="full_bank_sparse",
                          membership_churn_weight=1., target_sample_id=None):
    """Score one policy group. Give distinct variants of the same sample independent batch request IDs."""
    _assert_source(source, freeze_skip)
    require(group_size > 0, "Empty policy group")
    messages = build_writer_generation_messages(source)
    samples = list(writer_gen_fn([messages] * group_size))
    require(len(samples) == group_size, "Wrong number of Writer samples")
    rid = source.record_id
    queries = {q.sample_id: q for q in index.queries}
    if reward_scope == "single_target" and target_sample_id is None:
        hits = index.scene_to_old_hit_queries.get(rid, [])
        target = index.queries[hits[0]] if hits else next(
            (q for q in index.queries if q.searched and source.end_order < q.target_order and
             source.end_scene_pk != q.scene_pk), index.queries[0])
        target_sample_id = target.sample_id
    if reward_scope == "single_target":
        require(target_sample_id in queries, "Single reward target outside training cohort")
    checked, requests, by_fold = [], {}, defaultdict(list)
    for sample in samples:
        check = checked_rewrite(sample["text"], source, freeze_skip=freeze_skip, freeze_keywords=freeze_keywords)
        diff = (CounterfactualDiff(rid, rid, 0, [], {}, 0.) if check.hard_failed
                else index.query_counterfactual_diff(rid, check.record))
        checked.append((check, diff))
        for item in diff.changed_items:
            q = queries[item.sample_id]
            key = (q.fold, q.sample_id, item.new_input_sha256)
            if key not in requests:
                entry = _score_input(q, item.new_tool_output, item.new_input_sha256)
                # Preserve the originating sample_id separately for provenance.
                entry["query_sample_id"] = q.sample_id
                entry["sample_id"] = f"{q.sample_id}@{item.new_input_sha256}"
                requests[key] = entry["sample_id"]
                by_fold[q.fold].append(entry)
    scores = scorer_fn(by_fold) if requests else {}
    require(set(scores) == set(requests.values()), "Incomplete counterfactual scores")
    for (_, _, sha), request_id in requests.items():
        require(scores[request_id]["input_sha256"] == sha, "Counterfactual score/input mismatch")
    candidates, outcomes = [], []
    for sample, (check, diff) in zip(samples, checked, strict=True):
        new, old, new_preds, old_preds, meta = {}, {}, {}, {}, {}
        for item in diff.changed_items:
            sid = item.sample_id
            q = queries[sid]
            pred = scores[requests[q.fold, sid, item.new_input_sha256]]
            base = baseline_scores[sid]
            require(base["input_sha256"] == q.baseline_input_sha256, f"Stale reward baseline: {sid}")
            new[sid], old[sid] = pred["log_probs"], base["log_probs"]
            new_preds[sid], old_preds[sid] = pred["pred_emotion"], base["pred_emotion"]
            meta[sid] = {"gold_emotion": q.gold_emotion}
        outcome = compute_candidate_outcome_reward(diff, new, old, meta, check, total_queries=len(index.queries),
            lambda_fact=lambda_fact, scope=reward_scope, membership_churn_weight=membership_churn_weight,
            target_sample_id=target_sample_id, new_preds=new_preds, baseline_preds=old_preds)
        outcomes.append(outcome)
        candidates.append(dict(**sample, **asdict(outcome), hard_fail_reasons=check.hard_fail_reasons,
                               soft_penalty=check.soft_penalty, changed_counts=diff.counts_by_kind))
    group = score_writer_group(outcomes)
    for c, reward, advantage in zip(candidates, group.final_rewards, group.advantages, strict=True):
        c.update(reward=reward, advantage=advantage)
    return dict(record_id=rid, split=source.split, messages=messages, candidates=candidates,
                target_sample_id=target_sample_id, scored_inputs=len(requests), skip_update=group.skip_update)


def update_writer_policy(model, optimizer, group, *, clip_eps=.2, beta_kl=.02, max_grad_norm=1.):
    """Accumulate one equal-weight sequence loss per sampled continuation before the optimizer step."""
    import torch
    if group["skip_update"]:
        return
    model.eval()
    batches = []
    for candidate in group["candidates"]:
        prompt, completion = candidate["prompt_ids"], candidate["sampled_ids"]
        require(prompt and completion, "Writer trajectory is missing the exact sampled token IDs")
        ids = torch.tensor([prompt + completion], dtype=torch.long, device=model.device)
        labels = ids.clone()
        labels[:, :len(prompt)] = -100
        batches.append(dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids)))
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.set_adapter("sft_ref")
        try:
            references = [compute_sequence_token_logprobs(model, **batch) for batch in batches]
        finally:
            model.set_adapter("policy")
        old = [compute_sequence_token_logprobs(model, **batch) for batch in batches]
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    for batch, previous, ref, c in zip(batches, old, references, group["candidates"], strict=True):
        current = compute_sequence_token_logprobs(model, **batch)
        loss = compute_grpo_policy_loss(current, previous, ref, c["advantage"], batch["labels"][:, 1:] != -100,
                                       clip_eps=clip_eps, beta_kl=beta_kl)
        (loss / len(batches)).backward()
        c["policy_loss"] = loss.detach().item()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm,
                                   error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()


def refresh_writer_bank(index, specs, writer_gen_fn, scorer_fn, *, freeze_skip=True, freeze_keywords=False,
                        batch_size=16):
    """Return a new index and baseline together. Failed rewrites keep the current bank record."""
    bank, report = generate_bank_rewrites(index.store, specs, writer_gen_fn, scope="train_only",
                                          batch_size=batch_size, freeze_skip=freeze_skip,
                                          freeze_keywords=freeze_keywords)
    fresh = index.with_refreshed_bank({r.record_id: r for r in bank.fast_records if r != index.records[r.record_id]})
    return fresh, scorer_fn(fresh), report


def evaluate_writer_guardrails(memory_scores, dialog_scores, window, *, initial_kl=None, initial_fact_pass_rate=None,
                               fact_pass_rate=None, previous_report=None, index=None, specs=None, writer_gen_fn=None,
                               scorer_fn=None, **rewrite_options):
    """Optionally measure a fresh greedy policy without installing it as the training bank (including A6)."""
    if writer_gen_fn is not None or scorer_fn is not None:
        require(all(v is not None for v in (index, specs, writer_gen_fn, scorer_fn)), "Incomplete guardrail probe")
        _, memory_scores, rewrite = refresh_writer_bank(index, specs, writer_gen_fn, scorer_fn, **rewrite_options)
        fact_pass_rate = rewrite["fact_pass_rate"]
    require(memory_scores and memory_scores.keys() == dialog_scores.keys(), "Memory/dialog cohort mismatch")
    divergences = []
    for sid, row in memory_scores.items():
        p, q = row["log_probs"], dialog_scores[sid]["log_probs"]
        for vector in (p, q):
            require(len(vector) == len(EMOTIONS) and all(math.isfinite(x) for x in vector) and
                    math.isclose(math.fsum(math.exp(x) for x in vector), 1., abs_tol=1e-4), "Invalid KL vector")
        divergences.append(math.fsum(math.exp(a) * (a - b) for a, b in zip(p, q, strict=True)))
    kl = fmean(divergences)
    candidates = [c for group in window for c in group["candidates"]]
    valid = [c for c in candidates if not c["hard_failed"]]
    failures = len(candidates) - len(valid)
    hard_rate = failures / len(candidates) if candidates else 0.
    other = fmean(c["s_cf_non_neutral"] for c in valid) if valid else 0.
    neutral = fmean(c["s_cf_neutral"] for c in valid) if valid else 0.
    if fact_pass_rate is None:
        fact_pass_rate = 1. - hard_rate
    initial_kl = kl if initial_kl is None else initial_kl
    initial_fact_pass_rate = fact_pass_rate if initial_fact_pass_rate is None else initial_fact_pass_rate
    return dict(mean_kl_mem_dialog=kl, initial_kl=initial_kl, kl_collapse_alert=kl < .01 or kl < .5 * initial_kl,
                mean_s_cf_neutral=neutral, mean_s_cf_non_neutral=other,
                non_neutral_regression_alert=bool(other < 0 and previous_report and
                                                  previous_report["mean_s_cf_non_neutral"] < 0),
                candidates=len(candidates), hard_fail_count=failures, hard_fail_rate=hard_rate,
                hard_fail_alert=hard_rate > .05,
                fact_pass_rate=fact_pass_rate, initial_fact_pass_rate=initial_fact_pass_rate,
                fact_drop_alert=fact_pass_rate < initial_fact_pass_rate - .02)


def export_offline_m6_m7_from_rollouts(rollout_log_path, out_dir, *, min_reward_margin=.01,
                                       writer_gen_fn=None, scorer_fn=None) -> dict[str, Any]:
    """Export only observed trajectories. Replay never invokes the live generation/scoring callbacks."""
    require(math.isfinite(min_reward_margin) and min_reward_margin >= 0, "Invalid preference margin")
    sft, pairs = [], []
    for group in iter_jsonl(rollout_log_path):
        if group.get("split") != "train":
            raise PermissionError(f"Offline Writer source outside train: {group['record_id']}")
        valid = [c for c in group["candidates"] if not c["hard_failed"]]
        if not valid:
            continue
        require(all(math.isfinite(c["reward"]) for c in valid), "Invalid offline reward")
        best = max(valid, key=lambda c: c["reward"])
        worst = min(valid, key=lambda c: c["reward"])
        prompt = group["messages"]
        chosen = {"role": "assistant", "content": best["text"]}
        sft.append(dict(record_id=group["record_id"], split="train", messages=[*prompt, chosen], reward=best["reward"]))
        margin = best["reward"] - worst["reward"]
        if margin >= min_reward_margin and margin > 0 and best["text"] != worst["text"]:
            pairs.append(dict(record_id=group["record_id"], split="train", prompt=prompt, chosen=[chosen],
                              rejected=[{"role": "assistant", "content": worst["text"]}], reward_margin=margin))
    out = Path(out_dir)
    return dict(m6_count=write_jsonl_atomic(out / "m6_best_of_k_sft.jsonl", sft),
                m7_count=write_jsonl_atomic(out / "m7_dpo_pairs.jsonl", pairs))


def load_curriculum(path, key, specs, *, freeze_skip):
    queue = read_json(path)[key]
    require(isinstance(queue, list) and queue, f"Empty or invalid curriculum: {key}")
    for rid in queue:
        if rid not in specs:
            raise PermissionError(f"Curriculum source outside training whitelist: {rid}")
        _assert_source(specs[rid], freeze_skip)
    return queue


def _training_inputs(args):
    manifest = read_json(args.protocol_manifest)
    protocol = manifest["protocol_sha256"]
    require(protocol == digest({k: v for k, v in manifest.items() if k != "protocol_sha256"}) and
            file_hash(args.vault) == manifest["train_gold_vault_sha256"], "Protocol or vault checksum mismatch")
    vault = StandaloneGoldVault.load(args.vault)
    specs = load_scene_specs(args.scenes, allowed_splits={"train"}, allow_skipped=not args.freeze_skip,
                            assert_train_only=True)
    allowed = {rid for rid, src in manifest["writer_sources"].items() if src["split"] == "train" and
               (not args.freeze_skip or not src["skipped"])}
    require(set(specs) == allowed and all(spec.reference_record.skipped == manifest["writer_sources"][rid]["skipped"]
                                          for rid, spec in specs.items()), "Writer whitelist mismatch")
    source_bank = load_composite_store_snapshot(args.base_snapshot)
    require(all(source_bank._fast[rid] == spec.reference_record for rid, spec in specs.items()),
            "Initial base snapshot must contain original 016 train records")
    queue = load_curriculum(args.curriculum, args.curriculum_key, specs, freeze_skip=args.freeze_skip)

    queries = {}
    keys = [f.name for f in fields(QuerySpec) if not f.name.startswith("baseline_")]
    for row in iter_jsonl(args.mem_data):
        sid, fold = row["sample_id"], row["fold"]
        require(type(fold) is int and sid not in queries and row["protocol_sha256"] == protocol and
                manifest["fold_of_sample"].get(sid) == fold == vault.fold_of(sid) and
                row["episode_group"] == episode_group(row["season"], row["episode"]) and
                manifest["fold_of_episode"][row["episode_group"]] == fold and
                row["gold_emotion"] == vault.get_gold(sid), f"Wrong training population/fold: {sid}")
        queries[sid] = QuerySpec(**{k: row[k] for k in keys if k in row})
    dialog = {}
    for row in iter_jsonl(args.dialog_oof):
        sid = row["sample_id"]
        require(sid in queries and sid not in dialog and queries[sid].fold == row["fold"] and
                row["gold_emotion"] == queries[sid].gold_emotion, f"Invalid dialog OOF row: {sid}")
        dialog[sid] = row
    require(len(queries) == 9638 and queries.keys() == manifest["fold_of_sample"].keys() == dialog.keys(),
            "Incomplete OOF training cohort")
    return protocol, specs, source_bank, queue, list(queries.values()), dialog


def _identity(args):
    parent = read_json(args.writer_checkpoint / "sft_meta.json")
    require(parent["task"] == "writer" and parent["template_version"] == WRITER_TEMPLATE_VERSION and
            parent.get("stage") != "grpo" and parent == read_json(args.ref_dir / "sft_meta.json"),
            "Expected W_0 and its frozen SFT reference")
    for path in (args.writer_checkpoint, args.ref_dir):
        _check_files(path, parent)
    inputs = {key: file_hash(getattr(args, key)) for key in
              ("scenes", "curriculum", "base_snapshot", "mem_data", "dialog_oof", "vault", "protocol_manifest")}
    if args.initial_bank is not None:
        inputs["initial_bank"] = file_hash(args.initial_bank)
        inputs["initial_rewrite_report"] = file_hash(args.initial_rewrite_report)
    for fold in range(3):
        checkpoint = args.scorer_dir / f"checkpoint_fold{fold}"
        inputs[f"fold{fold}"] = digest([file_hash(checkpoint / name) for name in
            ("classifier_head.pt", "lora_adapter/adapter_config.json", "lora_adapter/adapter_model.safetensors")])
    settings = {k: v for k, v in vars(args).items() if not isinstance(v, Path) and
                k not in {"resume", "zip_checkpoints", "model_name_or_path", "scorer_device",
                          "offload_to_cpu", "batch_size", "scorer_batch_size"}}
    return parent, digest(dict(inputs=inputs, settings=settings, parent=parent,
                               implementation=file_hash(Path(__file__))))


def _load_initial_bank(args, specs, bank, parent):
    initial_rewrite = read_json(args.initial_rewrite_report)
    require(initial_rewrite["published"] and initial_rewrite["scope"] == "train_only" and
            initial_rewrite["target_count"] == len(specs) and
            initial_rewrite["freeze_skip"] == args.freeze_skip and
            initial_rewrite["freeze_keywords"] == args.freeze_keywords and
            initial_rewrite["sha256"] == file_hash(args.initial_bank) and
            initial_rewrite["provenance"]["writer_adapter_sha256"] == parent["adapter_sha256"] and
            initial_rewrite["provenance"]["scenes_sha256"] == file_hash(args.scenes) and
            initial_rewrite["provenance"]["base_sha256"] == file_hash(args.base_snapshot),
            "Initial W_0 rewrite report does not match the training inputs")
    prebuilt = load_composite_store_snapshot(args.initial_bank)
    require(prebuilt._fast.keys() == bank._fast.keys() and prebuilt._cards == bank._cards and
            all(prebuilt._fast[rid] == r for rid, r in bank._fast.items() if rid not in specs),
            "Initial W_0 bank changed a protected source or card")
    return prebuilt, initial_rewrite


def _save_checkpoint(args, model, optimizer, tokenizer, index, history, parent, signature, guardrail, log, final):
    import torch
    n = len(history)
    out = args.out_dir / f"groups_{n:09d}"
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        path = _save_policy(model, Path(tmp))
        diff = None
        if final:
            sc.disable_backbone_training_hooks(model)
            probe = tokenizer("Write a scene memory in English.", return_tensors="pt").input_ids.to(model.device)
            expected = _validation_logits(model, probe)
            sc.load_fp32_adapter(model, path, "reload_check", is_trainable=False)
            model.set_adapter("reload_check")
            try:
                diff = (_validation_logits(model, probe).float() - expected.float()).abs().max().item()
                require(diff == 0., f"Writer reload logits differ: {diff}")
            finally:
                model.set_adapter("policy")
                model.delete_adapter("reload_check")
        hashes = dict(adapter_sha256=file_hash(path / "adapter_model.safetensors"),
                      adapter_config_sha256=file_hash(path / "adapter_config.json"))
        meta = {**parent, **hashes, "stage": "grpo", "completed_groups": n, "reload_max_abs_diff": diff}
        write_json(path / "sft_meta.json", meta)
        bank_info = write_bank_snapshot(path / "background_bank.json", index.store)
        write_json(path / "guardrail_report.json", guardrail)
        torch.save(dict(optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()), path / "training.pt")
        write_jsonl_atomic(log, history)
        write_json(path / "progress.json", dict(completed=n, signature=signature, **hashes, log_sha256=file_hash(log),
                   bank_sha256=bank_info["sha256"], training_sha256=file_hash(path / "training.pt"),
                   guardrail_sha256=file_hash(path / "guardrail_report.json")))
        path.rename(out)
    write_json(args.out_dir / "guardrail_report.json", guardrail)
    if args.zip_checkpoints:
        _archive(out)


def _run(args):
    import torch
    protocol, specs, bank, queue, queries, dialog = _training_inputs(args)
    n = args.num_groups if args.num_groups is not None else len(queue)
    require(0 < n <= len(queue), "Requested group count exceeds the curriculum")
    parent, signature = _identity(args)
    out = args.out_dir
    marker = out / "run.json"
    log = out / "writer_grpo_rollout_log.jsonl"
    snapshots = sorted(p for p in out.glob("groups_[0-9]*") if p.is_dir())
    if marker.exists():
        require(args.resume and read_json(marker)["signature"] == signature, "Existing run or resume mismatch")
    else:
        require(not snapshots and not log.exists(), "Unexpected training artifacts without a run identity")
        write_json(marker, dict(signature=signature, protocol_sha256=protocol))
    start, history = 0, []
    policy = args.writer_checkpoint
    previous = None
    if snapshots:
        policy = snapshots[-1]
        start, history = _restore_history(policy, log, signature, n)
        state = read_json(policy / "progress.json")
        require(file_hash(policy / "background_bank.json") == state["bank_sha256"] and
                file_hash(policy / "guardrail_report.json") == state["guardrail_sha256"], "Resume state mismatch")
        previous = read_json(policy / "guardrail_report.json")
        write_json(out / "guardrail_report.json", previous)
        if args.zip_checkpoints:
            for snapshot in snapshots:
                if not snapshot.with_suffix(".zip").exists():
                    _archive(snapshot)
        if start == n:
            require(read_json(policy / "sft_meta.json")["reload_max_abs_diff"] == 0., "Missing final reload check")
            return
        bank = load_composite_store_snapshot(policy / "background_bank.json")
    if not snapshots and args.initial_bank is not None:
        bank, initial_rewrite = _load_initial_bank(args, specs, bank, parent)
    seed_everything(args.seed)
    scorer = ThreeFoldSharedScorer.from_checkpoint_dir(args.scorer_dir, args.model_name_or_path,
        expected_protocol_sha256=protocol, device=args.scorer_device, offload_to_cpu=args.offload_to_cpu,
        batch_size=args.scorer_batch_size, max_seq_len=args.scorer_max_seq_len)
    tokenizer = _tokenizer(args, parent)
    model = load_policy_and_ref_peft(args.model_name_or_path, policy, args.ref_dir)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.)
    limits = dict(max_new_tokens=args.max_new_tokens, max_seq_len=args.max_seq_len)
    sample = make_writer_generator(model, tokenizer, sample=True, temperature=1., top_p=1., **limits)
    greedy = make_writer_generator(model, tokenizer, sample=False, **limits)
    options = dict(batch_size=args.batch_size, freeze_skip=args.freeze_skip, freeze_keywords=args.freeze_keywords)
    if not snapshots and args.initial_bank is None:
        bank, initial_rewrite = generate_bank_rewrites(bank, specs, greedy, scope="train_only", **options)
    index = FrozenPrefixIndex.build(bank, queries, tokenizer=scorer.tokenizer, max_seq_len=args.scorer_max_seq_len)
    del bank
    baseline = scorer.score_all_queries_baseline(index)
    if snapshots:
        saved = torch.load(policy / "training.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
    else:
        previous = evaluate_writer_guardrails(baseline, dialog, [], fact_pass_rate=initial_rewrite["fact_pass_rate"])
        write_json(out / "initial_guardrail_report.json", previous)
    def update_fn(group):
        update_writer_policy(model, optimizer, group, clip_eps=args.clip_eps, beta_kl=args.beta_kl,
                             max_grad_norm=args.max_grad_norm)

    def save_fn(index, history, report, final):
        _save_checkpoint(args, model, optimizer, tokenizer, index, history, parent, signature, report, log, final)

    _run_groups(queue[:n], specs, index, baseline, dialog, previous, history, args, sample, greedy,
                scorer.score_by_fold, scorer.score_all_queries_baseline, update_fn, save_fn)


def _run_groups(queue, specs, index, baseline, dialog, previous, history, args, sample, greedy, scorer_fn,
                baseline_fn, update_fn, save_fn):
    options = dict(batch_size=args.batch_size, freeze_skip=args.freeze_skip, freeze_keywords=args.freeze_keywords)
    n = len(queue)
    window = []
    for i in range(len(history), n):
        group = run_writer_group_step(specs[queue[i]], index, baseline, sample, scorer_fn,
            group_size=getattr(args, "group_size", 4),
            freeze_skip=args.freeze_skip, freeze_keywords=args.freeze_keywords, lambda_fact=args.lambda_fact,
            reward_scope=args.reward_scope, target_sample_id=args.target_sample_id,
            membership_churn_weight=args.membership_churn_weight)
        update_fn(group)
        completed = i + 1
        group["completed_groups"] = completed
        history.append(group)
        window.append(group)
        refreshed = bool(args.refresh_every and completed % args.refresh_every == 0)
        if refreshed:
            index, baseline, rewrite = refresh_writer_bank(index, specs, greedy, baseline_fn,
                                                          **options)
            group["background_refresh"] = rewrite
        if completed in CHECKPOINT_GROUPS or completed % args.save_every == 0 or completed == n:
            # At non-refresh checkpoints measure the current Writer on a temporary
            # bank, preserving the training index and its exact reward baseline.
            probe = (dict(fact_pass_rate=rewrite["fact_pass_rate"]) if refreshed else
                     dict(index=index, specs=specs, writer_gen_fn=greedy, scorer_fn=baseline_fn,
                          **options))
            previous = evaluate_writer_guardrails(baseline, dialog, window, previous_report=previous,
                initial_kl=previous["initial_kl"], initial_fact_pass_rate=previous["initial_fact_pass_rate"], **probe)
            previous.update(completed_groups=completed, window_groups=len(window), refreshed_training_bank=refreshed)
            save_fn(index, history, previous, completed == n)
            window.clear()
            print(f"Writer groups {completed}/{n}, mean memory/dialog KL {previous['mean_kl_mem_dialog']:.5f}",
                  flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("scenes", "all_scenes_3552.jsonl"), ("base-snapshot", "composite_memory_016_023.json"),
                          ("curriculum", "step5_curriculum_80_20.json"), ("dialog-oof", "oof_dialog_9638.jsonl"),
                          ("mem-data", "train_all_mem_from_sft_9638.jsonl"), ("vault", "train_gold_vault.json"),
                          ("protocol-manifest", "protocol_manifest.json"), ("writer-checkpoint", "W_0"),
                          ("ref-dir", "writer_sft_ref")):
        p.add_argument("--" + name, type=Path, default=Path(default))
    p.add_argument("--initial-bank", type=Path, help="Precomputed train_only W_0 snapshot, otherwise generate it")
    p.add_argument("--initial-rewrite-report", type=Path, help="Defaults to rewrite_report.json next to --initial-bank")
    p.add_argument("--scorer-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--curriculum-key", default="curriculum_80_20")
    p.add_argument("--reward-scope", choices=("full_bank_sparse", "old_hits_only", "single_target", "binary_01"),
                   default="full_bank_sparse")
    p.add_argument("--target-sample-id", help="Single-target ablation (default: first old hit, then first eligible search, then first query)")
    p.add_argument("--freeze-keywords", action="store_true")
    p.add_argument("--freeze-skip", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--allow-skip", dest="freeze_skip", action="store_false")
    p.add_argument("--lambda-fact", type=float, default=.1)
    p.add_argument("--membership-churn-weight", type=float, default=1.)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--refresh-every", type=int, default=128)
    p.add_argument("--save-every", type=int, default=128)
    p.add_argument("--num-groups", type=int)
    p.add_argument("--batch-size", type=int, default=16, help="Greedy Writer rewrite batch size")
    p.add_argument("--scorer-batch-size", type=int, default=16)
    p.add_argument("--scorer-max-seq-len", type=int, default=4608)
    p.add_argument("--scorer-device", default="cuda")
    p.add_argument("--max-seq-len", type=int, default=6144)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--clip-eps", type=float, default=.2)
    p.add_argument("--beta-kl", type=float, default=.02)
    p.add_argument("--max-grad-norm", type=float, default=1.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offload-to-cpu", "--scorer-offload", dest="offload_to_cpu", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--zip-checkpoints", action="store_true")
    args = p.parse_args(argv)
    if args.initial_bank is not None and args.initial_rewrite_report is None:
        args.initial_rewrite_report = args.initial_bank.with_name("rewrite_report.json")
    require(args.initial_bank is not None or args.initial_rewrite_report is None,
            "--initial-rewrite-report requires --initial-bank")
    require(args.refresh_every >= 0 and args.save_every > 0 and args.lr > 0 and args.max_grad_norm > 0 and
            0 < args.clip_eps < 1 and args.beta_kl >= 0, "Invalid training parameters")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with _directory_lock(args.out_dir, exclusive=True):
        _run(args)


if __name__ == "__main__":
    main()
