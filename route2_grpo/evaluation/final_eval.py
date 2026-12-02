"""Sealed Scheme A final evaluation. Run with --help for the CPU and GPU entry points."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Literal
import uuid

FRIENDS = Path(__file__).resolve().parents[2]
if str(FRIENDS) not in sys.path:
    sys.path.insert(0, str(FRIENDS))

from memory_engine import retriever
from memory_engine.db import get_local_context, load_exp014_flags, load_meld_targets
from memory_engine.prompts import EMOTIONS, format_retrieval_tool_output
from memory_engine.store import MemoryStore, _directory_lock
from route2_grpo.data.blind_queries import RETRIEVAL
from route2_grpo.models import recognizer as rec
from route2_grpo.models.scorer import HAS_TORCH, render_scorer_input
from route2_grpo.protocol.episode_manifest import (
    ANON_DB_PATH, EXP014_DIR, SCHEME_A_PATH, digest, episode_group, file_hash,
    load_episode_split_map, read_json, require, write_json,
)
from route2_grpo.training.export_dialog_scorer_data import iter_jsonl, write_jsonl_atomic
from route2_grpo.training.infer_recognizer_oof import _group_counts
from route2_grpo.training.train_scorer import _metrics_from_group_picks, _summarize_bootstrap_samples

POPULATION = {"dev": (899, 16), "test": (2977, 37)}
CONFIRMATORY = (("M8_full", "M1_indep"), ("M8_full", "M4"), ("M8_unseen", "M4"))
EXPLORATORY = (("M8_full", "M5"), ("M4", "M2"), ("M8_full", "M9"), ("M5", "M4"),
               ("M3", "M2"), ("A2_11", "A2_mismatched"), ("M4", "M4_mismatched"),
               ("M8_full", "M8_full_mismatched"))
META = ("sample_id", "split", "season", "episode", "episode_group", "scene_pk", "target_order",
        "exp014_needs_long_history")
_CALLBACK_PROCESS = uuid.uuid4().hex
TEST_LOCK = "Refusing to unseal test_all gold labels without explicit unseal_test_gold=True"


def _blind(value):
    if isinstance(value, Mapping):
        if "gold_emotion" in value:
            raise AssertionError("gold_emotion is forbidden in blind inputs")
        for child in value.values():
            _blind(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _blind(child)


def export_sealed_eval_splits(out_dir, *, db_path=ANON_DB_PATH, scheme_a_path=SCHEME_A_PATH,
                              exp014_dir=EXP014_DIR, context_mode="meld_dialog", window=12) -> dict[str, Any]:
    root = Path(out_dir)
    subsets = read_json(scheme_a_path)["subsets"]
    owners = {}
    for split in ("train", "dev", "test"):
        for sid in subsets[split + "_all"]:
            require(sid not in owners, "Duplicate or overlapping Scheme A sample")
            owners[sid] = split
    episodes = load_episode_split_map(scheme_a_path)
    groups = {}
    for coords, split in episodes.items():
        group = episode_group(*coords)
        require(groups.setdefault(group, split) == split, "Overlapping physical episode")
    for s, (n, e) in POPULATION.items():
        manifest_groups = sum(owner == s for owner in groups.values())
        require(len(subsets[s + "_all"]) == n and manifest_groups == e,
                f"Frozen Scheme A {s}_all lists {manifest_groups} episode groups; the protocol requires {e}. "
                "Resolve the split specification before exporting.")
    flags = load_exp014_flags(exp014_dir)
    rows = {s: [] for s in POPULATION}
    vaults = {s: {} for s in POPULATION}
    seen = set()
    for target in load_meld_targets(db_path):
        sid = target.sample_id
        if sid not in owners:
            continue
        split = owners[sid]
        coords = (target.season, target.episode)
        require(sid not in seen and episodes[coords] == split, "Sample/episode split mismatch")
        seen.add(sid)
        if split == "train":
            continue
        group = episode_group(*coords)
        gold = target.evaluation_only["gold_emotion"]
        require(gold in EMOTIONS, "Unknown MELD label")
        history = get_local_context(db_path, target, mode=context_mode, window=window)
        row = dict(sample_id=sid, split=split, season=target.season, episode=target.episode,
                   episode_group=group, target_order=target.target_order, scene_pk=target.scene_pk,
                   local_dialogue=[dict(speaker=t.speaker, text=t.text) for t in history],
                   target=target.actor_input(), exp014_needs_long_history=flags[sid]["needs_long_history"])
        _blind(row)
        rows[split].append(row)
        vaults[split][sid] = dict(gold_emotion=gold, episode_group=group, split=split)
    require(seen == owners.keys(), "Scheme A population missing from anonymous DB")
    for s, (n, e) in POPULATION.items():
        require((len(rows[s]), len({r["episode_group"] for r in rows[s]})) == (n, e),
                f"Invalid {s} population")
    directory = root / "sealed_vaults"
    directory.mkdir(parents=True, exist_ok=True)
    summary = {}
    with _directory_lock(directory, exclusive=True):
        for s, (n, e) in POPULATION.items():
            path = root / f"{s}_all_eval_{n}.jsonl"
            vault_path = directory / f"{s}_gold_vault.json"
            write_jsonl_atomic(path, rows[s])
            for row in iter_jsonl(path):
                _blind(row)
            write_json(vault_path, vaults[s])
            summary[s] = dict(eval_path=str(path), vault_path=str(vault_path), count=n, episode_groups=e)
    return summary


def apply_card_ablation(store: MemoryStore, mode: Literal["normal", "none", "mismatched"],
                        *, seed: int = 42) -> MemoryStore:
    if mode == "normal":
        return store
    require(mode in ("none", "mismatched"), "Unknown card ablation")
    result = MemoryStore()
    result._fast = store._fast
    if mode == "none":
        return result
    seasons = defaultdict(list)
    for card in store.character_cards:
        seasons[card.season_end].append(card)
    rng = random.Random(seed)
    for season, cards in sorted(seasons.items()):
        # Group identical bodies together. Rotating by the largest multiplicity
        # ensures a different body at every position whenever that is possible.
        cards.sort(key=lambda c: c.card_id)
        rng.shuffle(cards)
        bodies = defaultdict(list)
        for card in cards:
            bodies[(tuple(card.traits_habits), tuple(card.relationships), tuple(card.recent_arcs))].append(card)
        offset = max(map(len, bodies.values()))
        require(2 * offset <= len(cards), f"No text derangement exists for season {season}")
        cards = [c for group in bodies.values() for c in group]
        for card, donor in zip(cards, cards[offset:] + cards[:offset], strict=True):
            require(card.character.casefold() != donor.character.casefold(), "Duplicate seasonal character")
            result.save_character_card(replace(card, traits_habits=donor.traits_habits,
                                               relationships=donor.relationships, recent_arcs=donor.recent_arcs))
    return result


def apply_fast_ablation(store: MemoryStore, *, disable_fast: bool = False) -> MemoryStore:
    if not disable_fast:
        return store
    result = MemoryStore()
    result._cards = store._cards
    return result


def _retrieve(row, query, store):
    params = dict(RETRIEVAL)
    k = params.pop("bm25_slots") + params["recency_slots"]
    require((k, params["recency_slots"]) == (7, 2), "Final evaluation requires 5+2 retrieval")
    result = retriever.retrieve(store, query, target_order=row["target_order"], target_season=row["season"],
                                current_scene_pk=row["scene_pk"], top_k=k, **params)
    hits = []
    for hit in result.fast_records:
        r = hit.record
        if r.end_order >= row["target_order"] or r.end_scene_pk == row["scene_pk"]:
            raise AssertionError(f"Noncausal fast record: {r.record_id}")
        hits.append(dict(record_id=r.record_id, end_order=r.end_order, end_scene_pk=r.end_scene_pk,
                         slot_source=hit.slot_source, score=hit.score, matched_people=hit.matched_people,
                         matched_keywords=hit.matched_keywords, status=r.status, keywords=r.keywords,
                         what_happened=r.what_happened, emotion_relation=r.emotion_relation))
    if any(c.season_end >= row["season"] for c in result.character_cards):
        raise AssertionError("Noncausal slow card")
    return dict(tool_output=format_retrieval_tool_output(result, current_season=row["season"],
                                                         current_episode=row["episode"]),
                recalled_fast_records=hits, recalled_card_ids=[c.card_id for c in result.character_cards])


def _logs(values):
    require(len(values) == len(EMOTIONS) and all(math.isfinite(x) and x <= 0 for x in values)
            and math.isclose(math.fsum(map(math.exp, values)), 1., abs_tol=2e-5),
            "Expected seven normalized natural log probabilities in MELD order")
    return list(values)


def _infer_batch(rows, store, arm_mode, generate, scorer_fn):
    dialog = arm_mode == "dialog_only"
    builder = rec.build_dialog_only_inference_messages if dialog else rec.build_round1_inference_messages
    parser = rec.parse_dialog_only_output if dialog else rec.parse_round1_output
    prompts = [builder(r["local_dialogue"], r["target"]) for r in rows]
    predictions, pending, followups = [], [], []
    for r, raw in zip(rows, generate(prompts), strict=True):
        first = parser(raw)
        searched = first["action"] == "search_memory"
        pred = {key: r[key] for key in META}
        pred.update(searched=searched, query=first.get("query"), r1_action=first["action"],
                    r1_raw=raw, r1_strict_format_ok=first["strict_format_ok"], r1_error=first["error"],
                    r2_raw=None, r2_strict_format_ok=None, r2_error=None, pred_emotion=first["emotion"],
                    tool_output=None, recalled_card_ids=[], recalled_fast_records=[])
        if searched:
            pred.update(_retrieve(r, pred["query"], store))
            followups.append(rec.build_round2_inference_messages(r["local_dialogue"], r["target"], raw,
                                                                 pred["query"], pred["tool_output"]))
            pending.append(pred)
        predictions.append(pred)
    if pending:
        for pred, raw in zip(pending, generate(followups), strict=True):
            second = rec.parse_round2_output(raw)
            pred.update(r2_raw=raw, r2_strict_format_ok=second["strict_format_ok"],
                        r2_error=second["error"], pred_emotion=second["emotion"])
    if scorer_fn is not None:
        inputs = [dict(local_dialogue=r["local_dialogue"], target=r["target"], tool_output=p["tool_output"])
                  for r, p in zip(rows, predictions, strict=True)]
        for item, pred, score in zip(inputs, predictions, scorer_fn(inputs), strict=True):
            # GPU scorer supplies the hash after its own tokenization/truncation.
            if isinstance(score, Mapping):
                logs, sha = score["log_probs"], score["input_sha256"]
            else:
                logs, sha = score, render_scorer_input(**item).input_sha256
            require(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha), "Invalid scorer input SHA-256")
            pred.update(log_probs=_logs(logs), input_sha256=sha)
    return predictions


def run_arm_inference(rows, store: MemoryStore, *, arm_name: str, arm_mode: Literal["two_step", "dialog_only"],
                      recognizer_gen_fn, out_dir, scorer_fn=None, batch_size=16, run_signature=None):
    """Callbacks take batches in input order. Give injected models a stable run_signature for cross-process resume."""
    rows = list(rows)
    _blind(rows)
    require(rows and batch_size > 0 and arm_mode in ("two_step", "dialog_only"), "Invalid inference settings")
    require(re.fullmatch(r"[A-Za-z0-9_-]+", arm_name), "Invalid arm name")
    require(len({r["sample_id"] for r in rows}) == len(rows) and
            len({r["split"] for r in rows}) == 1 and rows[0]["split"] in POPULATION, "Invalid blind population")
    if run_signature is None:
        # Opaque injected callables have no serializable weights. Resume only in
        # this process with these exact callables unless the caller identifies them.
        run_signature = [_CALLBACK_PROCESS, id(recognizer_gen_fn), id(scorer_fn)]
    input_digest = digest(rows)
    signature = digest([arm_name, arm_mode, run_signature, batch_size, input_digest, scorer_fn is not None,
                        RETRIEVAL, [asdict(r) for r in store.fast_records],
                        [asdict(c) for c in store.character_cards], file_hash(Path(__file__))])
    root = Path(out_dir)
    state = root / ".batches" / arm_name
    state.mkdir(parents=True, exist_ok=True)
    predictions = []
    with _directory_lock(state, exclusive=True):
        manifest = state / "signature.json"
        if manifest.exists():
            require(read_json(manifest) == signature, "Resume inputs changed; select a new output directory")
        else:
            write_json(manifest, signature)
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            shard = state / f"{i:06d}.jsonl"
            if shard.exists():
                preds = list(iter_jsonl(shard))
                _blind(preds)
                require([r["sample_id"] for r in preds] == [r["sample_id"] for r in batch],
                        "Resume batch sample mismatch")
            else:
                preds = _infer_batch(batch, store, arm_mode, recognizer_gen_fn, scorer_fn)
                for pred in preds:
                    pred.update(arm_name=arm_name, arm_mode=arm_mode, eval_input_sha256=input_digest)
                    if isinstance(run_signature, Mapping) and "reader" in run_signature:
                        pred["reader_sha256"] = digest([run_signature["model"], run_signature["reader"]])
                        if scorer_fn is not None:
                            pred["scorer_sha256"] = digest([run_signature["model"], run_signature["scorer"]])
                write_jsonl_atomic(shard, preds)
            predictions.extend(preds)
        write_jsonl_atomic(root / f"preds_{arm_name}.jsonl", predictions)
    return predictions




def holm_bonferroni(p_values: Mapping[str, float], *, alpha: float = .05) -> dict[str, dict[str, Any]]:
    require(0 <= alpha <= 1 and all(0 <= p <= 1 for p in p_values.values()), "Invalid probability")
    result = {}
    adjusted = 0.
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: (item[1], item[0])), 1):
        adjusted = min(1., max(adjusted, (len(p_values) - rank + 1) * p))
        result[name] = dict(raw_p=p, adjusted_p=adjusted, rank=rank, reject_at_alpha=adjusted <= alpha)
    return result


def _aligned(rows, vault):
    """Bind predictions to vault order. Never infer gold or group ownership from arm order."""
    index = {}
    for row in rows:
        _blind(row)
        sid = row["sample_id"]
        require(sid in vault and sid not in index, "Unknown or duplicate sample_id")
        g = vault[sid]
        require(row["episode_group"] == g["episode_group"] and g["gold_emotion"] in EMOTIONS,
                f"Episode or gold label mismatch for {sid}")
        if "split" in row:
            require(row["split"] == g["split"], "Scheme A split mismatch")
        if "season" in row and "episode" in row:
            require(episode_group(row["season"], row["episode"]) == g["episode_group"], "Coordinate mismatch")
        require(row["pred_emotion"] is None or row["pred_emotion"] in EMOTIONS, "Unknown prediction")
        if row.get("log_probs") is not None:
            _logs(row["log_probs"])
        index[sid] = {**row, "gold_emotion": g["gold_emotion"]}
    require(vault and index.keys() == vault.keys(), "Incomplete sample_id coverage")
    require(len({r.get("log_probs") is not None for r in index.values()}) == 1, "Partial scorer coverage")
    return [index[sid] for sid in sorted(vault)]


def _logp(row):
    return row["log_probs"][EMOTIONS.index(row["gold_emotion"])]


def _has_logs(rows):
    return bool(rows) and rows[0].get("log_probs") is not None


def _bootstrap(n_groups, evaluate, iterations, seed, *, tails=False):
    """evaluate receives the same sampled episode indices for all arms and endpoints."""
    require(n_groups and iterations > 0, "No episodes or invalid bootstrap iterations")
    population = range(n_groups)
    point = evaluate(population)
    samples = {k: [] for k in point}
    rng = random.Random(seed)
    for _ in range(iterations):
        for k, value in evaluate(rng.choices(population, k=n_groups)).items():
            if value is not None:
                samples[k].append(value)
    result = {}
    for k, values in samples.items():
        if not values:
            result[k] = None
            continue
        stats = _summarize_bootstrap_samples(point[k], values)
        stats["bootstrap_valid"] = len(values)
        if tails:
            below = sum(x <= 0 for x in values) / len(values)
            above = sum(x >= 0 for x in values) / len(values)
            stats.update(p_boot_le_zero=below, p_two_sided=min(1., 2 * min(below, above)))
        result[k] = stats
    return result


def _groups(rows, episodes):
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["episode_group"]].append(r)
    return [by_group[e] for e in episodes]


def _metric_table(groups):
    counts = []
    for group in groups:
        n, correct, _, tp, support, predicted = _group_counts(group)
        nll = -math.fsum(map(_logp, group)) if _has_logs(group) else 0.
        counts.append((n, correct, nll, tp, support, predicted))
    return list(zip(*counts))


def _pair_estimator(a, b):
    episodes = sorted({r["episode_group"] for r in a})
    ga, gb = _groups(a, episodes), _groups(b, episodes)
    ta, tb = _metric_table(ga), _metric_table(gb)
    paired = _has_logs(a) and _has_logs(b)
    if paired:
        gain = [math.fsum(_logp(x) - _logp(y) for x, y in zip(left, right, strict=True))
                for left, right in zip(ga, gb, strict=True)]

    def evaluate(picks):
        ma, mb = (_metrics_from_group_picks(picks, *table) for table in (ta, tb))
        values = {key: ma[i] - mb[i] for i, key in enumerate(("delta_w_f1", "delta_m_f1", "delta_acc"))}
        if paired:
            values["delta_nll"] = math.fsum(gain[i] for i in picks) / sum(ta[0][i] for i in picks)
        return values
    return episodes, evaluate


def paired_episode_bootstrap(arm_a_rows, arm_b_rows, gold_vault, *, iterations=10000, seed=42) -> dict[str, Any]:
    a, b = (_aligned(rows, gold_vault) for rows in (arm_a_rows, arm_b_rows))
    episodes, evaluate = _pair_estimator(a, b)
    result = _bootstrap(len(episodes), evaluate, iterations, seed, tails=True)
    if _has_logs(a) and _has_logs(b):
        result["mean_kl_a_b"] = math.fsum(math.exp(x) * (x-y) for ra, rb in zip(a, b, strict=True)
                                          for x, y in zip(ra["log_probs"], rb["log_probs"], strict=True)) / len(a)
    return dict(count=len(a), num_episode_groups=len(episodes), iterations=iterations, seed=seed, **result)


def _single_summary(rows, episodes, iterations, seed):
    if not rows:
        return dict(count=0, bootstrap={})
    groups = _groups(rows, episodes)
    table = _metric_table(groups)
    searched = [sum(r["searched"] for r in g) for g in groups]
    strict = [sum(bool(r["r1_strict_format_ok"] and (not r["searched"] or r["r2_strict_format_ok"]))
                  for r in g) for g in groups]
    keys = ["weighted_f1", "macro_f1", "accuracy"]
    if _has_logs(rows):
        keys.append("mean_nll")

    def evaluate(picks):
        n = sum(table[0][i] for i in picks)
        if not n:
            return {}
        values = dict(zip(keys, _metrics_from_group_picks(picks, *table)))
        values.update(search_rate=sum(searched[i] for i in picks) / n,
                      strict_format_rate=sum(strict[i] for i in picks) / n)
        return values

    cm = [[0] * len(EMOTIONS) for _ in EMOTIONS]
    invalid = [0] * len(EMOTIONS)
    for r in rows:
        g = EMOTIONS.index(r["gold_emotion"])
        if r["pred_emotion"] is None:
            invalid[g] += 1
        else:
            cm[g][EMOTIONS.index(r["pred_emotion"])] += 1
    return dict(count=len(rows), num_episode_groups=sum(bool(g) for g in groups), confusion_matrix=cm,
                invalid_by_gold=invalid, **evaluate(range(len(groups))),
                bootstrap=_bootstrap(len(groups), evaluate, iterations, seed))


def compute_leave_one_season_out(arm_a_rows, arm_b_rows, gold_vault) -> dict[str, dict[str, float]]:
    a, b = (_aligned(rows, gold_vault) for rows in (arm_a_rows, arm_b_rows))
    episodes, evaluate = _pair_estimator(a, b)
    result = {}
    for season in range(1, 10):
        key = f"S{season:02d}"
        kept = [i for i, ep in enumerate(episodes) if not ep.startswith(key + "E")]
        estimates = evaluate(kept) if kept else {}
        result[key] = {k: estimates.get(k) for k in ("delta_w_f1", "delta_nll")}
    return result


_CONFLICT = re.compile(r"\b(anger|angry|furious|sad(?:ness)?|fear(?:ful)?|afraid|disgust(?:ed)?|"
                       r"jealous(?:y)?|resent\w*|conflict\w*|fight\w*|fought|argu\w*|betray\w*|upset|hurt)\b", re.I)


def _old_conflict(row):
    for hit in row["recalled_fast_records"]:
        if hit.get("status") in ("unresolved", "secret"):
            return True
        words = [*hit.get("keywords", []), *hit.get("emotion_relation", []), hit.get("what_happened", "")]
        if _CONFLICT.search(" ".join(words)):
            return True
    return False


def compute_slow_card_interaction(cell_00, cell_01, cell_10, cell_11, gold_vault, *,
                                  iterations=10000, seed=42) -> dict[str, Any]:
    """Fix the conflict cohort using the fast-only intervention (10) before comparing cells."""
    cells = [_aligned(rows, gold_vault) for rows in (cell_00, cell_01, cell_10, cell_11)]
    require(all(_has_logs(rows) for rows in cells), "H3 needs audit scorer outputs in all four cells")
    episodes = sorted({r["episode_group"] for r in cells[0]})
    result = {}
    for name in ("overall", "old_conflict_neutral"):
        indices = [i for i, r in enumerate(cells[2]) if name == "overall" or
                   (r["gold_emotion"] == "neutral" and _old_conflict(r))]
        if not indices:
            result[name] = dict(count=0, cells={}, h_slow=None)
            continue
        tables = []
        for rows in cells:
            groups = _groups([rows[i] for i in indices], episodes)
            tables.append([(len(g), -math.fsum(map(_logp, g)), sum(r["gold_emotion"] == "neutral" for r in g),
                            sum(r["gold_emotion"] == "neutral" and r["pred_emotion"] != "neutral" for r in g))
                           for g in groups])

        def evaluate(picks):
            values = {}
            for key, table in zip(("00", "01", "10", "11"), tables, strict=True):
                n, loss, neutral, errors = map(sum, zip(*(table[i] for i in picks)))
                if not n:
                    return {}
                values["nll_" + key] = loss / n
                values["neutral_error_" + key] = errors / neutral if neutral else None
            values["h_slow"] = ((values["nll_10"] - values["nll_11"])
                                - (values["nll_00"] - values["nll_01"]))
            return values

        estimates = _bootstrap(len(episodes), evaluate, iterations, seed)
        result[name] = dict(count=len(indices), h_slow=estimates["h_slow"], cells={
            key: dict(mean_nll=estimates["nll_" + key], neutral_error_rate=estimates["neutral_error_" + key])
            for key in ("00", "01", "10", "11")})
    return result


def compute_proxy_gap_and_churn_diagnostics(arm_base_rows, arm_new_rows, gold_vault) -> dict[str, Any]:
    base, new = (_aligned(rows, gold_vault) for rows in (arm_base_rows, arm_new_rows))
    scored = _has_logs(base) and _has_logs(new)
    up_down = down_up = agreement = common = old_slots = new_slots = same_queries = 0
    for old, cur in zip(base, new, strict=True):
        if scored:
            gain = _logp(cur) - _logp(old)
            correct = (cur["pred_emotion"] == cur["gold_emotion"]) - (old["pred_emotion"] == old["gold_emotion"])
            up_down += gain > 0 and correct < 0
            down_up += gain < 0 and correct > 0
            agreement += ((gain > 0) - (gain < 0)) == correct
        if old["searched"] and cur["searched"] and old["query"] == cur["query"]:
            require(old["query"] is not None, "Missing search query")
            same_queries += 1
            slots = [{h["record_id"] for h in r["recalled_fast_records"]} for r in (old, cur)]
            common += len(slots[0] & slots[1])
            old_slots += len(slots[0])
            new_slots += len(slots[1])
    n = len(base)
    old_rate, new_rate = (sum(r["searched"] for r in rows) / n for rows in (base, new))
    return dict(count=n, scorer_pairs=n if scored else 0, proxy_up_reader_down_rate=up_down/n if scored else None,
                proxy_down_reader_up_rate=down_up/n if scored else None,
                sign_agreement_rate=agreement/n if scored else None, same_query_count=same_queries,
                base_slots=old_slots, new_slots=new_slots, retained_slots=common,
                slot_retention_rate=common/old_slots if old_slots else None,
                slot_dropout_rate=(old_slots-common)/old_slots if old_slots else None,
                slot_entry_rate=(new_slots-common)/new_slots if new_slots else None,
                base_search_rate=old_rate, new_search_rate=new_rate, delta_search_rate=new_rate-old_rate)


def compute_query_transfer(oof_rows, deployment_rows, *, oof_gains=None, deployment_gains=None):
    """Compare query policies on their own populations; only common IDs support paired overlap.

    Population slot overlap is histogram intersection of normalized fast-record
    frequencies. Effect attenuation is OOF gain minus deployment gain, in the
    supplied endpoint's units (W-F1 fraction or nats per utterance).
    """
    def summarize(rows):
        by_id, frequencies = {}, Counter()
        for row in rows:
            sid = row["sample_id"]
            require(sid not in by_id and type(row["searched"]) is bool, "Invalid query trace")
            ids = [h["record_id"] for h in row["recalled_fast_records"]]
            require(len(ids) == len(set(ids)) and (row["searched"] or not ids), "Invalid retrieved slots")
            by_id[sid] = set(ids)
            frequencies.update(ids)
        require(by_id, "Empty query cohort")
        rate = sum(r["searched"] for r in rows) / len(by_id)
        return by_id, frequencies, dict(count=len(by_id), search_rate=rate, skip_rate=1-rate)

    old, old_freq, training = summarize(oof_rows)
    new, new_freq, deployment = summarize(deployment_rows)
    a, b = old_freq.total(), new_freq.total()
    common = old.keys() & new.keys()
    overlaps = [len(old[k] & new[k]) / len(old[k] | new[k]) for k in common if old[k] or new[k]]
    attenuation = {}
    for key in (oof_gains or {}).keys() & (deployment_gains or {}).keys():
        require(key in ("delta_w_f1", "delta_nll") and math.isfinite(oof_gains[key]), "Invalid OOF endpoint")
        attenuation[key] = oof_gains[key] - deployment_gains[key]
    return dict(oof=training, deployment=deployment, search_rate_change=deployment["search_rate"]-training["search_rate"],
                slot_frequency_overlap=(math.fsum(min(old_freq[k]/a, new_freq[k]/b) for k in old_freq.keys() & new_freq.keys())
                                        if a and b else None),
                paired_ids=len(common), paired_nonempty_slots=len(overlaps),
                paired_slot_jaccard=math.fsum(overlaps)/len(overlaps) if overlaps else None,
                oof_minus_deployment_gain=attenuation)


def compute_whole_bank_interaction(joint_delta: float, single_scene_deltas: Mapping[str, float]) -> dict[str, float]:
    require(math.isfinite(joint_delta) and all(map(math.isfinite, single_scene_deltas.values())), "Nonfinite delta")
    total = math.fsum(single_scene_deltas.values())
    return dict(joint_delta=joint_delta, sum_single_scene_deltas=total, interaction=joint_delta-total)


def _check_split(split, unseal):
    if split == "test" and not unseal:
        raise PermissionError(TEST_LOCK)
    require(split in POPULATION, "Invalid evaluation split")


def build_confirmatory_report(arms: Mapping[str, Sequence[Mapping[str, Any]]],
                              gold_vault: Mapping[str, Mapping[str, Any]], *, split: Literal["dev", "test"],
                              iterations: int = 10000, seed: int = 42, unseal_test_gold: bool = False,
                              oof_query_rows=None, oof_gains=None) -> dict[str, Any]:
    _check_split(split, unseal_test_gold)
    require(arms and iterations > 0 and all(g["split"] == split for g in gold_vault.values()),
            "Empty report, invalid bootstrap size, or wrong vault split")
    episodes = sorted({g["episode_group"] for g in gold_vault.values()})
    report = dict(split=split, count=len(gold_vault), num_episode_groups=len(episodes),
                  iterations=iterations, seed=seed, emotions=list(EMOTIONS), arms={}, comparisons={},
                  leave_one_season_out={}, diagnostics={})
    flags = None
    for name, raw in arms.items():
        rows = _aligned(raw, gold_vault)
        arm_flags = [r["exp014_needs_long_history"] for r in rows]
        require(all(type(x) is bool for x in arm_flags) and (flags is None or arm_flags == flags),
                "Unpaired 014 slice assignments")
        flags = arm_flags
        slices = {"exp014_positive": [r for r in rows if r["exp014_needs_long_history"]],
                  "exp014_negative": [r for r in rows if not r["exp014_needs_long_history"]],
                  "neutral": [r for r in rows if r["gold_emotion"] == "neutral"],
                  "non_neutral": [r for r in rows if r["gold_emotion"] != "neutral"]}
        report["arms"][name] = dict(overall=_single_summary(rows, episodes, iterations, seed),
                                    slices={k: _single_summary(v, episodes, iterations, seed) for k, v in slices.items()})

    primary = {f"{a}_vs_{b}" for a, b in CONFIRMATORY}
    p_values = {"delta_w_f1": {}, "delta_nll": {}}
    for a, b in (*CONFIRMATORY, *EXPLORATORY):
        if a not in arms or b not in arms:
            continue
        key = f"{a}_vs_{b}"
        pair = paired_episode_bootstrap(arms[a], arms[b], gold_vault, iterations=iterations, seed=seed)
        pair["analysis_tier"] = "confirmatory" if key in primary else "exploratory_ablation"
        report["comparisons"][key] = pair
        if key in primary:
            for endpoint, family in p_values.items():
                if endpoint in pair:
                    family[key] = pair[endpoint]["p_two_sided"]
        report["leave_one_season_out"][key] = compute_leave_one_season_out(arms[a], arms[b], gold_vault)
        report["diagnostics"][key] = compute_proxy_gap_and_churn_diagnostics(arms[b], arms[a], gold_vault)
    report["holm"] = {}
    for endpoint, family in p_values.items():
        # An unavailable contrast cannot reduce the preregistered family size.
        adjusted = holm_bonferroni({k: family.get(k, 1.) for k in primary})
        report["holm"][endpoint] = {k: adjusted[k] for k in family}

    # The independent dialogue-only model cannot substitute for the 00 cell.
    factorial = {"A2": ("A2_00", "A2_01", "A2_10", "A2_11"),
                 "base": ("A2_00", "M3", "M2", "M4"),
                 "rewritten": ("A2_00", "M3", "M9", "M8_full")}
    report["slow_card_interaction"] = {}
    for name, cells in factorial.items():
        if all(c in arms and _has_logs(arms[c]) for c in cells):
            h3 = compute_slow_card_interaction(*(arms[c] for c in cells), gold_vault, iterations=iterations, seed=seed)
            report["slow_card_interaction"][name] = dict(analysis_tier="exploratory_ablation",
                                                         arm_names=cells, **h3)
    # Each single_scene arm changes exactly one record of the same base bank.
    singles = {k.removeprefix("single_scene_"): v for k, v in arms.items() if k.startswith("single_scene_")}
    report["whole_bank_interaction"] = None
    if singles and "M4" in arms and "M8_full" in arms:
        base = _aligned(arms["M4"], gold_vault)
        deltas = {}
        for scene, rows in singles.items():
            groups, estimate = _pair_estimator(_aligned(rows, gold_vault), base)
            deltas[scene] = estimate(range(len(groups)))
        joint = report["comparisons"]["M8_full_vs_M4"]
        report["whole_bank_interaction"] = {
            metric: compute_whole_bank_interaction(joint[metric]["point_estimate"], {s: d[metric] for s, d in deltas.items()})
            for metric in ("delta_w_f1", "delta_nll") if metric in joint and all(metric in d for d in deltas.values())}
    report["query_transfer"] = {}
    if oof_query_rows is not None:
        for name in ("M4", "M8_unseen", "M8_full"):
            if name not in arms:
                continue
            pair = report["comparisons"].get(name + "_vs_M4", {})
            gains = {m: pair[m]["point_estimate"] for m in ("delta_w_f1", "delta_nll") if m in pair}
            report["query_transfer"][name] = compute_query_transfer(
                oof_query_rows, arms[name], oof_gains=(oof_gains or {}).get(name), deployment_gains=gains)
    # Ordering of candidate banks on the two joint endpoints, with ties counted separately.
    candidates = [k for k, v in report["arms"].items() if "mean_nll" in v["overall"] and
                  k in ("M4", "M5", "M8_unseen", "M8_full")]
    concordant = discordant = tied = 0
    for i, name in enumerate(candidates):
        for other in candidates[:i]:
            a, b = (report["arms"][k]["overall"] for k in (name, other))
            product = (b["mean_nll"] - a["mean_nll"]) * (a["weighted_f1"] - b["weighted_f1"])
            concordant += product > 0
            discordant += product < 0
            tied += product == 0
    report["bank_ranking"] = dict(candidates=candidates, concordant=concordant, discordant=discordant,
                                  ties=tied, agreement=concordant/(concordant+discordant) if concordant+discordant else None)
    return report


def _arm_settings(name, arm_mode, card_mode, disable_fast):
    # Named controls encode interventions with one shared two-step reader.
    settings = {
        "M1_indep": ("dialog_only", "none", True), "M2": ("two_step", "none", False),
        "M9": ("two_step", "none", False), "M3": ("two_step", "normal", True),
        "A2_00": ("two_step", "none", True), "A2_01": ("two_step", "normal", True),
        "A2_10": ("two_step", "none", False), "A2_11": ("two_step", "normal", False),
    }
    default_card = "mismatched" if name.endswith("_mismatched") else "normal"
    default = settings.get(name, ("two_step", default_card, False))
    actual = (arm_mode or default[0], card_mode or default[1], default[2] if disable_fast is None else disable_fast)
    if name in settings or name in {"M4", "M5", "M8_full", "M8_unseen"} or name.endswith("_mismatched"):
        require(actual == default, f"Settings for {name} must be {default}")
    return actual


def _checkpoint_hashes(directory, names):
    return {name: file_hash(directory / name) for name in names}


def _gpu_infer(args):
    require(args.arm_name and args.eval_data and args.checkpoint_dir and args.out_dir,
            "infer needs --arm-name, --eval-data, --checkpoint-dir and --out-dir")
    require(args.eval_data.suffix == ".jsonl" and args.batch_size > 0 and
            args.max_seq_len > args.max_new_tokens > 0, "Invalid inference data or limits")
    arm_mode, card_mode, disable_fast = _arm_settings(args.arm_name, args.arm_mode, args.card_mode, args.disable_fast)
    require(args.memory_snapshot or arm_mode == "dialog_only", "Two-step inference needs --memory-snapshot")
    paths = [args.eval_data, args.memory_snapshot]
    for path in filter(None, paths):
        _public_input(path)
    rows = list(iter_jsonl(args.eval_data))
    _blind(rows)
    out = args.out_dir
    if args.limit is not None:
        require(args.limit > 0, "--limit must be positive")
        rows = rows[:args.limit]
        out = out / f"smoke_{args.limit}"
    if not HAS_TORCH:
        raise RuntimeError("GPU inference requires PyTorch")
    from peft import PeftModel
    from route2_grpo.training.train_recognizer_grpo import _generator, _tokenizer
    from route2_grpo.training.train_recognizer_sft import load_backbone
    from route2_grpo.training.run_step5_loo import make_scorer_evaluator

    store = rec.load_composite_store_snapshot(args.memory_snapshot) if args.memory_snapshot else MemoryStore()
    store = apply_fast_ablation(apply_card_ablation(store, card_mode, seed=args.seed), disable_fast=disable_fast)
    meta = read_json(args.checkpoint_dir / "sft_meta.json")
    task = "dialog_only" if arm_mode == "dialog_only" else "recognizer"
    require(meta["task"] == task and meta["fold"] == "full", "Final eval requires a matching full-data reader")
    reader_hash = _checkpoint_hashes(args.checkpoint_dir, ("adapter_model.safetensors", "adapter_config.json"))
    require(reader_hash["adapter_model.safetensors"] == meta["adapter_sha256"] and
            reader_hash["adapter_config.json"] == meta["adapter_config_sha256"], "Reader checksum mismatch")
    tokenizer = _tokenizer(args, meta)
    model = PeftModel.from_pretrained(load_backbone(args.model_name_or_path), args.checkpoint_dir).eval()
    tools = None if arm_mode == "dialog_only" else rec.QWEN_SEARCH_MEMORY_TOOLS
    backend = _generator(model, tokenizer, tools, args, sample=False)
    scorer_fn = scorer_hash = None
    if args.scorer_checkpoint_dir:
        scorer_hash = _checkpoint_hashes(args.scorer_checkpoint_dir, ("classifier_head.pt", "lora_adapter/adapter_model.safetensors",
                                                                    "lora_adapter/adapter_config.json"))
        scorer_fn = make_scorer_evaluator(args.scorer_checkpoint_dir, args.model_name_or_path, expected_fold="full",
                                          expected_protocol_sha256=args.protocol_sha256, batch_size=args.batch_size)
    signature = dict(reader=reader_hash, scorer=scorer_hash, model=args.model_name_or_path,
                     tokenizer=meta["tokenizer_sha256"], max_seq_len=args.max_seq_len, max_new_tokens=args.max_new_tokens,
                     card_mode=card_mode, disable_fast=disable_fast, seed=args.seed)
    return run_arm_inference(rows, store, arm_name=args.arm_name, arm_mode=arm_mode, out_dir=out,
                             recognizer_gen_fn=lambda batches: [x["text"] for x in backend(batches)], scorer_fn=scorer_fn,
                             batch_size=args.batch_size, run_signature=signature)


def _public_input(path):
    resolved = path.resolve()
    require("sealed_vaults" not in resolved.parts and "gold_vault" not in resolved.name,
            "A sealed vault cannot be used as an ordinary input")
    return resolved


def _report_cli(args):
    _check_split(args.split, args.unseal_test_gold)  # before any filesystem access
    require(args.gold_vault and args.pred_dir and args.report_out and args.iterations > 0,
            "report needs --gold-vault, --pred-dir, --report-out and positive iterations")
    vault = args.gold_vault.resolve()
    require(vault.name == f"{args.split}_gold_vault.json", "Vault name does not match requested split")
    files = sorted(args.pred_dir.glob("preds_*.jsonl"))
    require(files, "No completed arms")
    arms, provenance = {}, {}
    readers, scorers, cohorts = set(), set(), set()
    for path in files:
        name = path.stem.removeprefix("preds_")
        rows = list(iter_jsonl(_public_input(path)))
        _blind(rows)
        require(all(r["split"] == args.split and r["arm_name"] == name for r in rows), "Wrong arm or split")
        n, e = POPULATION[args.split]
        require(len(rows) == len({r["sample_id"] for r in rows}) == n and len({r["episode_group"] for r in rows}) == e,
                "Final report requires complete split coverage")
        metadata = {r["sample_id"]: (r["episode_group"], r["exp014_needs_long_history"]) for r in rows}
        if arms:
            require(metadata == reference_metadata, "Blind episode, sample or slice alignment mismatch")
        else:
            reference_metadata = metadata
        for r in rows:
            require(type(r["exp014_needs_long_history"]) is bool and type(r["searched"]) is bool
                    and type(r["r1_strict_format_ok"]) is bool and (not r["searched"] or
                    (r.get("query") is not None and type(r["r2_strict_format_ok"]) is bool))
                    and (r["pred_emotion"] is None or r["pred_emotion"] in EMOTIONS), "Invalid blind prediction")
            if r.get("log_probs") is not None:
                _logs(r["log_probs"])
        require(len({r.get("log_probs") is not None for r in rows}) == 1, "Partial scorer coverage")
        arms[name] = rows
        provenance[name] = digest(rows)
        cohorts.update(r.get("eval_input_sha256") for r in rows)
        scorers.update(r.get("scorer_sha256") for r in rows if r.get("log_probs") is not None)
        if name != "M1_indep":
            readers.update(r.get("reader_sha256") for r in rows)
    require(max(map(len, (cohorts, readers, scorers))) <= 1,
            "Final arms have different blind inputs, audit scorers or shared-reader weights")
    oof_rows = oof_gains = None
    if args.oof_queries:
        require(_public_input(args.oof_queries).suffix == ".jsonl", "Expected OOF query JSONL")
        oof_rows = [{k: r[k] for k in ("sample_id", "searched", "recalled_fast_records")}
                    for r in iter_jsonl(args.oof_queries)]
    if args.oof_gains:
        require(oof_rows, "OOF gains need a corresponding --oof-queries cohort")
        oof_gains = read_json(_public_input(args.oof_gains))
    signature = digest([provenance, args.split, args.seed, args.iterations, oof_rows, oof_gains, file_hash(Path(__file__))])
    receipt = vault.with_suffix(".opened.json")
    require(args.report_out.resolve() not in {vault, receipt, *[p.resolve() for p in files]} and
            args.report_out.resolve().parent != vault.parent, "Report must be separate from sealed vaults and inputs")
    with _directory_lock(vault.parent, exclusive=True):
        if receipt.exists():
            previous = read_json(receipt)
            if previous["signature"] != signature:
                raise PermissionError("Final review already bound to different predictions or report settings")
            if not previous["completed"]:
                raise PermissionError("An interrupted review already opened this vault")
            require(args.report_out.is_file() and file_hash(args.report_out) == previous["report_sha256"],
                    "Final review complete; use the original report")
            return
        else:
            require(vault.is_file(), "Gold vault does not exist")
            write_json(receipt, dict(signature=signature, completed=False))
        report = build_confirmatory_report(arms, read_json(vault), split=args.split, iterations=args.iterations,
                                           seed=args.seed, unseal_test_gold=args.unseal_test_gold,
                                           oof_query_rows=oof_rows, oof_gains=oof_gains)
        report.update(prediction_digests=provenance, shared_reader_sha256=next(iter(readers), None),
                      scorer_sha256=next(iter(scorers), None), eval_input_sha256=next(iter(cohorts), None))
        write_json(args.report_out, report)
        write_json(receipt, dict(signature=signature, completed=True, report_sha256=file_hash(args.report_out)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Place completed preds_ARM.jsonl files for one split in --pred-dir. A2_00/01/10/11 denote "
        "fast x slow (0=off); A2_mismatched swaps card bodies. single_scene_ID arms each replace "
        "one M4 scene. Include all constituent scenes for the whole-bank interaction. "
        "Final review binds each vault to one set of predictions and bootstrap settings."))
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--action", choices=("export-splits", "infer", "report"))
    action.add_argument("--mode", choices=("score-report",), help="Explicit alias for --action report")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--db-path", type=Path, default=ANON_DB_PATH)
    p.add_argument("--scheme-a-path", type=Path, default=SCHEME_A_PATH)
    p.add_argument("--exp014-dir", type=Path, default=EXP014_DIR)
    p.add_argument("--context-mode", choices=("meld_dialog", "same_scene", "script_window"), default="meld_dialog")
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--eval-data", type=Path)
    p.add_argument("--arm-name")
    p.add_argument("--arm-mode", choices=("two_step", "dialog_only"))
    p.add_argument("--card-mode", choices=("normal", "none", "mismatched"))
    p.add_argument("--disable-fast", action="store_true", default=None)
    p.add_argument("--memory-snapshot", type=Path)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--scorer-checkpoint-dir", type=Path)
    p.add_argument("--protocol-sha256")
    p.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=12288)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--limit", type=int)
    p.add_argument("--split", choices=("dev", "test"))
    p.add_argument("--gold-vault", type=Path)
    p.add_argument("--unseal-test-gold", action="store_true")
    p.add_argument("--pred-dir", type=Path)
    p.add_argument("--report-out", type=Path)
    p.add_argument("--oof-queries", type=Path, help="Training OOF query trace for deployment-shift diagnostics")
    p.add_argument("--oof-gains", type=Path, help="Optional JSON of OOF arm gains vs M4, keyed by arm and endpoint")
    p.add_argument("--iterations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if args.mode or args.action == "report":
        _report_cli(args)
    elif args.action == "export-splits":
        require(args.out_dir, "Export needs --out-dir")
        export_sealed_eval_splits(args.out_dir, db_path=args.db_path, scheme_a_path=args.scheme_a_path,
                                  exp014_dir=args.exp014_dir, context_mode=args.context_mode, window=args.window)
    else:
        require(args.gold_vault is None and not args.unseal_test_gold, "Gold vault options belong to report only")
        _gpu_infer(args)


if __name__ == "__main__":
    main()
