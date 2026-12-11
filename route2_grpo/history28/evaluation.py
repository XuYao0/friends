"""Greedy evaluation from causal inputs. Only the separate report step opens labels."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

from .retrieval import Index, cards_from_choices, fixed_query


# Reader checkpoint -> (output name, query mode, candidate pool).
_STAGES = {
    "d0": [("d0", "none", "static")],
    "d1": [("d1", "fixed", "static")],
    "t0": [("t0", "none", "static")],
    "t1": [
        ("t1", "fixed", "static"), ("t1_none", "none", "static"),
        ("t1_random", "random", "static"), ("t1_same", "fixed", "same"),
        ("t1_cross", "fixed", "cross"),
    ],
    "q0": [("q0", "query", "static")],
    "reason_only": [("reason_only", "query", "static")],
    "q1": [
        ("q1", "query", "static"), ("q1_fixed", "fixed", "static"),
        ("q1_none", "none", "static"), ("q1_random", "random", "static"),
        ("q1_same", "query", "same"), ("q1_cross", "query", "cross"),
        ("writer_warm", "query", "warm"), ("writer_rl", "query", "rl"),
        ("writer_rl_same", "query", "rl_same"), ("writer_rl_none", "none", "rl"),
    ],
}
_PAIRS = [
    ("d0", "t0"), ("d1", "t1"), ("t0", "t1"), ("d0", "d1"),
    ("t1_none", "t1"), ("t1_random", "t1"), ("q0", "q1"), ("reason_only", "q1"),
    ("q1_fixed", "q1"), ("q1_none", "q1"), ("q1_random", "q1"), ("q1_same", "q1"),
    ("q1", "writer_warm"), ("q1", "writer_rl"), ("writer_warm", "writer_rl"),
    ("writer_rl_same", "writer_rl"), ("writer_rl_none", "writer_rl"), ("t0", "writer_rl"),
]


class _EpisodePool:
    def __init__(self, index, episodes, same):
        self.index, self.episodes, self.same = index, episodes, same

    def search(self, row, query, k=3):
        # Filter the complete causal ranking, so excluded matches do not use up slots.
        matches = self.index.search(row, query, k=len(self.episodes))
        return [c for c in matches if (self.episodes[c["id"]] == row["episode"]) == self.same][:k]


def _resume(path, test):
    """Accept only an ordered prefix. An interrupted last write may end mid-UTF-8."""
    if not path.exists():
        return 0
    count = 0
    with path.open("rb+") as f:
        while line := f.readline():
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise
                f.truncate(f.tell() - len(line))
                break
            if count >= len(test) or row["id"] != test[count]["id"]:
                raise ValueError(f"{path}: unexpected prediction ID at row {count + 1}")
            count += 1
            if not line.endswith(b"\n"):
                f.seek(0, 2)
                f.write(b"\n")
                break
    return count


def _predict(reader, rows, index, mode, think, queries, cache):
    """Reuse identical greedy inputs within this checkpoint and batch.

    The query action is shared across generated-query variants only. The key
    includes the text, since a writer may change a card while keeping its ID.
    """
    keys, sources = [], []
    for i, row in enumerate(rows):
        if mode == "query":
            cards = index.search(row, queries[i][0])
        elif mode == "fixed":
            cards = index.search(row, fixed_query(row))
        elif mode == "random":
            cards = index.random(row)
        else:
            cards = []
        keys.append((row["id"], mode, tuple(c["text"] for c in cards)))
        sources.append([c["id"] for c in cards])
    fresh = [i for i, key in enumerate(keys) if key not in cache]
    if fresh:
        kwargs = {"queries": [queries[i] for i in fresh]} if mode == "query" else {}
        preds = reader.predict([rows[i] for i in fresh], index, mode, think, **kwargs)
        for i, pred in zip(fresh, preds, strict=True):
            if pred["id"] != rows[i]["id"] or pred["retrieved"] != sources[i]:
                raise ValueError(f"Inconsistent prediction or retrieval for {rows[i]['id']}")
            cache[keys[i]] = pred
    return [dict(cache[key], retrieved=sids) for key, sids in zip(keys, sources)]


def evaluate(*, out: Path, test: list[dict], scenes: list[dict], load_reader,
             writer_choices: dict, batch: int):
    if batch < 1 or not test or len({r["id"] for r in test}) != len(test):
        raise ValueError("Expected unique targets, a nonempty split and a positive batch size")
    dest = out / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    episodes = {s["id"]: s["episode"] for s in scenes}
    pools = {"static": Index(cards_from_choices(scenes))}
    for bank in ("warm", "rl"):
        pools[bank] = Index(cards_from_choices(scenes, writer_choices[bank]))
    pools["same"] = _EpisodePool(pools["static"], episodes, True)
    pools["cross"] = _EpisodePool(pools["static"], episodes, False)
    pools["rl_same"] = _EpisodePool(pools["rl"], episodes, True)

    for stage, variants in _STAGES.items():
        paths = {name: dest / f"{name}.jsonl" for name, _, _ in variants}
        offsets = {name: _resume(path, test) for name, path in paths.items()}
        start = min(offsets.values())
        if start == len(test):
            continue
        reader = load_reader(stage)
        think = stage not in ("d0", "d1")
        begin = time.monotonic()
        written = tick = 0
        total = sum(len(test) - offset for offset in offsets.values())
        for i in range(start, len(test), batch):
            end = min(len(test), i + batch)
            # One greedy query per target, even when the output files resume at different rows.
            first = max(i, min((offsets[n] for n, m, _ in variants if m == "query"), default=end))
            queries = reader.queries(test[first:end]) if first < end else []
            cache = {}
            for name, mode, pool in variants:
                pos = max(i, offsets[name])
                if pos >= end:
                    continue
                rows = test[pos:end]
                preds = _predict(reader, rows, pools[pool], mode, think,
                                 queries[pos - first:] if mode == "query" else None, cache)
                lines = []
                for row, pred in zip(rows, preds, strict=True):
                    hits = pred["retrieved"]
                    pred["retrieved_count"] = len(hits)
                    pred["cross_episode_count"] = sum(episodes[s] != row["episode"] for s in hits)
                    lines.append(json.dumps(pred, ensure_ascii=False, allow_nan=False) + "\n")
                with paths[name].open("a", encoding="utf-8") as f:
                    f.writelines(lines)
                written += len(rows)
                if written // 64 > tick or written == total:
                    tick = written // 64
                    rate = written / (time.monotonic() - begin)
                    print(f"eval {stage} {written}/{total} predictions {rate:.2f}/s", flush=True)
        del reader
        gc.collect()


def _diagnostics(rows, think):
    n = len(rows)
    count = sum(len(r["retrieved"]) for r in rows)
    cross = sum(r["cross_episode_count"] for r in rows)
    return {
        "mean_retrieved": count / n,
        "mean_memory_chars": sum(r["memory_chars"] for r in rows) / n,
        "zero_hit_rate": sum(not r["retrieved"] for r in rows) / n,
        "cross_episode_hit_share": cross / count if count else None,
        "cross_episode_target_rate": sum(r["cross_episode_count"] > 0 for r in rows) / n,
        "forced_close_rate": sum(r["forced_close"] for r in rows) / n if think else None,
        "mean_reason_tokens": sum(r["reason_tokens"] for r in rows) / n,
    }


def _pct(value):
    return "—" if value is None else f"{value * 100:.2f}"


def _delta(stat):
    low, high = stat["ci_95"]
    return f"{stat['estimate'] * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]"


def _markdown(summary):
    scores = summary["conditions"]
    first = scores["d0"]
    rows = [
        "# Friends 28 类情绪识别结果", "",
        f"共 {first['episodes']} 集、{first['n']} 句。主参考为 Sol 首选，Gemini 有效 {first['gemini']['n']} 句。"
        "除 Brier 外，以下识别指标均为百分数。Macro-F1 按全部 28 类平均，分母为零时该类计零。", "",
        "| 条件 | Sol Acc | W-F1 | Macro-F1 | Gemini Acc | 任一首选 | 平均得票率 | Sol Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in scores.items():
        sol = result["sol"]
        values = [sol["accuracy"], sol["weighted_f1"], sol["macro_f1"], result["gemini"]["accuracy"],
                  result["either_primary_accuracy"], result["average_vote_hit_rate"]]
        brier = result["probability_scores"]["sol"]["brier"]
        rows.append(f"| {name} | " + " | ".join(map(_pct, values)) + f" | {brier:.4f} |")
    rows += [
        "", "## 检索与推理", "",
        "每句最多取 3 条。跨集占比按返回条目计算，跨集覆盖率按全部目标句计算。"
        "强制闭合率按启用推理的目标句计算。无分母或未启用时记为 —。", "",
        "| 条件 | 平均条数 | 平均字符数 | 无返回 % | 跨集占比 % | 跨集覆盖率 % | 强制闭合 % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in scores.items():
        d = result["diagnostics"]
        rows.append(f"| {name} | {d['mean_retrieved']:.2f} | {d['mean_memory_chars']:.1f} | "
                    f"{_pct(d['zero_hit_rate'])} | {_pct(d['cross_episode_hit_share'])} | "
                    f"{_pct(d['cross_episode_target_rate'])} | {_pct(d['forced_close_rate'])} |")
    rows += [
        "", "## 配对比较", "",
        f"按整集配对重采样 {summary['draws']} 次，种子 42。下表为后者减前者的百分点变化及 95% 区间，"
        "改对和改错均以 Sol 首选为准。", "",
        "| 比较 | ΔAcc [95% CI] | ΔW-F1 [95% CI] | 改对 | 改错 |", "|---|---:|---:|---:|---:|",
    ]
    for name, result in summary["comparisons"].items():
        rows.append(f"| {name.replace('->', ' → ')} | {_delta(result['delta_accuracy'])} | "
                    f"{_delta(result['delta_weighted_f1'])} | {len(result['corrected_ids'])} | "
                    f"{len(result['regressed_ids'])} |")
    effect = summary["reasoning_memory_interaction"]
    rows += ["", "## 历史是否改变了思考的收益", "",
             "计算 (T1 − D1) − (T0 − D0)，四组在同一次剧集抽样中计分，数值为百分点。",
             f"Acc {_delta(effect['accuracy'])}，W-F1 {_delta(effect['weighted_f1'])}。"]
    secondary = summary["label_sensitivity"]
    rows += ["", "## 换一套参考标签，思考的收益会变吗", "",
             "固定所有预测，只切换 Sol 局部与加史首选。训练统一用加史首选。单位为百分点。",
             "", "| 开启思考 | 局部标签 ΔW-F1 | 加史标签 ΔW-F1 | 两者之差 [95% CI] |",
             "|---|---:|---:|---:|"]
    for name, result in secondary["reasoning_effect"].items():
        v = result["weighted_f1"]
        rows.append(f"| {name.replace('->', ' → ')} | {v['local']*100:+.2f} | "
                    f"{v['history']*100:+.2f} | {_delta(v['difference'])} |")
    rows += ["", f"两轮首选不同的 {secondary['changed']} 句中，各条件的预测如下。",
             "", "| 条件 | 符合局部 | 符合加史 | 均不符 |", "|---|---:|---:|---:|"]
    for name, r in secondary["predictions_on_changed"].items():
        rows.append(f"| {name} | {r['local']} | {r['history']} | {r['neither']} |")
    if "writer_training" in summary:
        stats = summary["writer_training"]
        rows += ["", f"写入器在 {stats['attempts']} 批中实际更新 {stats['updates']} 批。"]
        if not stats["updates"]:
            rows += ["写入策略未获得有效更新，不能将结果解释为强化学习收益。"]
    return "\n".join(rows) + "\n"


def report(data: Path, out: Path, *, draws=10000) -> dict:
    from .metrics import compare, score, interaction, label_sensitivity

    predictions, scores = {}, {}
    for stage, variants in _STAGES.items():
        for name, _, _ in variants:
            with (out / "predictions" / f"{name}.jsonl").open(encoding="utf-8") as f:
                predictions[name] = rows = [json.loads(line) for line in f]
            scores[name] = score(data, rows)
            scores[name]["diagnostics"] = _diagnostics(rows, stage not in ("d0", "d1"))
    pairs = {f"{a}->{b}": compare(data, predictions[a], predictions[b], draws=draws)
             for a, b in _PAIRS}
    summary = {"conditions": scores, "comparisons": pairs, "draws": draws}
    summary["reasoning_memory_interaction"] = interaction(data, predictions, draws=draws)
    summary["label_sensitivity"] = label_sensitivity(data, predictions, draws=draws)
    stats = out / "writer" / "updates.json"
    if stats.exists():
        summary["writer_training"] = json.loads(stats.read_text())
    md = _markdown(summary)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    (out / "results.md").write_text(md, encoding="utf-8")
    return summary
