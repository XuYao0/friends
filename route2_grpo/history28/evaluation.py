"""Greedy evaluation from causal inputs. Only the separate report step opens labels."""
from __future__ import annotations

import json
import time
from itertools import islice
from pathlib import Path

from .retrieval import Index


# Writer bank, retriever checkpoint. D is also the Full-History endpoint.
_CONDITIONS = {
    "A": ("sft", "sft"),
    "B": ("sft", "grpo"),
    "C": ("grpo", "sft"),
    "D": ("grpo", "grpo"),
    "Local": (None, None),
    "Within-Episode": ("grpo", "grpo"),
}
_PAIRS = (
    ("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("A", "D"),
    ("Local", "Within-Episode"), ("Within-Episode", "D"), ("Local", "D"),
)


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
            if row.get("condition") != path.stem:
                raise ValueError(f"{path}: unexpected condition at row {count + 1}")
            count += 1
            if not line.endswith(b"\n"):
                f.seek(0, 2)
                f.write(b"\n")
                break
    return count


def _predict(reader, rows, name, indexes, queries, cache):
    """Share identical frozen Reader inputs, keeping each condition's own search trace."""
    writer, retriever = _CONDITIONS[name]
    within = name == "Within-Episode"
    memories, searches, keys = [], [], []
    for row in rows:
        search, cards = None, []
        if retriever:
            search = queries[retriever][row["id"]]
            cards = indexes[writer].search(row, search["query"], same_episode=within)
            if any(c["order"] >= row["order"] or (within and c["episode"] != row["episode"])
                   for c in cards):
                raise ValueError(f"{name}: ineligible memory for {row['id']}")
        memories.append(cards)
        searches.append(search)
        # Only the text is visible to the Reader. Two writers can give one scene different texts.
        keys.append((row["id"], tuple(c["text"] for c in cards)))

    fresh = [i for i, key in enumerate(keys) if key not in cache]
    if fresh:
        preds = reader.predict([rows[i] for i in fresh], [memories[i] for i in fresh])
        for i, pred in zip(fresh, preds, strict=True):
            if pred["id"] != rows[i]["id"]:
                raise ValueError(f"{name}: unexpected Reader ID for {rows[i]['id']}")
            cache[keys[i]] = pred

    for key, cards, search in zip(keys, memories, searches, strict=True):
        pred = cache[key]
        reader_tokens = pred["input_tokens"]
        retriever_tokens = search["input_tokens"] if search else 0
        yield {
            "id": pred["id"], "condition": name, "pred": pred["pred"], "probs": pred["probs"],
            "query": search["query"] if search else None,
            "query_valid": search["valid"] if search else None,
            "retrieved": [c["id"] for c in cards],
            "reader_input_tokens": reader_tokens,
            "retriever_input_tokens": retriever_tokens,
            "total_input_tokens": reader_tokens + retriever_tokens,
        }


def evaluate(*, out: Path, test: list[dict], scenes: list[dict], reader,
             banks: dict[str, dict[str, str]], queries: dict[str, dict[str, dict]], batch: int):
    """Generate the six conditions from fixed predictions of both retrievers and writers."""
    if batch < 1 or not test or len({r["id"] for r in test}) != len(test):
        raise ValueError("Expected unique targets, a nonempty split and a positive batch size")
    # Restrict both model and search inputs to the public test fields.
    test = [{k: r[k] for k in ("id", "episode", "order", "target", "context")} for r in test]
    dest = out / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    # Score Local in fixed batches before any reward-dependent memory can seed the cache.
    order = ["Local", *(name for name in _CONDITIONS if name != "Local")]
    paths = {name: dest / f"{name}.jsonl" for name in order}
    offsets = {name: _resume(path, test) for name, path in paths.items()}
    total = sum(len(test) - offset for offset in offsets.values())
    if not total:
        return
    prior_local = _read_predictions(out, "Local") if offsets["Local"] else []
    indexes = {stage: Index(scenes, banks[stage]) for stage in ("sft", "grpo")}
    begin = time.monotonic()
    written = tick = 0
    first_batch = min(offsets.values()) // batch * batch
    for i in range(first_batch, len(test), batch):
        end = min(len(test), i + batch)
        cache = {}
        for name, path in paths.items():
            pos = max(i, offsets[name])
            if pos < end:
                start = i if name == "Local" else pos
                predictions = _predict(reader, test[start:end], name, indexes, queries, cache)
                with path.open("a", encoding="utf-8") as stream:
                    for pred in islice(predictions, pos - start, None):
                        stream.write(json.dumps(pred, ensure_ascii=False, allow_nan=False) + "\n")
                written += end - pos
                if written // 64 > tick or written == total:
                    tick = written // 64
                    rate = written / (time.monotonic() - begin)
                    print(f"eval {written}/{total} predictions {rate:.2f}/s", flush=True)
            if name == "Local":
                # Use the original Local decision even when resuming a partially written batch.
                for r in prior_local[i:end]:
                    cache[r["id"], ()] = dict(pred=r["pred"], probs=r["probs"],
                                              input_tokens=r["reader_input_tokens"])


def _mean_tokens(name, rows):
    for row in rows:
        reader = row["reader_input_tokens"]
        retriever = row["retriever_input_tokens"]
        if (row["condition"] != name or type(reader) is not int or reader <= 0
                or type(retriever) is not int or retriever < 0
                or (retriever == 0) != (name == "Local")
                or row["total_input_tokens"] != reader + retriever):
            raise ValueError(f"{name}: inconsistent condition or input tokens for {row['id']}")
    return {role: sum(r[f"{role}_input_tokens"] for r in rows) / len(rows)
            for role in ("reader", "retriever", "total")}


def _pct(value):
    return "—" if value is None else f"{value * 100:.2f}"


def _delta(stat):
    low, high = stat["ci_95"]
    return f"{stat['estimate'] * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]"


def _group_tables(groups):
    titles = {"all": "全部测试样本", "unchanged": "首选相同", "changed": "首选改变",
              "missing": "局部首选缺失或弃权"}
    names = {"plain": "D（λ=0）", "contrast": "D（λ=1）"}
    metrics = ("weighted_f1", "accuracy", "macro_f1")
    lines = [
        "按 Sol 的局部与加史首选是否一致分组。所有条件都以加史首选判分。"
        "Local 是冻结 Reader 只看局部时的预测。分数单位为 %，差值单位为百分点。"
        "每组的 Macro-F1 均对 28 类取平均，零分母计零。",
    ]
    for key, group in groups.items():
        lines += [
            "", f"### {titles[key]}（{group['n']} 句）", "",
            "| 条件 | W-F1 | Acc | Macro-F1 | 改对 vs Local | 改错 vs Local | 净增 vs Local |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, scores in group["conditions"].items():
            values = " | ".join(_pct(scores[m]) for m in metrics)
            change = group["comparisons"].get(f"Local->{name}")
            counts = ("— | — | —" if change is None else
                      f"{change['corrected']} | {change['regressed']} | {change['net_correct']:+d}")
            lines.append(f"| {names.get(name, name)} | {values} | {counts} |")
        if "plain->contrast" in group["comparisons"]:
            change = group["comparisons"]["plain->contrast"]
            delta = "，".join(f"{label} {100 * change['delta_' + metric]:+.2f}"
                              for label, metric in zip(("W-F1", "Acc", "Macro-F1"), metrics))
            lines += ["", f"λ=1 相对 λ=0 的变化为 {delta}。改对 {change['corrected']} 句，"
                      f"改错 {change['regressed']} 句，净增 {change['net_correct']:+d} 句。"]
    return lines


def _markdown(summary):
    scores = summary["conditions"]
    first = scores["A"]
    lines = [
        "# Friends 28 类情绪识别结果", "",
        f"测试集共 {first['episodes']} 集、{first['n']} 句。GRPO 奖励 λ={summary['contrast_lambda']:g}。"
        "六组共用同一个冻结的 Reader。"
        "主指标为 Sol 加史首选的 W-F1。各项得分单位为 %，Macro-F1 对 28 类取平均，零分母计零。", "",
        "| 条件 | Writer | Retriever | W-F1 | Acc | Macro-F1 |",
        "|---|---|---|---:|---:|---:|",
    ]
    metrics = ("weighted_f1", "accuracy", "macro_f1")
    for name, result in scores.items():
        writer, retriever = _CONDITIONS[name]
        title = "D（Full-History）" if name == "D" else name
        values = " | ".join(_pct(result["sol"][key]) for key in metrics)
        lines.append(f"| {title} | {(writer or '—').upper()} | {(retriever or '—').upper()} | {values} |")
    lines += [
        "", "Local 只看局部前文。Within-Episode 仅检索本集较早场景。A 至 D 可检索所有较早场景。", "",
        "## 配对比较", "",
        f"按整集配对重采样 {summary['draws']} 次，种子 42。差值为后者减前者，单位为百分点，"
        "方括号内为 95% 区间。改对、改错和净增按 Sol 首选统计，逐句记录见 summary.json。", "",
        "| 比较 | ΔW-F1 | ΔAcc | ΔMacro-F1 | 改对 | 改错 | 净增 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, pair in summary["comparisons"].items():
        values = " | ".join(_delta(pair[f"delta_{key}"]) for key in metrics)
        lines.append(f"| {name.replace('->', ' → ')} | {values} | {pair['corrected']} | "
                     f"{pair['regressed']} | {pair['net_correct']:+d} |")
    effect = summary["interaction"]
    values = " | ".join(_delta(effect[key]) for key in metrics)
    lines += [
        f"| 交互效应 D − C − B + A | {values} | — | — | — |", "",
        "## 按 Sol 首选变化分组", "", *_group_tables(summary["by_local_change"]), "",
        "## 每句平均输入 token 数", "",
        "按各自实际输入的 token 数计算，跳过检索的决策也计入 Retriever 输入。", "",
        "| 条件 | Reader | Retriever | 在线合计 |", "|---|---:|---:|---:|",
    ]
    for name, result in scores.items():
        tokens = result["mean_input_tokens"]
        lines.append(f"| {name} | {tokens['reader']:.2f} | {tokens['retriever']:.2f} | {tokens['total']:.2f} |")
    lines += [
        "", "| 离线 Writer | 场景数 | 每场平均输入 token 数 |", "|---|---:|---:|",
    ]
    for stage in ("sft", "grpo"):
        tokens = summary["writer_tokens"][stage]
        lines.append(f"| {stage.upper()} | {tokens['count']} | {tokens['mean_input_tokens']:.2f} |")
    if "writer_training" in summary:
        stats = summary["writer_training"]
        lines += ["", f"Writer GRPO 在 {stats['attempts']} 批中实际更新 {stats['updates']} 批。"]
    lines += [
        "", "## 补充评分", "",
        f"Gemini 加史首选有效 {first['gemini']['n']} 句。任一首选命中率按全部 {first['n']} 句计算，"
        "Gemini 弃权时只看 Sol。单位为 %。", "",
        "| 条件 | Gemini W-F1 | Gemini Acc | Gemini Macro-F1 | 任一首选命中率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in scores.items():
        values = " | ".join(_pct(result["gemini"][key]) for key in metrics)
        lines.append(f"| {name} | {values} | {_pct(result['either_primary_accuracy'])} |")
    return "\n".join(lines) + "\n"


def _read_predictions(out, name):
    with (out / "predictions" / f"{name}.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if any(row.get("condition") != name for row in rows):
        raise ValueError(f"{out}: unexpected condition in {name}.jsonl")
    return rows


def report(data: Path, out: Path, *, draws=10000, contrast_lambda=1.0) -> dict:
    from .metrics import by_local_change, compare, interaction, score

    predictions, scores = {}, {}
    for name in _CONDITIONS:
        rows = _read_predictions(out, name)
        predictions[name] = rows
        scores[name] = score(data, rows)
        scores[name]["mean_input_tokens"] = _mean_tokens(name, rows)
    summary = {
        "contrast_lambda": contrast_lambda,
        "by_local_change": by_local_change(data, predictions),
        "conditions": scores,
        "comparisons": {
            f"{a}->{b}": compare(data, predictions[a], predictions[b], draws=draws)
            for a, b in _PAIRS
        },
        "interaction": interaction(data, predictions, draws=draws),
        "draws": draws,
        "writer_tokens": json.loads((out / "writer_tokens.json").read_text(encoding="utf-8")),
    }
    updates = out / "writer_grpo" / "updates.json"
    if updates.exists():
        summary["writer_training"] = json.loads(updates.read_text(encoding="utf-8"))
    markdown = _markdown(summary)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    (out / "results.md").write_text(markdown, encoding="utf-8")
    return summary


def compare_rewards(data: Path, plain: Path, contrast: Path, dest: Path) -> dict:
    """Compare the two complete systems against each other and their shared Local baseline."""
    from .metrics import by_local_change

    predictions = {"Local": _read_predictions(plain, "Local"),
                   "plain": _read_predictions(plain, "D"),
                   "contrast": _read_predictions(contrast, "D")}
    groups = by_local_change(data, predictions, other_local=_read_predictions(contrast, "Local"))
    summary = {"reference": "sol", "contrast_lambda": {"plain": 0, "contrast": 1},
               "overall": groups.pop("all"), "by_local_change": groups}
    lines = [
        "# 记忆策略的奖励消融", "",
        "两组均使用完整系统 D。λ=0 使用加史首选的对数概率，λ=1 使用情绪对比奖励。"
        "各组逐句改判记录见 reward_comparison.json。", "",
        *_group_tables({"all": summary["overall"], **groups}),
    ]
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "reward_comparison.json").write_text(text + "\n", encoding="utf-8")
    (dest / "reward_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
