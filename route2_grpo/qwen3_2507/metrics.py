"""Seven-label metrics with invalid predictions counted as misses."""

from route2_grpo.qwen3.evaluate import LABELS, confusion, f1_scores, weighted


def scores(rows):
    cm = confusion(rows)
    n = len(rows)
    gold, pred = cm.sum(axis=1), cm[:, :7].sum(axis=0)
    tp = cm[:, :7].diagonal()
    f1 = f1_scores(cm)
    i = LABELS.index("neutral")
    return dict(
        n=n,
        accuracy=float(tp.sum() / max(1, n)),
        weighted_f1=float(weighted(cm)),
        macro_f1=float(f1.mean()),
        format_valid_rate=(n - int(cm[:, 7].sum())) / max(1, n),
        neutral_fp=int(pred[i] - tp[i]),
        neutral_fn=int(gold[i] - tp[i]),
        per_class={
            e: dict(
                precision=float(tp[j] / max(1, pred[j])),
                recall=float(tp[j] / max(1, gold[j])),
                f1=float(f1[j]),
                pred_count=int(pred[j]),
                gold_count=int(gold[j]),
            )
            for j, e in enumerate(LABELS)
        },
    )
