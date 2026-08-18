"""二分类指标（REJECT 为正类 = 违规）。"""
from __future__ import annotations


def compute_metrics(pred_decisions: list[str], true_decisions: list[str]) -> dict[str, float]:
    assert len(pred_decisions) == len(true_decisions), "长度不一致"
    tp = fp = tn = fn = 0
    for p, t in zip(pred_decisions, true_decisions):
        p_pos = p == "REJECT"
        t_pos = t == "REJECT"
        if p_pos and t_pos:
            tp += 1
        elif p_pos and not t_pos:
            fp += 1
        elif not p_pos and t_pos:
            fn += 1
        else:
            tn += 1

    def _div(num: int, den: int) -> float:
        return num / den if den else 0.0

    recall = _div(tp, tp + fn)
    precision = _div(tp, tp + fp)
    f1 = _div(2 * precision * recall, precision + recall)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": recall,
        "fpr": _div(fp, fp + tn),
        "precision": precision,
        "accuracy": _div(tp + tn, len(pred_decisions)),
        "f1": f1,
    }
