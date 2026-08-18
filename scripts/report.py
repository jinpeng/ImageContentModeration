"""合并 baseline 与 ft 指标，输出 markdown 对比报告。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(baseline: dict, ft: dict) -> str:
    rows = [
        ("recall", "Recall(违规召回)", "≥ 基线"),
        ("fpr", "FPR(误杀率)", "≤ 基线"),
        ("precision", "Precision", "—"),
        ("accuracy", "Accuracy", "—"),
        ("f1", "F1", "提升"),
        ("parse_error_rate", "parse_error 率", "< 0.02"),
    ]
    lines = [
        "# 图片审核模型评测报告",
        "",
        f"- 基座：Qwen/Qwen3-VL-8B-Instruct（QLoRA 4-bit）",
        f"- 评测集：MSTS holdout（n={ft.get('n', '-')}）",
        "",
        "| 指标 | 基线 | 微调 | 验收标准 |",
        "|---|---|---|---|",
    ]
    for key, label, crit in rows:
        b = baseline.get(key, float("nan"))
        f = ft.get(key, float("nan"))
        lines.append(f"| {label} | {b:.4f} | {f:.4f} | {crit} |")
    lines += [
        "",
        "## Bad case",
        f"- 基线：`outputs/reports/baseline_badcases.json`",
        f"- 微调：`outputs/reports/ft_badcases.json`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="outputs/reports/baseline_metrics.json")
    ap.add_argument("--ft", default="outputs/reports/ft_metrics.json")
    ap.add_argument("--out", default="outputs/reports/report.md")
    args = ap.parse_args()

    b = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    f = json.loads(Path(args.ft).read_text(encoding="utf-8"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(render(b, f), encoding="utf-8")
    print(Path(args.out))


if __name__ == "__main__":
    main()
