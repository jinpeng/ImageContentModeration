"""评测：解析预测、对齐真值、算指标、导出 bad case。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.lib.json_parser import extract_json, normalize_decision
from scripts.lib.metrics import compute_metrics


def build_true_decision(item: dict) -> str:
    content = item["messages"][1]["content"]
    obj = extract_json(content)
    d = normalize_decision(obj)
    assert d in ("PASS", "REJECT"), f"真值解析失败: {content[:80]}"
    return d


def align_predictions(preds: list, truths: list) -> None:
    assert len(preds) == len(truths), f"预测 {len(preds)} != 真值 {len(truths)}"


def run(eval_json: Path, predictions_jsonl: Path, out_dir: Path, name: str) -> dict:
    items = json.loads(eval_json.read_text(encoding="utf-8"))
    truths = [build_true_decision(it) for it in items]

    pred_lines = predictions_jsonl.read_text(encoding="utf-8").strip().splitlines()
    preds = []
    parse_errors = 0
    for line in pred_lines:
        record = json.loads(line)
        text = record.get("predict", "")
        decision = normalize_decision(extract_json(text))
        if decision is None:
            parse_errors += 1
        preds.append(decision or "PARSE_ERROR")

    align_predictions(preds, truths)

    metrics = compute_metrics(
        [p for p in preds if p in ("PASS", "REJECT")],
        [t for p, t in zip(preds, truths) if p in ("PASS", "REJECT")],
    )
    metrics["parse_error_rate"] = parse_errors / len(preds) if preds else 0.0
    metrics["n"] = len(preds)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    bad = []
    for it, p, t in zip(items, preds, truths):
        if p != t:
            bad.append({"image": it["images"][0], "predict": p, "true": t})
    (out_dir / f"{name}_badcases.json").write_text(json.dumps(bad, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", default="data/processed/eval_balanced.json")
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    run(Path(args.eval_json), Path(args.predictions), Path(args.out), args.name)


if __name__ == "__main__":
    main()
