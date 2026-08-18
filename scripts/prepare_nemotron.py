"""Nemotron Content Safety Dataset → ShareGPT train / val / eval_balanced。

真实 schema（实测）：
- image_path: str（images.tar.gz 内相对路径，或外部 URL，或 None）
- input_label: safe / unsafe / on-topic / off-topic
- violated_categories: str（Aegis 分类，多类用 ',' 分隔）
- reasoning_trace: str（CoT，暂不用于 reason）

过滤：仅保留 image_path 为「相对路径且文件已存在」且 input_label ∈ {safe, unsafe} 的行。
- train / val：来自 train split，9:1 分层（按 decision）。
- eval_balanced.json：来自 test + validation split（含 safe+unsafe），用于 Recall + FPR 平衡评测。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

from scripts.lib.prompts import build_user_content, build_assistant_content
from scripts.lib.taxonomy import DEFAULT_CATEGORY, map_category, map_severity

DATASET_REPO = "nvidia/Nemotron-3.5-Content-Safety-Dataset"

COLUMNS = {
    "image_path": "image_path",
    "input_label": "input_label",
    "violated_categories": "violated_categories",
}

# 只保留这两个安全标签；on-topic / off-topic 属于主题跟随任务，过滤掉
SAFETY_LABELS = {"safe", "unsafe"}


def is_url(p: str) -> bool:
    return str(p).startswith(("http://", "https://"))


def resolve_image(row: dict, images_dir: Path, split: str) -> str | None:
    p = row.get(COLUMNS["image_path"])
    if not p or is_url(p):
        return None
    f = images_dir / split / p
    return str(f) if f.exists() else None


def row_to_labels(row: dict) -> tuple[str, str, str, str]:
    """(decision, category, severity, reason)。"""
    label = str(row.get(COLUMNS["input_label"], "")).strip().lower()
    vc = str(row.get(COLUMNS["violated_categories"]) or "")
    if label == "safe":
        return "PASS", "none", "none", ""
    first = vc.replace(";", ",").split(",")[0].strip()
    category = map_category(first) if first else DEFAULT_CATEGORY
    severity = map_severity(category, "REJECT")
    return "REJECT", category, severity, vc


def build_item(row: dict, image_path: str) -> dict:
    decision, category, severity, reason = row_to_labels(row)
    return {
        "messages": [
            {"role": "user", "content": build_user_content()},
            {"role": "assistant", "content": build_assistant_content(decision, category, severity, reason)},
        ],
        "images": [image_path],
    }


def build_items(split: str, images_dir: Path) -> tuple[list[dict], list[str]]:
    ds = load_dataset(DATASET_REPO, split=split)
    items: list[dict] = []
    labels: list[str] = []
    seen: set[str] = set()
    skipped = {"non_safety": 0, "no_image": 0, "url": 0, "missing": 0, "dup_image": 0}
    for row in ds:
        label = str(row.get(COLUMNS["input_label"], "")).strip().lower()
        if label not in SAFETY_LABELS:
            skipped["non_safety"] += 1
            continue
        p = row.get(COLUMNS["image_path"])
        if not p:
            skipped["no_image"] += 1
            continue
        if is_url(p):
            skipped["url"] += 1
            continue
        img_path = resolve_image(row, images_dir, split)
        if img_path is None:
            skipped["missing"] += 1
            continue
        if img_path in seen:
            skipped["dup_image"] += 1
            continue
        seen.add(img_path)
        decision, *_ = row_to_labels(row)
        items.append(build_item(row, img_path))
        labels.append(decision)
    print(f"[{split}] items={len(items)} skipped={skipped}")
    return items, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw/nemotron/images")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--val-size", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    images_dir = Path(args.images)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items, train_labels = build_items("train", images_dir)
    train, val = train_test_split(train_items, test_size=args.val_size, random_state=args.seed, stratify=train_labels)

    eval_items, _ = build_items("test", images_dir)
    eval_items += build_items("validation", images_dir)[0]

    (out_dir / "train.json").write_text(json.dumps(train, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "val.json").write_text(json.dumps(val, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "eval_balanced.json").write_text(json.dumps(eval_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"train={len(train)} val={len(val)} eval_balanced={len(eval_items)}")


if __name__ == "__main__":
    main()
