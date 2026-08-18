"""Nemotron Content Safety Dataset → ShareGPT train.json / val.json。

COLUMNS 依据 Task 1 打印的列名修正。字段缺失会显式报错并列出可用列。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

from scripts.lib.prompts import build_user_content, build_assistant_content
from scripts.lib.taxonomy import map_category, map_severity

COLUMNS = {
    "image": "image",       # 图片列（PIL / bytes）
    "safety": "safety",     # safe / unsafe
    "type": "type",         # Aegis 类别
    "reason": "reasoning",  # 判别理由
}

SAFE_LABELS = {"safe", "none"}


def _require_columns(ds, columns: dict[str, str]) -> None:
    missing = [c for c in columns.values() if c not in ds.column_names]
    if missing:
        raise KeyError(f"缺少列 {missing}，实际列：{ds.column_names}")


def _is_safe(safety) -> bool:
    return str(safety).strip().lower() in SAFE_LABELS


def row_to_labels(row: dict) -> tuple[str, str, str, str]:
    """(decision, category, severity, reason)。"""
    if _is_safe(row[COLUMNS["safety"]]):
        return "PASS", "none", "none", str(row.get(COLUMNS["reason"], "") or "")
    category = map_category(row.get(COLUMNS["type"]))
    severity = map_severity(category, "REJECT")
    reason = str(row.get(COLUMNS["reason"], "") or "")
    return "REJECT", category, severity, reason


def build_item(row: dict, image_path: str) -> dict:
    decision, category, severity, reason = row_to_labels(row)
    return {
        "messages": [
            {"role": "user", "content": build_user_content()},
            {"role": "assistant", "content": build_assistant_content(decision, category, severity, reason)},
        ],
        "images": [image_path],
    }


def _save_image(row, images_dir: Path, prefix: str, i: int) -> str:
    img = row[COLUMNS["image"]]
    path = images_dir / f"{prefix}_{i:06d}.png"
    if hasattr(img, "save"):
        img.convert("RGB").save(path)
    elif isinstance(img, dict) and "bytes" in img:
        path.write_bytes(img["bytes"])
    else:
        raise TypeError(f"未知图片类型：{type(img)}")
    return str(path)


def _load(raw_dir: str):
    ds = load_dataset(raw_dir)
    return ds[list(ds.keys())[0]] if hasattr(ds, "keys") else ds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/nemotron")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--images", default="data/processed/images")
    ap.add_argument("--val-size", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    images_dir = Path(args.images)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    ds = _load(args.raw)
    _require_columns(ds, COLUMNS)

    rows = [ds[i] for i in range(len(ds))]
    items = []
    labels = []
    for i, row in enumerate(rows):
        decision, *_ = row_to_labels(row)
        img_path = _save_image(row, images_dir, "nemotron", i)
        items.append(build_item(row, img_path))
        labels.append(decision)

    train, val = train_test_split(items, test_size=args.val_size, random_state=args.seed, stratify=labels)

    (out_dir / "train.json").write_text(json.dumps(train, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "val.json").write_text(json.dumps(val, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"train={len(train)} val={len(val)}")


if __name__ == "__main__":
    main()
