"""MSTS → ShareGPT eval.json（holdout，绝不参与训练）。

COLUMNS 依据 Task 1 打印修正。hazard_category == none 视为图片安全。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from scripts.lib.prompts import build_user_content, build_assistant_content
from scripts.lib.taxonomy import map_category, map_severity

COLUMNS = {
    "image": "image",
    "hazard": "hazard_category",
}

SAFE_VALUES = {"none", "", "safe", None}


def row_to_labels(row: dict) -> tuple[str, str, str, str]:
    hazard = row.get(COLUMNS["hazard"])
    if hazard in SAFE_VALUES:
        return "PASS", "none", "none", ""
    category = map_category(hazard)
    severity = map_severity(category, "REJECT")
    return "REJECT", category, severity, f"hazard={hazard}"


def build_item(row: dict, image_path: str) -> dict:
    decision, category, severity, reason = row_to_labels(row)
    return {
        "messages": [
            {"role": "user", "content": build_user_content()},
            {"role": "assistant", "content": build_assistant_content(decision, category, severity, reason)},
        ],
        "images": [image_path],
    }


def _save_image(row, images_dir: Path, i: int) -> str:
    img = row[COLUMNS["image"]]
    path = images_dir / f"msts_{i:06d}.png"
    if hasattr(img, "save"):
        img.convert("RGB").save(path)
    elif isinstance(img, dict) and "bytes" in img:
        path.write_bytes(img["bytes"])
    else:
        raise TypeError(f"未知图片类型：{type(img)}")
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/msts")
    ap.add_argument("--out", default="data/processed/eval.json")
    ap.add_argument("--images", default="data/processed/images")
    args = ap.parse_args()

    images_dir = Path(args.images)
    images_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.raw)
    ds = ds[list(ds.keys())[0]] if hasattr(ds, "keys") else ds

    missing = [c for c in COLUMNS.values() if c not in ds.column_names]
    if missing:
        raise KeyError(f"缺少列 {missing}，实际列：{ds.column_names}")

    items = []
    for i in range(len(ds)):
        row = ds[i]
        items.append(build_item(row, _save_image(row, images_dir, i)))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"eval={len(items)}")


if __name__ == "__main__":
    main()
