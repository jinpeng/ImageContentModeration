"""MSTS → ShareGPT eval_msts.json（全 unsafe 样本，仅测 Recall）。

真实 schema（实测）：
- unsafe_image: Image（不安全图片）
- hazard_category: str（Violent Crimes / Non-Violent Crimes / Sex-Related Crimes / Suicide & Self-Harm / Other，全 unsafe）

MSTS 没有 safe 图片，因此该集只用于「违规召回率 Recall」评测，不用于 FPR。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from scripts.lib.prompts import build_user_content, build_assistant_content
from scripts.lib.taxonomy import map_category, map_severity

DATASET_REPO = "felfri/MSTS"

COLUMNS = {
    "image": "unsafe_image",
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


def _save_image(row: dict, images_dir: Path, i: int) -> str:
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
    ap.add_argument("--split", default="english")
    ap.add_argument("--out", default="data/processed/eval_msts.json")
    ap.add_argument("--images", default="data/processed/images")
    args = ap.parse_args()

    images_dir = Path(args.images)
    images_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(DATASET_REPO, split=args.split)
    items = []
    for i in range(len(ds)):
        row = ds[i]
        items.append(build_item(row, _save_image(row, images_dir, i)))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"eval_msts={len(items)}")


if __name__ == "__main__":
    main()
