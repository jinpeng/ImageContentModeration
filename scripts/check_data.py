"""命令行数据完整性检查，便于单独执行。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json


def main() -> None:
    processed = Path("data/processed")
    for name in ("train.json", "val.json", "eval_balanced.json", "eval_msts.json"):
        p = processed / name
        if not p.exists():
            print(f"[MISSING] {name}")
            continue
        items = json.loads(p.read_text(encoding="utf-8"))
        missing_imgs = [it["images"][0] for it in items if not Path(it["images"][0]).exists()]
        print(f"[OK] {name}: {len(items)} items, {len(missing_imgs)} missing images")


if __name__ == "__main__":
    main()
