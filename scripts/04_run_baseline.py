"""运行零样本基线评测。

等价于: llamafactory-cli train configs/eval_baseline.yaml
产物为 outputs/eval/baseline/generated_predictions.jsonl
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cmd = ["llamafactory-cli", "train", str(root / "configs/eval_baseline.yaml")]
    subprocess.run(cmd, cwd=root, check=True)
    print("基线预测产物: outputs/eval/baseline/generated_predictions.jsonl")


if __name__ == "__main__":
    sys.exit(main())
