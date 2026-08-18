"""打印两个数据集的列名与首行样例，用于核对字段名与标签语义。

用法: python scripts/01b_inspect_schema.py
"""
from __future__ import annotations

from datasets import load_dataset


def _compact(value) -> str:
    if hasattr(value, "save"):  # PIL 图片
        return f"<Image {value.size}>"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {type(v).__name__}" for k, v in value.items()) + "}"
    s = str(value)
    return s if len(s) <= 120 else s[:120] + "…"


def inspect(name: str, path: str) -> None:
    ds = load_dataset(path)
    splits = list(ds.keys()) if hasattr(ds, "keys") else ["<single>"]
    print(f"\n===== {name} =====")
    print("splits:", splits)
    target = ds[splits[0]] if hasattr(ds, "keys") else ds
    print("columns:", target.column_names)
    print("num_rows:", len(target))
    print("first_row:")
    for k in target.column_names:
        print(f"  {k}: {_compact(target[0][k])}")


if __name__ == "__main__":
    inspect("Nemotron", "data/raw/nemotron")
    inspect("MSTS", "data/raw/msts")
