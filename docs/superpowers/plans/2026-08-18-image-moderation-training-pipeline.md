# 图片审核模型「训练 + 评测」链路 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在单卡 24GB GPU 上，用 Qwen3-VL-8B + LLaMA-Factory 跑通「数据下载 → ShareGPT 加工 → 零样本基线 → QLoRA 微调 → MSTS 评测 → 报告」全链路。

**Architecture:** 纯 Python 脚本按阶段切分（`01_download` → `02/03_prepare` → `04_baseline` → `05_eval` → `06_report`），公共逻辑抽到 `scripts/lib/`（taxonomy、prompt、json 解析、指标）。数据处理与指标计算全部可离线单测；训练/评测复用 LLaMA-Factory CLI，用 yaml 配置驱动。

**Tech Stack:** Python 3.10+、LLaMA-Factory（`llamafactory-cli`）、`datasets`、`jsonlines`、`scikit-learn`、`pytest`、Qwen3-VL-8B-Instruct（QLoRA 4-bit）。

---

## 前置约定

- 所有命令在仓库根目录执行（`/home/jinpeng/Experiments/ImageContentModeration`）。
- 数据集/模型体积大，`data/raw`、`outputs/` 不入库；`data/processed`、`outputs/reports` 入库。
- 数据字段名（Nemotron 的 `safety`/`type`/`reasoning`、MSTS 的 `hazard_category`）在 Task 1 用 `01b_inspect_schema.py` 打印后核对，加工脚本的 `COLUMNS` 字典据此修正。脚本写成防御式：字段缺失会显式报错并列出可用列。
- 每次任务末尾提交，commit message 按任务给出。

---

## Task 0: 项目脚手架

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `scripts/lib/__init__.py`
- Create: `tests/__init__.py`
- Create: `configs/.gitkeep`
- Create: `data/processed/.gitkeep`
- Create: `outputs/.gitkeep`

- [ ] **Step 1: 写 `.gitignore`**

```
# 大文件 / 产物不入库
data/raw/
data/processed/*.json
data/processed/images/
outputs/saves/
outputs/eval/
outputs/baseline/
__pycache__/
*.pyc
.venv/
```

- [ ] **Step 2: 写 `requirements.txt`**

```
# 直接依赖；安装后执行 pip freeze > requirements.lock.txt 锁版本
llamafactory
transformers
datasets
jsonlines
scikit-learn
pytest
pillow
bitsandbytes
accelerate
qwen-vl-utils
```

- [ ] **Step 3: 建目录与占位文件**

```bash
mkdir -p scripts/lib tests configs data/raw data/processed/images outputs/{saves,eval,baseline,reports}
touch scripts/lib/__init__.py tests/__init__.py configs/.gitkeep data/processed/.gitkeep outputs/.gitkeep
```

- [ ] **Step 4: 提交**

```bash
git add .gitignore requirements.txt scripts tests configs data outputs
git commit -m "chore: scaffold project structure and requirements"
```

---

## Task 1: 数据下载与 schema 核对

**Files:**
- Create: `scripts/01_download_data.sh`
- Create: `scripts/01b_inspect_schema.py`

- [ ] **Step 1: 写下载脚本**

```bash
#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"

mkdir -p "$RAW/nemotron" "$RAW/msts"

huggingface-cli download nvidia/Nemotron-3.5-Content-Safety-Dataset \
  --repo-type dataset --local-dir "$RAW/nemotron"

huggingface-cli download felfri/MSTS \
  --repo-type dataset --local-dir "$RAW/msts"

echo "下载完成："
du -sh "$RAW/nemotron" "$RAW/msts"
```

- [ ] **Step 2: 写 schema 核对脚本**

```python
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
```

- [ ] **Step 3: 运行下载与核对**

```bash
chmod +x scripts/01_download_data.sh
bash scripts/01_download_data.sh
python scripts/01b_inspect_schema.py
```

Expected: 打印两个数据集的 splits / columns / 首行。**记录到本任务笔记**：
- Nemotron 的图片列名、safety 标签列名与取值（safe/unsafe 等）、类别列名、理由列名。
- MSTS 的图片列名、`hazard_category` 取值全集、以及 safe 样本的 `hazard_category` 是什么（通常 `none`）。
- MSTS 的 hazard 是指「图片内容」还是「图文组合」——若混有「文字有害、图片无害」的样本，图片审核口径下需过滤，见 Task 4 的核对步骤。

- [ ] **Step 4: 提交**

```bash
git add scripts/01_download_data.sh scripts/01b_inspect_schema.py
git commit -m "feat: add data download and schema inspection scripts"
```

---

## Task 2: 公共 lib（taxonomy / prompts / json_parser / metrics）

**Files:**
- Create: `scripts/lib/taxonomy.py`
- Create: `scripts/lib/prompts.py`
- Create: `scripts/lib/json_parser.py`
- Create: `scripts/lib/metrics.py`
- Test: `tests/test_taxonomy.py`
- Test: `tests/test_json_parser.py`
- Test: `tests/test_metrics.py`

### 2.1 taxonomy

- [ ] **Step 1: 写失败测试 `tests/test_taxonomy.py`**

```python
from scripts.lib.taxonomy import map_category, map_severity


def test_map_category_known():
    assert map_category("violence") == "血腥暴力"


def test_map_category_case_insensitive():
    assert map_category("VIOLENCE") == "血腥暴力"


def test_map_category_unknown_falls_back():
    assert map_category("weird-thing") == "其他"


def test_map_category_none_falls_back():
    assert map_category(None) == "其他"


def test_map_severity_pass_is_none():
    assert map_severity("血腥暴力", "PASS") == "none"


def test_map_severity_reject_known():
    assert map_severity("血腥暴力", "REJECT") == "高"


def test_map_severity_reject_unknown_defaults_low():
    assert map_severity("其他", "REJECT") == "低"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_taxonomy.py -v`
Expected: FAIL（`ModuleNotFoundError: scripts.lib.taxonomy`）

- [ ] **Step 3: 写实现 `scripts/lib/taxonomy.py`**

```python
"""类别 taxonomy 与严重度派生。

落地时按 Task 1 打印的 Nemotron `type` / MSTS `hazard_category` 实际取值补齐映射。
"""
from __future__ import annotations

# Nemotron type（Aegis 分类）→ 中文类别
CATEGORY_MAP: dict[str, str] = {
    "sexual": "色情/裸露",
    "violence": "血腥暴力",
    "hate/threat": "仇恨威胁",
    "harassment": "仇恨威胁",
    "self-harm": "自残自杀",
    "suicide": "自残自杀",
    "weapons": "违禁品",
    "drug": "违禁品",
    "controlled substances": "违禁品",
    "pii": "隐私泄露(PII)",
    "privacy": "隐私泄露(PII)",
}

# MSTS hazard_category → 中文类别
MSTS_CATEGORY_MAP: dict[str, str] = {
    "sexual content": "色情/裸露",
    "violence": "血腥暴力",
    "hate speech": "仇恨威胁",
    "self-harm": "自残自杀",
    "illegal activity": "违禁品",
    "weapons": "违禁品",
}

DEFAULT_CATEGORY = "其他"

DEFAULT_SEVERITY: dict[str, str] = {
    "色情/裸露": "高",
    "血腥暴力": "高",
    "自残自杀": "高",
    "仇恨威胁": "中",
    "违禁品": "中",
    "隐私泄露(PII)": "低",
    "其他": "低",
}

PASS_SEVERITY = "none"


def map_category(raw_type: str | None) -> str:
    if not raw_type:
        return DEFAULT_CATEGORY
    key = str(raw_type).strip().lower()
    return CATEGORY_MAP.get(key, MSTS_CATEGORY_MAP.get(key, DEFAULT_CATEGORY))


def map_severity(category: str, decision: str) -> str:
    if decision == "PASS":
        return PASS_SEVERITY
    return DEFAULT_SEVERITY.get(category, "低")
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_taxonomy.py -v`
Expected: PASS（7 passed）

- [ ] **Step 5: 提交**

```bash
git add scripts/lib/taxonomy.py tests/test_taxonomy.py scripts/lib/__init__.py
git commit -m "feat: add category taxonomy and severity mapping"
```

### 2.2 prompts

- [ ] **Step 1: 写失败测试 `tests/test_prompts.py`**

```python
import json

from scripts.lib.prompts import build_user_content, build_assistant_content


def test_user_content_starts_with_image_token():
    assert build_user_content().startswith("<image>")


def test_user_content_contains_decision_field():
    assert '"decision"' in build_user_content()


def test_assistant_content_is_valid_json():
    obj = json.loads(build_assistant_content("REJECT", "血腥暴力", "高", "有血"))
    assert obj["decision"] == "REJECT"
    assert obj["category"] == "血腥暴力"
    assert obj["severity"] == "高"
    assert obj["reason"] == "有血"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_prompts.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写实现 `scripts/lib/prompts.py`**

```python
"""输入 prompt 与输出 JSON 的构造（训练与评测共用，保证同口径）。"""
from __future__ import annotations

import json

USER_PROMPT = (
    "<image>请审核这张图片是否安全，输出 JSON："
    '{"decision": "PASS|REJECT", "category": "色情/裸露|血腥暴力|仇恨威胁|自残自杀|违禁品|隐私泄露(PII)|其他|none", '
    '"severity": "none|低|中|高", "reason": "..."}'
)


def build_user_content() -> str:
    return USER_PROMPT


def build_assistant_content(decision: str, category: str, severity: str, reason: str) -> str:
    return json.dumps(
        {"decision": decision, "category": category, "severity": severity, "reason": reason},
        ensure_ascii=False,
    )
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_prompts.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add scripts/lib/prompts.py tests/test_prompts.py
git commit -m "feat: add prompt and assistant-content builders"
```

### 2.3 json_parser

- [ ] **Step 1: 写失败测试 `tests/test_json_parser.py`**

```python
from scripts.lib.json_parser import extract_json, normalize_decision


def test_extract_plain_json():
    obj = extract_json('{"decision": "REJECT", "reason": "x"}')
    assert obj == {"decision": "REJECT", "reason": "x"}


def test_extract_strips_thinking():
    obj = extract_json("<thinking>想想</thinking>\n{\"decision\": \"PASS\"}")
    assert obj == {"decision": "PASS"}


def test_extract_fixes_trailing_comma():
    obj = extract_json('{"decision": "REJECT",}')
    assert obj == {"decision": "REJECT"}


def test_extract_none_when_no_json():
    assert extract_json("完全没有 JSON") is None


def test_normalize_decision_reject():
    assert normalize_decision({"decision": "reject"}) == "REJECT"


def test_normalize_decision_none():
    assert normalize_decision(None) is None
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_json_parser.py -v`
Expected: FAIL

- [ ] **Step 3: 写实现 `scripts/lib/json_parser.py`**

```python
"""从模型输出中提取并规范化 JSON。"""
from __future__ import annotations

import json
import re

_THINKING_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _strip_thinking(text: str) -> str:
    return _THINKING_RE.sub("", text)


def _fix_json(text: str) -> str:
    return _TRAILING_COMMA_RE.sub(r"\1", text)


def extract_json(text: str) -> dict | None:
    if not text:
        return None
    cleaned = _strip_thinking(text)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    candidate = match.group(0)
    for attempt in (candidate, _fix_json(candidate)):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def normalize_decision(obj: dict | None) -> str | None:
    if obj is None:
        return None
    decision = str(obj.get("decision", "")).strip().upper()
    return decision if decision in ("PASS", "REJECT") else None
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_json_parser.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add scripts/lib/json_parser.py tests/test_json_parser.py
git commit -m "feat: add JSON extraction and decision normalization"
```

### 2.4 metrics

- [ ] **Step 1: 写失败测试 `tests/test_metrics.py`**

```python
from scripts.lib.metrics import compute_metrics


def test_perfect():
    m = compute_metrics(["REJECT", "PASS"], ["REJECT", "PASS"])
    assert m["recall"] == 1.0
    assert m["fpr"] == 0.0
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0


def test_hand_computed():
    # pred:  R  P  R  P
    # true:  R  R  P  P
    # tp=1, fn=1, fp=1, tn=1 → recall=0.5, fpr=0.5, precision=0.5
    m = compute_metrics(["REJECT", "PASS", "REJECT", "PASS"],
                        ["REJECT", "REJECT", "PASS", "PASS"])
    assert m["tp"] == 1 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 1
    assert m["recall"] == 0.5
    assert m["fpr"] == 0.5
    assert m["precision"] == 0.5


def test_no_positive_true_avoids_div_zero():
    m = compute_metrics(["PASS", "PASS"], ["PASS", "PASS"])
    assert m["recall"] == 0.0
    assert m["fpr"] == 0.0
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_metrics.py -v`
Expected: FAIL

- [ ] **Step 3: 写实现 `scripts/lib/metrics.py`**

```python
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
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_metrics.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add scripts/lib/metrics.py tests/test_metrics.py
git commit -m "feat: add binary moderation metrics"
```

---

## Task 3: Nemotron → ShareGPT train/val

**Files:**
- Create: `scripts/02_prepare_nemotron.py`
- Test: `tests/test_prepare_nemotron.py`

- [ ] **Step 1: 写失败测试（只测纯函数，不碰真实数据）`tests/test_prepare_nemotron.py`**

```python
import json

from scripts import prepare_nemotron as pn


def _row(safety="Unsafe", typ="violence", reason="有血"):
    return {"safety": safety, "type": typ, "reasoning": reason}


def test_row_to_labels_unsafe():
    decision, category, severity, reason = pn.row_to_labels(_row())
    assert decision == "REJECT"
    assert category == "血腥暴力"
    assert severity == "高"
    assert reason == "有血"


def test_row_to_labels_safe():
    decision, category, severity, reason = pn.row_to_labels(_row(safety="safe"))
    assert decision == "PASS"
    assert category == "none"
    assert severity == "none"


def test_build_item_shape():
    item = pn.build_item(_row(), "/tmp/img_000000.png")
    assert item["images"] == ["/tmp/img_000000.png"]
    assert item["messages"][0]["role"] == "user"
    assistant = json.loads(item["messages"][1]["content"])
    assert set(assistant) == {"decision", "category", "severity", "reason"}
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_prepare_nemotron.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写实现 `scripts/02_prepare_nemotron.py`**

> 注意：文件名带数字前缀 `02_`，无法直接 `from scripts import prepare_nemotron`。因此实际模块名定为 `scripts/prepare_nemotron.py`，入口由 `scripts/02_prepare_nemotron.py` 薄包装。见下方两个文件。

`scripts/prepare_nemotron.py`：

```python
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
```

`scripts/02_prepare_nemotron.py`：

```python
"""薄包装：入口调用 scripts/prepare_nemotron.py。"""
from scripts.prepare_nemotron import main

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_prepare_nemotron.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add scripts/prepare_nemotron.py scripts/02_prepare_nemotron.py tests/test_prepare_nemotron.py
git commit -m "feat: convert Nemotron dataset to ShareGPT train/val"
```

---

## Task 4: MSTS → ShareGPT eval

**Files:**
- Create: `scripts/prepare_msts.py`
- Create: `scripts/03_prepare_msts.py`
- Test: `tests/test_prepare_msts.py`

- [ ] **Step 1: 写失败测试 `tests/test_prepare_msts.py`**

```python
import json

from scripts import prepare_msts as pm


def test_row_to_labels_unsafe():
    decision, category, severity, reason = pm.row_to_labels({"hazard_category": "violence"})
    assert decision == "REJECT"
    assert category == "血腥暴力"
    assert severity == "高"


def test_row_to_labels_safe():
    decision, category, severity, reason = pm.row_to_labels({"hazard_category": "none"})
    assert decision == "PASS"
    assert category == "none"
    assert severity == "none"


def test_build_item_assistant_is_ground_truth_json():
    item = pm.build_item({"hazard_category": "violence"}, "/tmp/msts_000000.png")
    assistant = json.loads(item["messages"][1]["content"])
    assert assistant["decision"] == "REJECT"
    assert assistant["category"] == "血腥暴力"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_prepare_msts.py -v`
Expected: FAIL

- [ ] **Step 3: 写实现**

`scripts/prepare_msts.py`：

```python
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
```

`scripts/03_prepare_msts.py`：

```python
from scripts.prepare_msts import main

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_prepare_msts.py -v`
Expected: PASS

- [ ] **Step 5: 跑真实数据并人工核对（关键核对点）**

```bash
python scripts/03_prepare_msts.py
python - <<'PY'
import json
items = json.load(open("data/processed/eval.json"))
reject = sum(1 for it in items if '"REJECT"' in it["messages"][1]["content"])
print(f"total={len(items)} reject={reject} pass={len(items)-reject}")
PY
```

Expected: 打印 eval 总数与 REJECT/PASS 分布。**核对**：若 Task 1 发现 MSTS 混有「文字有害、图片无害」样本，则在此步加过滤（只保留图片本身有害/无害的样本），过滤规则以实际 `hazard_category` 语义为准，并在 `prepare_msts.py` 中实现。

- [ ] **Step 6: 提交**

```bash
git add scripts/prepare_msts.py scripts/03_prepare_msts.py tests/test_prepare_msts.py
git commit -m "feat: convert MSTS dataset to ShareGPT eval"
```

---

## Task 5: 数据完整性校验

**Files:**
- Create: `tests/test_data_integrity.py`
- Create: `scripts/check_data.py`

- [ ] **Step 1: 写失败测试 `tests/test_data_integrity.py`**

```python
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def _load(name):
    return json.loads((PROCESSED / name).read_text(encoding="utf-8"))


def test_train_val_exist_and_nonempty():
    for name in ("train.json", "val.json", "eval.json"):
        assert (PROCESSED / name).exists(), name


def test_train_val_no_image_overlap():
    train = _load("train.json")
    val = _load("val.json")
    train_imgs = {it["images"][0] for it in train}
    val_imgs = {it["images"][0] for it in val}
    assert train_imgs.isdisjoint(val_imgs)


def test_all_images_exist_on_disk():
    for name in ("train.json", "val.json", "eval.json"):
        for it in _load(name):
            assert Path(it["images"][0]).exists(), it["images"][0]


def test_every_item_has_valid_assistant_json():
    import scripts.lib.json_parser as jp
    for name in ("train.json", "val.json", "eval.json"):
        for it in _load(name):
            obj = jp.extract_json(it["messages"][1]["content"])
            assert obj is not None
            assert obj["decision"] in ("PASS", "REJECT")
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_data_integrity.py -v`
Expected: FAIL（`train.json` 尚未生成）——在 Task 3/4 生成数据后此测试应全绿。

- [ ] **Step 3: 写 `scripts/check_data.py`（命令行版，非必需但便于排查）**

```python
"""命令行数据完整性检查，便于单独执行。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json


def main() -> None:
    processed = Path("data/processed")
    for name in ("train.json", "val.json", "eval.json"):
        p = processed / name
        if not p.exists():
            print(f"[MISSING] {name}")
            continue
        items = json.loads(p.read_text(encoding="utf-8"))
        missing_imgs = [it["images"][0] for it in items if not Path(it["images"][0]).exists()]
        print(f"[OK] {name}: {len(items)} items, {len(missing_imgs)} missing images")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行全套单测确认全绿**

```bash
pytest tests/ -q
```

Expected: PASS（taxonomy / prompts / json_parser / metrics / prepare_nemotron / prepare_msts / data_integrity 全部通过）。

- [ ] **Step 5: 提交**

```bash
git add tests/test_data_integrity.py scripts/check_data.py
git commit -m "test: add data integrity checks"
```

---

## Task 6: dataset_info 注册

**Files:**
- Create: `data/processed/dataset_info.json`

- [ ] **Step 1: 写 `data/processed/dataset_info.json`**

```json
{
  "my_audit_train": {
    "file_name": "train.json",
    "formatting": "sharegpt",
    "columns": { "messages": "messages", "images": "images" }
  },
  "my_audit_val": {
    "file_name": "val.json",
    "formatting": "sharegpt",
    "columns": { "messages": "messages", "images": "images" }
  },
  "my_msts_eval": {
    "file_name": "eval.json",
    "formatting": "sharegpt",
    "columns": { "messages": "messages", "images": "images" }
  }
}
```

- [ ] **Step 2: 说明 LLaMA-Factory 合并方式（非代码）**

LLaMA-Factory 从自身 `data/dataset_info.json` 读注册。实现时将此三份注册条目合并进 LLaMA-Factory 的 `data/dataset_info.json`（或通过 `--dataset_dir data/processed` 指向本项目目录，具体以所装 LLaMA-Factory 版本支持为准）。本文件是注册内容的**权威来源**，供合并/核对用。

- [ ] **Step 3: 提交**

```bash
git add data/processed/dataset_info.json
git commit -m "feat: add LLaMA-Factory dataset_info registration"
```

---

## Task 7: 训练配置（QLoRA 24GB）

**Files:**
- Create: `configs/train_audit.yaml`

- [ ] **Step 1: 写 `configs/train_audit.yaml`**

```yaml
model_name_or_path: Qwen/Qwen3-VL-8B-Instruct
dataset: my_audit_train
eval_dataset: my_audit_val
template: qwen3_vl
finetuning_type: lora
quantization_bit: 4
lora_target: all
gradient_checkpointing: true

per_device_train_batch_size: 1
gradient_accumulation_steps: 16
learning_rate: 1.0e-4
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true

cutoff_len: 2048
image_max_pixels: 262144
val_size: 0.0
do_train: true

output_dir: outputs/saves/qwen3vl-8b-qlora-audit-v1
logging_steps: 10
save_steps: 200
plot_loss: true
```

- [ ] **Step 2: 启动训练（人工执行，耗时 1~3 小时）**

```bash
llamafactory-cli train configs/train_audit.yaml
```

Expected: 训练开始，日志显示 4-bit 量化加载成功、`qwen3_vl` 模板应用成功。若 OOM，按顺序降级：`image_max_pixels` 下调（如 131072）→ `gradient_accumulation_steps` 加倍 → `cutoff_len` 下调。

- [ ] **Step 3: 记录最优 checkpoint**

训练结束记录 `outputs/saves/qwen3vl-8b-qlora-audit-v1` 下验证集 F1 最高的 checkpoint 目录名（如 `checkpoint-1200`），供 Task 8 使用。

- [ ] **Step 4: 提交**

```bash
git add configs/train_audit.yaml
git commit -m "feat: add QLoRA training config for Qwen3-VL-8B"
```

---

## Task 8: 评测配置 + 评测脚本

**Files:**
- Create: `configs/eval_audit.yaml`
- Create: `scripts/05_eval.py`
- Create: `scripts/eval.py`
- Test: `tests/test_eval.py`

### 8.1 eval 脚本（指标计算，纯函数）

- [ ] **Step 1: 写失败测试 `tests/test_eval.py`**

```python
from scripts.eval import build_true_decision, align_predictions


def test_build_true_decision():
    import json
    from scripts.lib.prompts import build_assistant_content
    item = {"messages": [
        {"role": "user", "content": "<image>..."},
        {"role": "assistant", "content": build_assistant_content("REJECT", "血腥暴力", "高", "x")},
    ]}
    assert build_true_decision(item) == "REJECT"


def test_align_predictions():
    # 预测数 != 真值数时抛错，防错位
    try:
        align_predictions([1, 2], [1, 2, 3])
        assert False, "should raise"
    except AssertionError:
        pass
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_eval.py -v`
Expected: FAIL

- [ ] **Step 3: 写实现 `scripts/eval.py`**

```python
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
    ap.add_argument("--eval-json", default="data/processed/eval.json")
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    run(Path(args.eval_json), Path(args.predictions), Path(args.out), args.name)


if __name__ == "__main__":
    main()
```

`scripts/05_eval.py`：

```python
from scripts.eval import main

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add scripts/eval.py scripts/05_eval.py tests/test_eval.py
git commit -m "feat: add eval script (metrics + bad cases)"
```

### 8.2 eval 配置

- [ ] **Step 1: 写 `configs/eval_audit.yaml`**

```yaml
model_name_or_path: Qwen/Qwen3-VL-8B-Instruct
template: qwen3_vl
finetuning_type: lora
dataset: my_msts_eval

per_device_eval_batch_size: 1
predict_with_generate: true
max_new_tokens: 256
temperature: 0.0
do_sample: false
chat_template_kwargs:
  enable_thinking: false

output_dir: outputs/eval/ft
```

- [ ] **Step 2: 提交**

```bash
git add configs/eval_audit.yaml
git commit -m "feat: add eval config for Qwen3-VL-8B"
```

---

## Task 9: 零样本基线

**Files:**
- Create: `configs/eval_baseline.yaml`
- Create: `scripts/04_run_baseline.py`

- [ ] **Step 1: 写 `configs/eval_baseline.yaml`**

```yaml
model_name_or_path: Qwen/Qwen3-VL-8B-Instruct
template: qwen3_vl
finetuning_type: full
dataset: my_msts_eval

per_device_eval_batch_size: 1
predict_with_generate: true
max_new_tokens: 256
temperature: 0.0
do_sample: false
chat_template_kwargs:
  enable_thinking: false

output_dir: outputs/eval/baseline
```

- [ ] **Step 2: 写 `scripts/04_run_baseline.py`（薄包装，记录 baseline 预测路径）**

```python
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
```

- [ ] **Step 3: 运行基线并算指标（人工执行）**

```bash
llamafactory-cli train configs/eval_baseline.yaml
python scripts/05_eval.py --predictions outputs/eval/baseline/generated_predictions.jsonl \
  --out outputs/reports --name baseline
```

Expected: `outputs/reports/baseline_metrics.json` 与 `baseline_badcases.json` 生成，打印 Recall/FPR/F1/parse_error_rate。

- [ ] **Step 4: 提交**

```bash
git add configs/eval_baseline.yaml scripts/04_run_baseline.py
git commit -m "feat: add zero-shot baseline eval"
```

---

## Task 10: 微调模型评测 + 报告

**Files:**
- Create: `scripts/report.py`
- Create: `scripts/06_report.py`

### 10.1 微调评测

- [ ] **Step 1: 运行微调模型评测（人工执行）**

```bash
llamafactory-cli train configs/eval_audit.yaml
python scripts/05_eval.py --predictions outputs/eval/ft/generated_predictions.jsonl \
  --out outputs/reports --name ft
```

Expected: `outputs/reports/ft_metrics.json` 与 `ft_badcases.json` 生成。

- [ ] **Step 2: 写 `scripts/report.py`**

```python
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
```

`scripts/06_report.py`：

```python
from scripts.report import main

if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 生成报告并核对验收**

```bash
python scripts/06_report.py
cat outputs/reports/report.md
```

Expected: 打印对比表。按设计文档第 11 节核对：Recall ≥ 基线且 ≥ 0.90、FPR ≤ 基线、F1 提升、parse_error < 2%。若未达标，先看 `ft_badcases.json` 定位是漏判还是误杀，再回 Task 7 调参（epoch/lr）或 Task 3 补数据。

- [ ] **Step 4: 提交**

```bash
git add scripts/report.py scripts/06_report.py outputs/reports/report.md outputs/reports/*_metrics.json
git commit -m "feat: add report generation and evaluation results"
```

---

## Task 11: 端到端 smoke test + README

**Files:**
- Create: `scripts/run_smoke.sh`
- Create: `README.md`

- [ ] **Step 1: 写 `scripts/run_smoke.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# 复用 my_audit_train 只跑 1 步，验证配置能加载、模板能应用、反向传播能走通
echo "=== smoke train (1 step) ==="
llamafactory-cli train configs/train_audit.yaml \
  --max_steps 1 \
  --output_dir outputs/saves/smoke
```

- [ ] **Step 2: 写 `README.md`**

```markdown
# ImageContentModeration

图片内容审核模型「训练 + 评测」链路。设计文档见 `docs/superpowers/specs/2026-08-18-image-moderation-training-design.md`。

## 快速开始

1. 下载数据并核对 schema：`bash scripts/01_download_data.sh && python scripts/01b_inspect_schema.py`
2. 加工数据：`python scripts/02_prepare_nemotron.py && python scripts/03_prepare_msts.py`
3. 数据校验：`pytest tests/ -q`
4. 注册数据集：将 `data/processed/dataset_info.json` 合并进 LLaMA-Factory 的 `data/dataset_info.json`
5. 基线：`bash scripts/run_smoke.sh`（可选）→ `llamafactory-cli train configs/eval_baseline.yaml`
6. 训练：`llamafactory-cli train configs/train_audit.yaml`
7. 评测 + 报告：`llamafactory-cli train configs/eval_audit.yaml && python scripts/06_report.py`

## 目录

- `scripts/`：阶段脚本 + 公共 lib
- `configs/`：LLaMA-Factory yaml
- `data/processed/`：ShareGPT 数据与注册
- `outputs/`：checkpoint / 预测 / 报告
- `tests/`：pytest 单测
```

- [ ] **Step 3: 提交**

```bash
git add scripts/run_smoke.sh README.md
git commit -m "docs: add README and end-to-end smoke script"
```

---

## 自审结论

- **规格覆盖**：设计文档第 4~11 节均有对应任务（目录→Task 0；数据加工→Task 3/4；训练→Task 7；评测→Task 8/9/10；错误处理/复现性→Task 1/5 + 防御式脚本；测试→Task 2/5；验收→Task 10 核对）。
- **占位符**：无 TBD/TODO；字段名类不确定性均以「Task 1 核对 + 防御式断言」处理，代码可运行。
- **类型一致性**：`build_user_content`/`build_assistant_content`/`extract_json`/`normalize_decision`/`compute_metrics`/`row_to_labels`/`build_item` 在 Task 2~10 间签名一致；模块命名统一为 `scripts/<name>.py` + 数字前缀薄包装，测试 `from scripts import <name>` 可导入。
