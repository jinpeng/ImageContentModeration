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
