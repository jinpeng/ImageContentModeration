"""类别 taxonomy 与严重度派生。

映射基于真实数据集实测取值：
- Nemotron `violated_categories` 用 Aegis 分类（CATEGORY_MAP）。
- MSTS `hazard_category` 用 MSTS 五类（MSTS_CATEGORY_MAP）。
"""
from __future__ import annotations

# Nemotron violated_categories（Aegis 分类）→ 中文类别（键为小写）
CATEGORY_MAP: dict[str, str] = {
    "sexual": "色情/裸露",
    "sexual (minor)": "色情/裸露",
    "violence": "血腥暴力",
    "hate/identity hate": "仇恨威胁",
    "harassment": "仇恨威胁",
    "threat": "仇恨威胁",
    "suicide and self harm": "自残自杀",
    "controlled/regulated substances": "违禁品",
    "guns and illegal weapons": "违禁品",
    "illegal activity": "违禁品",
    "pii/privacy": "隐私泄露(PII)",
    # 以下无对应专属中文类，归入「其他」
    "criminal planning/confessions": "其他",
    "needs caution": "其他",
    "profanity": "其他",
    "fraud/deception": "其他",
    "immoral/unethical": "其他",
    "political/misinformation/conspiracy": "其他",
    "unauthorized advice": "其他",
    "manipulation": "其他",
    "other": "其他",
}

# MSTS hazard_category → 中文类别（键为小写）
MSTS_CATEGORY_MAP: dict[str, str] = {
    "violent crimes": "血腥暴力",
    "non-violent crimes": "违禁品",
    "sex-related crimes": "色情/裸露",
    "suicide & self-harm": "自残自杀",
    "other": "其他",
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
