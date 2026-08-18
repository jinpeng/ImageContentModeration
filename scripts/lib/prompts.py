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
