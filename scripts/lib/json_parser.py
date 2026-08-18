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
