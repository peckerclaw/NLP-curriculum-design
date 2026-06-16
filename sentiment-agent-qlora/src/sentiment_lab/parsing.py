"""Parsing helpers for model outputs."""

from __future__ import annotations

import json
import re
from typing import Any

LABELS = {"positive", "negative"}
POSITIVE_WORDS = {"positive", "正面", "积极", "好评", "满意", "推荐"}
NEGATIVE_WORDS = {"negative", "负面", "消极", "差评", "不满", "糟糕"}


def normalize_label(value: Any) -> str | None:
    """Normalize model label text to positive/negative."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in LABELS:
        return text
    if text in POSITIVE_WORDS:
        return "positive"
    if text in NEGATIVE_WORDS:
        return "negative"
    if any(word in text for word in POSITIVE_WORDS):
        return "positive"
    if any(word in text for word in NEGATIVE_WORDS):
        return "negative"
    return None


def _extract_json_object(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*?\}", text, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def parse_prediction(raw: str) -> dict[str, Any]:
    """Parse a model response into label/confidence/raw."""
    raw = raw.strip()
    obj = _extract_json_object(raw)
    if obj is not None:
        label = normalize_label(obj.get("label") or obj.get("sentiment") or obj.get("情感"))
        confidence = obj.get("confidence", obj.get("score", obj.get("置信度", 0.0)))
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = min(max(confidence, 0.0), 1.0)
        return {"label": label, "confidence": confidence, "raw": raw, "parsed": obj}

    label = normalize_label(raw)
    if label is not None:
        return {"label": label, "confidence": 1.0, "raw": raw, "parsed": None}

    lower = raw.lower()
    pos_hit = any(word in lower for word in POSITIVE_WORDS)
    neg_hit = any(word in lower for word in NEGATIVE_WORDS)
    if pos_hit and not neg_hit:
        label = "positive"
    elif neg_hit and not pos_hit:
        label = "negative"
    else:
        label = None
    return {"label": label, "confidence": 0.0 if label is None else 0.5, "raw": raw, "parsed": None}


def label_to_id(label: str | int) -> int:
    """Convert a normalized label to the project id convention."""
    if isinstance(label, int):
        return label
    normalized = normalize_label(label)
    if normalized == "positive":
        return 1
    if normalized == "negative":
        return 0
    raise ValueError(f"Unknown label: {label}")


def id_to_label(label_id: int) -> str:
    """Convert 0/1 labels to negative/positive."""
    return "positive" if int(label_id) == 1 else "negative"

