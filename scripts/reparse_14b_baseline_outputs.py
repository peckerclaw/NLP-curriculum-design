from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = (
    ROOT
    / "cloud_finetune"
    / "full_runs"
    / "cloud-14b4bit-full-20260529-1935-final"
    / "sentiment-agent-qlora-cloud"
    / "results"
    / "cloud_runs"
    / "cloud-14b4bit-full-20260529-1935"
)
IN_CSV = RUN_ROOT / "base_full_infer" / "predictions.csv"
OUT_DIR = RUN_ROOT / "base_full_infer_reparsed"

POSITIVE_VALUES = {
    "positive",
    "pos",
    "正面",
    "积极",
    "好评",
    "满意",
    "推荐",
    "中性偏正面",
    "中性偏积极",
    "中性偏正",
    "轻微正面",
    "略偏正面",
}
NEGATIVE_VALUES = {
    "negative",
    "neg",
    "负面",
    "消极",
    "差评",
    "不满",
    "糟糕",
    "中性偏负面",
    "中性偏消极",
    "中性偏负",
    "中负",
    "轻微负面",
    "略偏负面",
    "悲伤",
}
NEUTRAL_OR_UNSUPPORTED = {
    "neutral",
    "mixed",
    "中性",
    "中立",
    "混合",
    "复杂",
    "复杂/感伤",
}
PREFERRED_KEYS = (
    "label",
    "sentiment",
    "情感",
    "情感倾向",
    "情感极性",
    "类别",
    "分类",
    "sentiment_label",
    "classification",
)


def normalize_label(value: Any) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    text = raw.lower()
    if text in POSITIVE_VALUES:
        return "positive"
    if text in NEGATIVE_VALUES:
        return "negative"
    if text in NEUTRAL_OR_UNSUPPORTED:
        return None
    if any(word in raw for word in POSITIVE_VALUES if word not in {"positive", "pos"}):
        return "positive"
    if any(word in raw for word in NEGATIVE_VALUES if word not in {"negative", "neg"}):
        return "negative"
    if "positive" in text and "negative" not in text:
        return "positive"
    if "negative" in text and "positive" not in text:
        return "negative"
    return None


def extract_json(raw: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*?\}", raw, flags=re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_prediction(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    obj = extract_json(text)
    if obj:
        for key in PREFERRED_KEYS:
            if key in obj:
                label = normalize_label(obj.get(key))
                if label:
                    return {"label": label, "parsed": obj, "parse_source": key}
        hits: list[tuple[str, str]] = []
        for key, value in obj.items():
            label = normalize_label(value)
            if label:
                hits.append((key, label))
        unique = sorted({label for _, label in hits})
        if len(unique) == 1:
            return {"label": unique[0], "parsed": obj, "parse_source": "any_json_value"}
        if hits:
            return {"label": hits[0][1], "parsed": obj, "parse_source": f"ambiguous:{hits[0][0]}"}
        return {"label": None, "parsed": obj, "parse_source": "json_unmapped"}

    label = normalize_label(text)
    return {"label": label, "parsed": None, "parse_source": "raw_text" if label else "unparsed"}


def label_to_id(label: str | None, default_id: int = 0) -> int:
    if label == "positive":
        return 1
    if label == "negative":
        return 0
    return default_id


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1-score": f1}


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    n = len(y_true)
    cm = [[0, 0], [0, 0]]
    for true, pred in zip(y_true, y_pred):
        cm[int(true)][int(pred)] += 1
    accuracy = (cm[0][0] + cm[1][1]) / n if n else 0.0
    neg = prf(cm[0][0], cm[1][0], cm[0][1])
    pos = prf(cm[1][1], cm[0][1], cm[1][0])
    support_neg = cm[0][0] + cm[0][1]
    support_pos = cm[1][0] + cm[1][1]
    macro_f1 = (neg["f1-score"] + pos["f1-score"]) / 2
    weighted_f1 = (
        neg["f1-score"] * support_neg + pos["f1-score"] * support_pos
    ) / n if n else 0.0
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm,
        "classification_report": {
            "negative": {**neg, "support": support_neg},
            "positive": {**pos, "support": support_pos},
            "accuracy": accuracy,
            "macro avg": {
                "precision": (neg["precision"] + pos["precision"]) / 2,
                "recall": (neg["recall"] + pos["recall"]) / 2,
                "f1-score": macro_f1,
                "support": n,
            },
            "weighted avg": {
                "precision": (neg["precision"] * support_neg + pos["precision"] * support_pos) / n if n else 0.0,
                "recall": (neg["recall"] * support_neg + pos["recall"] * support_pos) / n if n else 0.0,
                "f1-score": weighted_f1,
                "support": n,
            },
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with IN_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    pred_rows: list[dict[str, Any]] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    y_true_parseable: list[int] = []
    y_pred_parseable: list[int] = []
    y_pred_strict: list[int] = []
    parse_sources: Counter[str] = Counter()
    parsed_labels: Counter[str] = Counter()
    unmapped_values: Counter[str] = Counter()

    for row in rows:
        parsed = parse_prediction(row.get("raw", ""))
        parsed_label = parsed["label"]
        parse_sources[parsed["parse_source"]] += 1
        parsed_labels[str(parsed_label)] += 1
        invalid = parsed_label is None
        true_id = int(row["label"])
        pred_id = label_to_id(parsed_label, default_id=0)
        strict_pred_id = pred_id if not invalid else 1 - true_id
        y_true.append(true_id)
        y_pred.append(pred_id)
        y_pred_strict.append(strict_pred_id)
        if not invalid:
            y_true_parseable.append(true_id)
            y_pred_parseable.append(pred_id)
        if invalid and parsed["parsed"]:
            for value in parsed["parsed"].values():
                unmapped_values[str(value)] += 1
        pred_rows.append(
            {
                "index": row.get("index") or row.get("\ufeffindex"),
                "source": row.get("source"),
                "text": row.get("text"),
                "label": true_id,
                "pred": pred_id,
                "pred_label": "positive" if pred_id == 1 else "negative",
                "parsed_label": parsed_label or "",
                "invalid_output": invalid,
                "parse_source": parsed["parse_source"],
                "original_pred": row.get("pred"),
                "original_pred_label": row.get("pred_label"),
                "original_invalid_output": row.get("invalid_output"),
                "raw": row.get("raw", ""),
            }
        )

    metrics = compute_metrics(y_true, y_pred)
    strict_metrics = compute_metrics(y_true, y_pred_strict)
    parseable_metrics = compute_metrics(y_true_parseable, y_pred_parseable)
    metrics.update(
        {
            "n": len(rows),
            "source_predictions": str(IN_CSV),
            "default_for_unparsed": "negative",
            "invalid_outputs": sum(1 for row in pred_rows if row["invalid_output"]),
            "invalid_output_rate": sum(1 for row in pred_rows if row["invalid_output"]) / len(rows),
            "parseable_n": len(y_true_parseable),
            "parseable_metrics": parseable_metrics,
            "strict_invalid_wrong_metrics": strict_metrics,
            "parse_sources": dict(parse_sources),
            "parsed_labels": dict(parsed_labels),
            "unmapped_values_top20": unmapped_values.most_common(20),
        }
    )

    with (OUT_DIR / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "README.md").write_text(
        "\n".join(
            [
                "# 14B Base Direct Inference Reparsed",
                "",
                "This directory contains offline-reparsed metrics for the saved raw outputs in `base_full_infer/predictions.csv`.",
                "No model inference was rerun; only the parser schema was expanded for binary sentiment outputs.",
                "",
                f"- accuracy: {metrics['accuracy']:.6f}",
                f"- macro_f1: {metrics['macro_f1']:.6f}",
                f"- weighted_f1: {metrics['weighted_f1']:.6f}",
                f"- invalid_outputs: {metrics['invalid_outputs']} / {metrics['n']}",
                f"- parseable_accuracy: {parseable_metrics['accuracy']:.6f}",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({k: metrics[k] for k in ["accuracy", "macro_f1", "weighted_f1", "invalid_outputs", "invalid_output_rate", "parseable_n"]}, ensure_ascii=False, indent=2))
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()

