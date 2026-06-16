"""Evaluate a QLoRA adapter or base HF model on normalized jsonl data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_lab.metrics import compute_metrics, save_metrics, save_predictions
from sentiment_lab.model_infer import HFSentimentModel
from sentiment_lab.parsing import label_to_id


def read_jsonl(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def optional_path(value: str) -> str | None:
    if value.strip().lower() in {"", "none", "false", "no"}:
        return None
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/all/test.jsonl")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-path", default="models/qwen25-3b-sentiment-qlora")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-dir", default="results/finetuned_eval")
    args = parser.parse_args()

    rows = read_jsonl(Path(args.data), args.limit)
    adapter = optional_path(args.adapter_path)
    model = HFSentimentModel(args.base_model, adapter_path=adapter, load_in_4bit=not args.no_4bit)

    y_true, y_pred, pred_rows = [], [], []
    for index, row in enumerate(rows):
        pred = model.predict(row["text"])
        pred_label = pred["label"] or "negative"
        y_true.append(int(row["label"]))
        y_pred.append(label_to_id(pred_label))
        pred_rows.append(
            {
                "index": index,
                "source": row.get("source"),
                "text": row["text"],
                "label": int(row["label"]),
                "pred": label_to_id(pred_label),
                "pred_label": pred_label,
                "confidence": pred.get("confidence", 0.0),
                "raw": pred.get("raw", ""),
            }
        )

    metrics = compute_metrics(y_true, y_pred)
    out_dir = Path(args.out_dir)
    save_predictions(pred_rows, out_dir / "finetuned_predictions.csv")
    save_metrics(metrics, out_dir / "finetuned_metrics.json")
    print(f"[finetuned] acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

