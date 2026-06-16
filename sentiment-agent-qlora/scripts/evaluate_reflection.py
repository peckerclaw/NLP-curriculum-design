"""Evaluate the reflection agent on low-confidence or marker-containing samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_lab.agent import SentimentAgent
from sentiment_lab.metrics import compute_metrics, save_metrics, save_predictions
from sentiment_lab.ollama_client import OllamaClient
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/all/test.jsonl")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--prompt", default="p3_few_shot")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--out-dir", default="results/reflection_eval")
    args = parser.parse_args()

    rows = read_jsonl(Path(args.data), args.limit)
    client = OllamaClient(base_url=args.base_url, model=args.model)
    agent = SentimentAgent(client, prompt_name=args.prompt, reflection_threshold=args.threshold)

    y_true, y_pred, pred_rows = [], [], []
    for index, row in enumerate(rows):
        pred = agent.classify(row["text"], use_reflection=True)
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
                "used_reflection": pred.get("used_reflection", False),
                "raw": pred.get("raw", ""),
                "before_reflection": json.dumps(pred.get("before_reflection"), ensure_ascii=False),
            }
        )

    metrics = compute_metrics(y_true, y_pred)
    out_dir = Path(args.out_dir)
    save_predictions(pred_rows, out_dir / "reflection_predictions.csv")
    save_metrics(metrics, out_dir / "reflection_metrics.json")
    print(f"[reflection] acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

