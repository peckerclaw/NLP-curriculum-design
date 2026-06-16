"""Evaluate Ollama prompt templates on a normalized jsonl dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_lab.metrics import compute_metrics, save_metrics, save_predictions
from sentiment_lab.ollama_client import OllamaClient
from sentiment_lab.parsing import label_to_id, parse_prediction
from sentiment_lab.prompts import PROMPTS, build_prompt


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
    parser.add_argument("--prompt", action="append", choices=list(PROMPTS.keys()))
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--out-dir", default="results/prompt_eval")
    args = parser.parse_args()

    prompts = args.prompt or list(PROMPTS.keys())
    rows = read_jsonl(Path(args.data), args.limit)
    client = OllamaClient(base_url=args.base_url, model=args.model)
    summary = {}

    for prompt_name in prompts:
        y_true, y_pred, pred_rows = [], [], []
        for index, row in enumerate(rows):
            text = row["text"]
            raw = client.generate(build_prompt(prompt_name, text))
            pred = parse_prediction(raw)
            pred_label = pred["label"] or "negative"
            y_true.append(int(row["label"]))
            y_pred.append(label_to_id(pred_label))
            pred_rows.append(
                {
                    "index": index,
                    "source": row.get("source"),
                    "text": text,
                    "label": int(row["label"]),
                    "pred": label_to_id(pred_label),
                    "pred_label": pred_label,
                    "confidence": pred.get("confidence", 0.0),
                    "raw": raw,
                }
            )

        metrics = compute_metrics(y_true, y_pred)
        summary[prompt_name] = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "n": len(rows),
        }
        out_dir = Path(args.out_dir)
        save_predictions(pred_rows, out_dir / f"{prompt_name}_predictions.csv")
        save_metrics(metrics, out_dir / f"{prompt_name}_metrics.json")
        print(f"[prompt] {prompt_name}: acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}")

    save_metrics(summary, Path(args.out_dir) / "summary.json")


if __name__ == "__main__":
    main()

