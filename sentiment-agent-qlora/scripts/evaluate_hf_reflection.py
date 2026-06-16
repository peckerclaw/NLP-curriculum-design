"""Evaluate reflection with a local HF model, optionally with a LoRA adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_lab.agent import SentimentAgent
from sentiment_lab.metrics import compute_metrics, save_metrics, save_predictions
from sentiment_lab.model_infer import HFGenerateClient
from sentiment_lab.parsing import label_to_id
from sentiment_lab.prompts import PROMPTS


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
    parser.add_argument("--base-model", default="models/hf/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-path", default="", help="Optional LoRA adapter path. Empty means base model only.")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--prompt", default="p3_few_shot", choices=list(PROMPTS.keys()))
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--out-dir", default="results/hf_reflection_eval_base")
    parser.add_argument("--raw-prompt", action="store_true", help="Do not wrap prompts in the Qwen chat template.")
    args = parser.parse_args()

    rows = read_jsonl(Path(args.data), args.limit)
    adapter_path = optional_path(args.adapter_path)
    client = HFGenerateClient(
        base_model=args.base_model,
        adapter_path=adapter_path,
        load_in_4bit=not args.no_4bit,
        use_chat_template=not args.raw_prompt,
    )
    agent = SentimentAgent(client, prompt_name=args.prompt, reflection_threshold=args.threshold)

    y_true, y_pred, pred_rows = [], [], []
    invalid_count = 0
    reflection_count = 0
    changed_count = 0
    for index, row in enumerate(rows):
        pred = agent.classify(row["text"], use_reflection=True)
        pred_label = pred["label"]
        if pred_label is None:
            invalid_count += 1
            pred_label = "negative"
        used_reflection = bool(pred.get("used_reflection", False))
        reflection_count += int(used_reflection)
        before = pred.get("before_reflection") or {}
        changed_count += int(used_reflection and before.get("label") != pred.get("label"))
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
                "invalid_output": pred["label"] is None,
                "used_reflection": used_reflection,
                "reflection_changed_label": used_reflection and before.get("label") != pred.get("label"),
                "raw": pred.get("raw", ""),
                "before_reflection": json.dumps(before, ensure_ascii=False),
            }
        )

    metrics = compute_metrics(y_true, y_pred)
    metrics.update(
        {
            "invalid_outputs": invalid_count,
            "invalid_output_rate": invalid_count / len(rows) if rows else 0.0,
            "reflection_count": reflection_count,
            "reflection_rate": reflection_count / len(rows) if rows else 0.0,
            "reflection_changed_label_count": changed_count,
            "reflection_changed_label_rate": changed_count / reflection_count if reflection_count else 0.0,
            "base_model": args.base_model,
            "adapter_path": adapter_path,
            "prompt": args.prompt,
            "threshold": args.threshold,
        }
    )
    out_dir = Path(args.out_dir)
    save_predictions(pred_rows, out_dir / "reflection_predictions.csv")
    save_metrics(metrics, out_dir / "reflection_metrics.json")
    print(
        f"[hf-reflection] acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}, "
        f"reflected={reflection_count}, changed={changed_count}, invalid={invalid_count}"
    )


if __name__ == "__main__":
    main()

