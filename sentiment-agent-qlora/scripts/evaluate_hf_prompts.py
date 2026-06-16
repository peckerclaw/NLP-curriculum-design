"""Evaluate prompt templates with a local HF model, optionally with a LoRA adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_lab.metrics import compute_metrics, save_metrics, save_predictions
from sentiment_lab.model_infer import HFGenerateClient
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
    parser.add_argument("--prompt", action="append", choices=list(PROMPTS.keys()))
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--out-dir", default="results/hf_prompt_eval_base")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--raw-prompt", action="store_true", help="Do not wrap prompts in the Qwen chat template.")
    args = parser.parse_args()

    prompts = args.prompt or list(PROMPTS.keys())
    rows = read_jsonl(Path(args.data), args.limit)
    adapter_path = optional_path(args.adapter_path)
    client = HFGenerateClient(
        base_model=args.base_model,
        adapter_path=adapter_path,
        load_in_4bit=not args.no_4bit,
        use_chat_template=not args.raw_prompt,
    )
    summary = {}

    for prompt_name in prompts:
        y_true, y_pred, pred_rows = [], [], []
        invalid_count = 0
        for index, row in enumerate(rows):
            text = row["text"]
            raw = client.generate(
                build_prompt(prompt_name, text),
                temperature=args.temperature,
                top_p=args.top_p,
                num_predict=args.max_new_tokens,
            )
            pred = parse_prediction(raw)
            pred_label = pred["label"]
            if pred_label is None:
                invalid_count += 1
                pred_label = "negative"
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
                    "invalid_output": pred["label"] is None,
                    "raw": raw,
                }
            )

        metrics = compute_metrics(y_true, y_pred)
        metrics["invalid_outputs"] = invalid_count
        metrics["invalid_output_rate"] = invalid_count / len(rows) if rows else 0.0
        summary[prompt_name] = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "invalid_outputs": invalid_count,
            "invalid_output_rate": metrics["invalid_output_rate"],
            "n": len(rows),
            "base_model": args.base_model,
            "adapter_path": adapter_path,
        }
        out_dir = Path(args.out_dir)
        save_predictions(pred_rows, out_dir / f"{prompt_name}_predictions.csv")
        save_metrics(metrics, out_dir / f"{prompt_name}_metrics.json")
        print(
            f"[hf-prompt] {prompt_name}: "
            f"acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}, invalid={invalid_count}"
        )

    save_metrics(summary, Path(args.out_dir) / "summary.json")


if __name__ == "__main__":
    main()

