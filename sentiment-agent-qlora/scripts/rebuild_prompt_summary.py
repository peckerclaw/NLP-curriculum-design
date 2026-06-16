"""Rebuild prompt-evaluation summary from per-prompt metric files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROMPT_ORDER = [
    "p0_naive",
    "p1_label_rules",
    "p2_json",
    "p3_few_shot",
    "p4_hidden_cot_json",
]


def optional_path(value: str) -> str | None:
    if value.strip().lower() in {"", "none", "false", "no"}:
        return None
    return value


def infer_n(metrics: dict) -> int:
    report = metrics.get("classification_report", {})
    macro_avg = report.get("macro avg", {})
    support = macro_avg.get("support")
    if support is not None:
        return int(support)
    matrix = metrics.get("confusion_matrix", [])
    return int(sum(sum(row) for row in matrix))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--base-model", default="models/hf/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    adapter_path = optional_path(args.adapter_path)
    summary = {}
    missing = []

    for prompt_name in PROMPT_ORDER:
        metrics_path = out_dir / f"{prompt_name}_metrics.json"
        if not metrics_path.exists():
            missing.append(prompt_name)
            continue
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        summary[prompt_name] = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "invalid_outputs": metrics.get("invalid_outputs", 0),
            "invalid_output_rate": metrics.get("invalid_output_rate", 0.0),
            "n": infer_n(metrics),
            "base_model": args.base_model,
            "adapter_path": adapter_path,
        }

    if args.require_all and missing:
        raise SystemExit(f"Missing prompt metrics: {', '.join(missing)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    if missing:
        print(f"[summary] Wrote {summary_path}; missing: {', '.join(missing)}")
    else:
        print(f"[summary] Wrote complete {summary_path}")


if __name__ == "__main__":
    main()

