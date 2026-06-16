"""Download and normalize all sentiment datasets used by the experiments."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset


DATASET_SPECS = {
    "chnsenticorp": {
        "candidates": ["lansinuote/ChnSentiCorp", "seamew/ChnSentiCorp"],
        "text_fields": ["text"],
        "label_fields": ["label"],
        "splits": {"train": "train", "validation": "validation", "test": "test"},
    },
    "waimai_10k": {
        "candidates": ["dirtycomputer/waimai_10k", "XiangPan/waimai_10k"],
        "text_fields": ["review", "text", "sentence", "content"],
        "label_fields": ["label", "sentiment"],
        "splits": {"train": "train"},
    },
    "online_shopping_10_cats": {
        "candidates": [
            "dirtycomputer/online_shopping_10_cats",
            "zake7749/online_shopping_10_cats",
            "Bingsu/online_shopping_10_cats",
            "liyucheng/online_shopping_10_cats",
        ],
        "text_fields": ["review", "text", "sentence", "content"],
        "label_fields": ["label", "sentiment"],
        "splits": {"train": "train"},
    },
}


def choose_field(columns: Iterable[str], candidates: list[str]) -> str:
    columns = list(columns)
    for field in candidates:
        if field in columns:
            return field
    raise KeyError(f"Cannot find any of {candidates} in columns {columns}")


def label_to_id(value) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return 1 if value == 1 else 0
    text = str(value).strip().lower()
    if text in {"1", "positive", "pos", "正面", "好评", "满意"}:
        return 1
    if text in {"0", "negative", "neg", "负面", "差评", "不满"}:
        return 0
    raise ValueError(f"Unsupported label value: {value!r}")


def load_first_available(candidates: list[str]):
    last_error = None
    for name in candidates:
        try:
            print(f"[data] loading {name}")
            return name, load_dataset(name)
        except Exception as exc:  # noqa: BLE001 - keep trying mirrors.
            last_error = exc
            print(f"[data] failed {name}: {exc}")
    raise RuntimeError(f"All dataset candidates failed: {candidates}") from last_error


def normalize_dataset(dataset_name: str, seed: int) -> DatasetDict:
    spec = DATASET_SPECS[dataset_name]
    source_name, ds = load_first_available(spec["candidates"])

    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})

    normalized = {}
    for target_split, source_split in spec["splits"].items():
        if source_split not in ds:
            continue
        split = ds[source_split]
        text_field = choose_field(split.column_names, spec["text_fields"])
        label_field = choose_field(split.column_names, spec["label_fields"])

        def map_row(row):
            return {
                "text": str(row[text_field]).strip(),
                "label": label_to_id(row[label_field]),
                "source": dataset_name,
                "source_dataset": source_name,
            }

        keep = split.map(map_row, remove_columns=split.column_names)
        keep = keep.filter(lambda row: bool(row["text"]) and row["label"] in (0, 1))
        normalized[target_split] = keep

    result = DatasetDict(normalized)
    if set(result.keys()) == {"train"}:
        first = result["train"].train_test_split(test_size=0.2, seed=seed)
        second = first["test"].train_test_split(test_size=0.5, seed=seed)
        result = DatasetDict(
            {
                "train": first["train"],
                "validation": second["train"],
                "test": second["test"],
            }
        )
    return result


def to_sft(row: dict) -> dict:
    label = "positive" if int(row["label"]) == 1 else "negative"
    return {
        "instruction": "判断下面中文评论的情感倾向，只输出JSON。",
        "input": f"评论：{row['text']}",
        "output": json.dumps({"label": label, "confidence": 1.0}, ensure_ascii=False),
        "source": row.get("source", "unknown"),
    }


def save_jsonl(rows: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-per-dataset", type=int, default=0, help="0 means use all rows.")
    args = parser.parse_args()

    random.seed(args.seed)
    output_dir = Path(args.output_dir)
    all_splits: dict[str, list[Dataset]] = {"train": [], "validation": [], "test": []}

    for name in DATASET_SPECS:
        ds = normalize_dataset(name, seed=args.seed)
        dataset_dir = output_dir / name
        for split in ["train", "validation", "test"]:
            rows = list(ds[split])
            if split == "train" and args.max_train_per_dataset and len(rows) > args.max_train_per_dataset:
                rows = random.sample(rows, args.max_train_per_dataset)
                ds_split = Dataset.from_list(rows)
            else:
                ds_split = ds[split]

            save_jsonl(rows, dataset_dir / f"{split}.jsonl")
            save_jsonl((to_sft(row) for row in rows), dataset_dir / f"{split}_sft.jsonl")
            all_splits[split].append(ds_split)

    merged_dir = output_dir / "all"
    for split, parts in all_splits.items():
        merged = concatenate_datasets(parts).shuffle(seed=args.seed)
        rows = list(merged)
        save_jsonl(rows, merged_dir / f"{split}.jsonl")
        save_jsonl((to_sft(row) for row in rows), merged_dir / f"{split}_sft.jsonl")

    llama_dir = Path("data/llamafactory")
    llama_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "validation", "test"]:
        source = merged_dir / f"{split}_sft.jsonl"
        target = llama_dir / f"sentiment_all_{split}.jsonl"
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    dataset_info = {
        "sentiment_all_train": {
            "file_name": "sentiment_all_train.jsonl",
            "formatting": "alpaca",
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        },
        "sentiment_all_validation": {
            "file_name": "sentiment_all_validation.jsonl",
            "formatting": "alpaca",
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        },
    }
    (llama_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[data] saved normalized datasets to {output_dir}")
    print("[data] saved LLaMA-Factory files to data/llamafactory")


if __name__ == "__main__":
    main()

