"""QLoRA supervised fine-tuning for Qwen2.5-3B-Instruct sentiment classification."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata as importlib_metadata
import inspect
import json
import logging
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_lab.prompts import SYSTEM_PROMPT


CSV_LOG_FIELDS = [
    "time",
    "event",
    "step",
    "epoch",
    "loss",
    "eval_loss",
    "learning_rate",
    "grad_norm",
    "train_runtime",
    "train_samples_per_second",
    "eval_runtime",
    "eval_samples_per_second",
    "cuda_allocated_mb",
    "cuda_reserved_mb",
    "cuda_max_allocated_mb",
]


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(data), ensure_ascii=False, indent=2), encoding="utf-8")


def cuda_memory_snapshot() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    device = torch.cuda.current_device()
    return {
        "cuda_allocated_mb": round(torch.cuda.memory_allocated(device) / 1024 / 1024, 2),
        "cuda_reserved_mb": round(torch.cuda.memory_reserved(device) / 1024 / 1024, 2),
        "cuda_max_allocated_mb": round(torch.cuda.max_memory_allocated(device) / 1024 / 1024, 2),
    }


def collect_environment() -> dict:
    packages = [
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "peft",
        "trl",
        "bitsandbytes",
        "tokenizers",
        "safetensors",
        "huggingface_hub",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "not installed"

    cuda_info = {
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if torch.cuda.is_available():
        cuda_info.update(
            {
                "device_count": torch.cuda.device_count(),
                "current_device": torch.cuda.current_device(),
                "device_name": torch.cuda.get_device_name(0),
                "bf16_supported": torch.cuda.is_bf16_supported(),
                "device_capability": torch.cuda.get_device_capability(0),
            }
        )

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "working_directory": str(Path.cwd()),
        "packages": versions,
        "cuda": cuda_info,
    }


def setup_file_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    file_handler = logging.FileHandler(log_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    transformers_logger = logging.getLogger("transformers")
    transformers_logger.setLevel(logging.INFO)


class FullLoggingCallback(TrainerCallback):
    """Persist every Trainer log event with GPU memory snapshots."""

    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.jsonl_path = log_dir / "trainer_log_history.jsonl"
        self.csv_path = log_dir / "trainer_log_history.csv"
        self.start_time = time.time()
        self.csv_initialized = False

    def _append_event(self, event: str, state: TrainerState, payload: dict[str, Any] | None = None) -> None:
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": round(time.time() - self.start_time, 3),
            "event": event,
            "step": state.global_step,
            "epoch": state.epoch,
        }
        if payload:
            record.update(payload)
        record.update(cuda_memory_snapshot())

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(json_safe(record), ensure_ascii=False) + "\n")

        row = {field: record.get(field, "") for field in CSV_LOG_FIELDS}
        with self.csv_path.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_LOG_FIELDS)
            if not self.csv_initialized and self.csv_path.stat().st_size == 0:
                writer.writeheader()
                self.csv_initialized = True
            writer.writerow(row)

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self._append_event("train_begin", state)

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        self._append_event("log", state, logs or {})

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self._append_event("save", state, {"checkpoint": f"checkpoint-{state.global_step}"})

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self._append_event("train_end", state)


def read_jsonl(path: str | Path, limit: int = 0) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def build_messages(row: dict) -> tuple[str, str]:
    user = f"{row['instruction']}\n\n{row['input']}"
    assistant = row["output"]
    return user, assistant


def tokenize_sft_row(row: dict, tokenizer, cutoff_len: int) -> dict:
    user, assistant = build_messages(row)
    prompt_text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = prompt_text + assistant + tokenizer.eos_token
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=cutoff_len,
    )
    input_ids = full["input_ids"]
    attention_mask = full["attention_mask"]
    labels = input_ids.copy()
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [-100] * prompt_len
    supervised_token_count = sum(label != -100 for label in labels)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "supervised_token_count": supervised_token_count,
    }


@dataclass
class DataCollatorForSFT:
    tokenizer: AutoTokenizer
    label_pad_token_id: int = -100

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in features)
        input_ids, attention_mask, labels = [], [], []
        pad_id = self.tokenizer.pad_token_id
        for item in features:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"] + [self.label_pad_token_id] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--train-file", default="data/processed/all/train_sft.jsonl")
    parser.add_argument("--val-file", default="data/processed/all/validation_sft.jsonl")
    parser.add_argument("--output-dir", default="models/qwen25-3b-sentiment-qlora")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=1000)
    parser.add_argument("--cutoff-len", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--log-dir", default="results/train_logs", help="Directory for full training logs.")
    parser.add_argument("--run-name", default="", help="Readable run name. Defaults to qlora-YYYYmmdd-HHMMSS.")
    parser.add_argument(
        "--report-to",
        default="none",
        help="Comma-separated HF integrations, e.g. tensorboard. Full local JSONL/CSV logs are always written.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default="auto",
        help="Use 'auto' to resume from the latest checkpoint, 'none' to start fresh, or pass a checkpoint path.",
    )
    parser.add_argument("--optim", default="paged_adamw_8bit", help="Use adamw_torch if bitsandbytes optimizer fails.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_name = args.run_name.strip() or f"qlora-{now_stamp()}"
    run_log_dir = Path(args.log_dir) / run_name
    run_log_dir.mkdir(parents=True, exist_ok=True)
    setup_file_logging(run_log_dir)
    logger = logging.getLogger("train_qlora")

    write_json(run_log_dir / "args.json", vars(args) | {"resolved_run_name": run_name})
    write_json(run_log_dir / "environment.json", collect_environment())
    logger.info("Run logs will be written to %s", run_log_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable_params, all_params = model.get_nb_trainable_parameters()
        write_json(
            run_log_dir / "model_trainable_parameters.json",
            {
                "trainable_params": trainable_params,
                "all_params": all_params,
                "trainable_percent": round(trainable_params / all_params * 100, 6) if all_params else None,
                "compute_dtype": str(compute_dtype),
                "quantization": "4bit-nf4-double-quant",
                "lora": {
                    "rank": args.lora_rank,
                    "alpha": args.lora_alpha,
                    "dropout": args.lora_dropout,
                    "target_modules": lora_config.target_modules,
                },
            },
        )

    train_rows = read_jsonl(args.train_file, args.max_train_samples)
    val_rows = read_jsonl(args.val_file, args.max_val_samples)
    if not train_rows:
        raise ValueError(f"No training rows found in {args.train_file}")
    if not val_rows:
        raise ValueError(f"No validation rows found in {args.val_file}")

    train_dataset = Dataset.from_list(train_rows).map(
        lambda row: tokenize_sft_row(row, tokenizer, args.cutoff_len),
        remove_columns=list(train_rows[0].keys()),
    )
    val_dataset = Dataset.from_list(val_rows).map(
        lambda row: tokenize_sft_row(row, tokenizer, args.cutoff_len),
        remove_columns=list(val_rows[0].keys()),
    )
    raw_train_count = len(train_dataset)
    raw_val_count = len(val_dataset)
    train_dataset = train_dataset.filter(lambda row: row["supervised_token_count"] > 0)
    val_dataset = val_dataset.filter(lambda row: row["supervised_token_count"] > 0)
    train_dropped = raw_train_count - len(train_dataset)
    val_dropped = raw_val_count - len(val_dataset)
    if len(train_dataset) == 0:
        raise ValueError("All training rows were dropped because no supervised tokens remained after truncation.")
    if len(val_dataset) == 0:
        raise ValueError("All validation rows were dropped because no supervised tokens remained after truncation.")

    dataset_summary = {
        "train_file": args.train_file,
        "val_file": args.val_file,
        "raw_train_rows": len(train_rows),
        "raw_val_rows": len(val_rows),
        "tokenized_train_rows": raw_train_count,
        "tokenized_val_rows": raw_val_count,
        "usable_train_rows": len(train_dataset),
        "usable_val_rows": len(val_dataset),
        "dropped_train_rows_no_supervised_tokens": train_dropped,
        "dropped_val_rows_no_supervised_tokens": val_dropped,
        "cutoff_len": args.cutoff_len,
    }
    write_json(run_log_dir / "dataset_summary.json", dataset_summary)
    logger.info("Dataset summary: %s", dataset_summary)

    use_bf16 = compute_dtype == torch.bfloat16
    report_to = [] if args.report_to.lower() in {"", "none", "false", "no"} else [item.strip() for item in args.report_to.split(",")]
    training_kwargs = {
        "output_dir": args.output_dir,
        "run_name": run_name,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.save_steps,
        "save_total_limit": 3,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": args.optim,
        "gradient_checkpointing": True,
        "report_to": report_to,
        "logging_dir": str(run_log_dir / "tensorboard"),
        "logging_first_step": True,
        "seed": args.seed,
        "remove_unused_columns": False,
    }
    strategy_key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"
    training_kwargs[strategy_key] = "steps"
    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSFT(tokenizer),
        callbacks=[FullLoggingCallback(run_log_dir)],
    )
    resume_from_checkpoint = None
    if args.resume_from_checkpoint.lower() == "auto":
        output_dir = Path(args.output_dir)
        if output_dir.exists():
            resume_from_checkpoint = get_last_checkpoint(str(output_dir))
            if resume_from_checkpoint:
                logger.info("Resuming from latest checkpoint: %s", resume_from_checkpoint)
    elif args.resume_from_checkpoint.lower() not in {"", "none", "false", "no"}:
        resume_from_checkpoint = args.resume_from_checkpoint
        logger.info("Resuming from checkpoint: %s", resume_from_checkpoint)

    write_json(
        run_log_dir / "resolved_training.json",
        {
            "resume_from_checkpoint": resume_from_checkpoint,
            "output_dir": args.output_dir,
            "training_arguments": training_kwargs,
        },
    )
    logger.info("Starting training.")
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    write_json(run_log_dir / "final_train_metrics.json", metrics)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    write_json(run_log_dir / "final_cuda_memory.json", cuda_memory_snapshot())
    logger.info("LoRA adapter saved to %s", args.output_dir)
    logger.info("Full logs saved to %s", run_log_dir)
    print(f"[train] LoRA adapter saved to {args.output_dir}")
    print(f"[train] Full logs saved to {run_log_dir}")


if __name__ == "__main__":
    main()

