# Qwen2.5-14B-Instruct 4-bit LoRA 情感分类云端实验报告

## 1. 实验概述

本次实验在华为云 ModelArts Notebook 的 Tesla V100-PCIE-32GB 实例上完成，目标是基于前期灰度测试得到的最优配置，执行完整的“微调前推理 -> LoRA 微调 -> 微调后推理”流程，并比较微调前后在全量测试集上的情感分类效果。

实验运行名：`cloud-14b4bit-full-20260529-1935`

云端持久化目录统一使用 `$CLOUD_WORKDIR`，避免实例停止后非持久目录内容丢失。

## 2. 实验环境

| 项目 | 配置 |
| --- | --- |
| GPU | Tesla V100-PCIE-32GB |
| 显存 | 32510 MiB |
| Python 环境 | `$CLOUD_WORKDIR/cloud_finetune/venv-cu113` |
| PyTorch | `1.12.1+cu113` |
| CUDA | PyTorch CUDA 11.3，可用 |
| 模型 | `Qwen/Qwen2.5-14B-Instruct` |
| 量化 | bitsandbytes 4-bit NF4，FP16 compute |
| 微调方法 | LoRA |

说明：未修改系统预装 CUDA 或系统 Python。bitsandbytes 与 CUDA 11 相关依赖均放在项目 venv 内，并通过运行时 `LD_LIBRARY_PATH` 指向项目环境。

## 3. 数据集

数据由三个中文情感数据集整理合并：

| 数据集 | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| ChnSentiCorp | 9600 | 1200 | 1200 |
| waimai_10k | 9589 | 1199 | 1199 |
| online_shopping_10_cats | 50219 | 6277 | 6278 |
| 合计 | 69408 | 8676 | 8677 |

训练脚本中可用样本统计：

| 集合 | 原始样本 | 可用样本 |
| --- | ---: | ---: |
| Train | 69408 | 69073 |
| Validation | 8676 | 8638 |

## 4. 实验配置

推理配置来自灰度测试中的 14B 4-bit 最优组合：

| 参数 | 值 |
| --- | --- |
| `batch_size` | 16 |
| `max_new_tokens` | 16 |
| `do_sample` | false |
| `adapter_path` | 微调前为 none，微调后为 LoRA adapter |

微调配置：

| 参数 | 值 |
| --- | --- |
| `cutoff_len` | 384 |
| `epochs` | 1 |
| `learning_rate` | 2e-4 |
| `per_device_train_batch_size` | 12 |
| `per_device_eval_batch_size` | 12 |
| `gradient_accumulation_steps` | 1 |
| `effective_batch_size` | 12 |
| `lora_rank` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| `save_steps` | 500 |
| `logging_steps` | 10 |

LoRA 参数规模：

| 项目 | 数值 |
| --- | ---: |
| Trainable params | 68,812,800 |
| Total params | 14,838,846,464 |
| Trainable ratio | 0.4637% |

## 5. 运行过程

| 阶段 | 状态 | 耗时 |
| --- | --- | ---: |
| 环境检查 | 完成 | 2 秒 |
| 模型确认/下载 | 完成 | 2 秒 |
| 数据准备 | 完成 | 55 秒 |
| 微调前全量推理 | 完成 | 33 分 53 秒 |
| LoRA 全量微调 | 完成 | 8 小时 25 分 17 秒 |
| 微调后全量推理 | 完成 | 44 分 18 秒 |

完整流程开始于 `2026-05-29T23:58:05`，结束于 `2026-05-30T09:42:39`。

训练日志统计：

| 指标 | 数值 |
| --- | ---: |
| Trainer CSV 记录数 | 591 |
| Optimizer steps | 5757 |
| 训练样本吞吐 | 2.286 samples/s |
| 训练 step 吞吐 | 0.191 steps/s |
| 最终 train loss | 0.0170 |
| 最终 eval loss | 0.00795 |
| 日志 loss 首值 | 2.6043 |
| 日志 loss 末值 | 0.0109 |
| CUDA max allocated | 28487.40 MB |
| CUDA max reserved | 31490.00 MB |

显存使用接近 V100 32GB 上限，说明配置基本达到了“保证速度前提下尽量利用显存”的目标。

## 6. 实验结果

全量测试集大小：8677。

| 模型阶段 | Accuracy | Macro-F1 | Weighted-F1 | Invalid 输出数 | Invalid 比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 微调前 14B 4-bit | 0.5950 | 0.4956 | 0.5056 | 7260 | 83.67% |
| 微调后 14B 4-bit LoRA | 0.9620 | 0.9619 | 0.9620 | 5 | 0.058% |

微调前混淆矩阵：

| True \\ Pred | Negative | Positive |
| --- | ---: | ---: |
| Negative | 4508 | 25 |
| Positive | 3489 | 655 |

微调后混淆矩阵：

| True \\ Pred | Negative | Positive |
| --- | ---: | ---: |
| Negative | 4387 | 146 |
| Positive | 184 | 3960 |

微调后相对微调前：

| 指标 | 提升 |
| --- | ---: |
| Accuracy | +0.3669 |
| Macro-F1 | +0.4663 |
| Invalid 输出比例 | -83.61 个百分点 |

## 7. 结果分析

微调前，14B 4-bit 虽然在灰度测试中已经优于 3B/7B，但在全量测试集中存在严重的输出格式问题：invalid output rate 达到 83.67%。由于无效输出在评测时被回退为 negative，模型对 positive 类召回率很低，仅 0.1581，导致 macro-F1 只有 0.4956。

微调后，模型几乎完全学会了任务输出格式，invalid output rate 降至 0.058%。同时 positive 类召回率从 0.1581 提升到 0.9556，negative 类也保持较高表现。最终 accuracy 达到 0.9620，macro-F1 达到 0.9619，说明 LoRA 微调不仅提升了分类能力，也显著稳定了结构化输出。

从资源角度看，14B 4-bit 的训练吞吐约 2.286 samples/s，明显慢于 3B/7B，但效果提升非常显著。本课设目标若优先追求最终效果，应采用 14B 4-bit LoRA；若需要快速迭代或演示 baseline，则可保留 3B FP16 配置。

## 8. 文件与日志归档

本地已下载完整日志和结果：

| 内容 | 本地路径 |
| --- | --- |
| 完整日志归档 | `D:\自然语言处理\课设\cloud_finetune\full_runs\cloud-14b4bit-full-20260529-1935-logs.zip` |
| 运行状态 | `D:\自然语言处理\课设\cloud_finetune\full_runs\cloud_finetune\runs\cloud-14b4bit-full-20260529-1935\status.json` |
| 总 nohup 日志 | `D:\自然语言处理\课设\cloud_finetune\full_runs\cloud_finetune\logs\cloud-14b4bit-full-20260529-1935.nohup.log` |
| 训练阶段完整日志 | `D:\自然语言处理\课设\cloud_finetune\full_runs\cloud_finetune\runs\cloud-14b4bit-full-20260529-1935\logs\05_train_lora_fp16.log` |
| Trainer CSV | `D:\自然语言处理\课设\cloud_finetune\full_runs\sentiment-agent-qlora-cloud\results\cloud_runs\cloud-14b4bit-full-20260529-1935\train_logs\cloud-14b4bit-full-20260529-1935\trainer_log_history.csv` |
| Trainer JSONL | `D:\自然语言处理\课设\cloud_finetune\full_runs\sentiment-agent-qlora-cloud\results\cloud_runs\cloud-14b4bit-full-20260529-1935\train_logs\cloud-14b4bit-full-20260529-1935\trainer_log_history.jsonl` |
| 微调前指标 | `D:\自然语言处理\课设\cloud_finetune\full_runs\sentiment-agent-qlora-cloud\results\cloud_runs\cloud-14b4bit-full-20260529-1935\base_full_infer\metrics.json` |
| 微调后指标 | `D:\自然语言处理\课设\cloud_finetune\full_runs\sentiment-agent-qlora-cloud\results\cloud_runs\cloud-14b4bit-full-20260529-1935\finetuned_full_infer\metrics.json` |

云端关键输出路径：

| 内容 | 云端路径 |
| --- | --- |
| Run 状态 | `$CLOUD_WORKDIR/cloud_finetune/runs/cloud-14b4bit-full-20260529-1935/status.json` |
| 结果目录 | `$CLOUD_WORKDIR/sentiment-agent-qlora-cloud/results/cloud_runs/cloud-14b4bit-full-20260529-1935` |
| LoRA Adapter | `$ARTIFACT_ROOT/adapters/qwen25_14b_4bit-sentiment-lora-cloud-14b4bit-full-20260529-1935` |

## 9. 结论

本次云端完整实验成功完成。Qwen2.5-14B-Instruct 4-bit LoRA 在全量测试集上取得 96.20% accuracy 和 96.19% macro-F1，显著优于微调前结果。实验验证了在 V100 32GB 上使用 4-bit 量化加载 14B 模型并进行 LoRA 微调是可行的；虽然训练耗时较长，但最终效果满足课设实验的性能目标。

