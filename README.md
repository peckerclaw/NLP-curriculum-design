# NLP Curriculum Design: Qwen2.5 Chinese Sentiment Analysis

本仓库为课程设计公开复现仓库，面向审阅者提供中文评论情感分析系统的代码、配置、实验报告、图表脚本和关键指标摘要。

## 项目内容

- `sentiment-agent-qlora/`：本地 3B 实验代码、QLoRA 配置、Prompt/Reflection 评测脚本、报告与图表。
- `cloud_finetune/`：云端 14B LoRA 训练、推理、Prompt/Reflection 评测与 OSS 上传相关脚本。
- `scripts/`：报告图表生成脚本与 14B baseline 离线标准化解析脚本。
- `cloud_finetune/results_summaries/`：云端关键 metrics、manifest 与说明文件摘要。

## 推荐阅读顺序

1. `sentiment-agent-qlora/docs/实验报告-14B云端QLoRA与Prompt-Reflection高分版-v7.md`
2. `sentiment-agent-qlora/docs/技术复现文档-v3-审阅复现版.md`
3. `README-14B云端实验.md`

## 关键结果

| 实验 | 测试集 | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| 3B QLoRA direct | 3000 | 94.63% | 94.62% |
| 14B base direct standardized | 8677 | 90.05% | 89.92% |
| 14B LoRA direct | 8677 | 96.20% | 96.19% |

## 大文件说明

完整 14B base model、LoRA adapter、全量预测 CSV 和云端完整日志不作为普通 Git 文件提交。复现时请从官方模型源下载 Qwen2.5-14B-Instruct；课程提交材料或经授权的对象存储/Release artifact 可用于核验 adapter、完整日志、metrics 与预测文件。

仓库不包含私有 OSS 凭证、SSH 私钥路径或 GitHub token。

