# Qwen2.5 中文情感分析课程设计说明

本项目完成了中文评论情感二分类任务，包含本地 Qwen2.5-3B QLoRA 实验与云端 Qwen2.5-14B LoRA 实验。任务输入是一条中文评论，输出为 `positive` 或 `negative`，并在 JSON prompt/reflection 实验中输出置信度。

## 当前最终结果

14B 云端实验已完成，最终上传也完成。OSS 前缀为：

`nlp-course-design/qwen25-14b-sentiment/cloud-14b4bit-full-20260529-1935/`

本地同步目录为：

`cloud_finetune/full_runs/cloud-14b4bit-full-20260529-1935-final/`

该目录包含最终 prompt/reflection 输出、metrics、预测 CSV、训练日志、运行配置、最佳推理配置、上传 manifest 和归档包。完整 14B base model 与 LoRA adapter 已上传到 OSS，本地未重复保存完整权重。

## 核心指标

| 模型 | 方法 | Accuracy | Macro-F1 |
|---|---|---:|---:|
| 3B 基座 | 最佳 prompt | 92.70% | 92.66% |
| 3B 基座 | reflection | 93.10% | 93.06% |
| 3B 微调 | 最佳 prompt | 94.67% | 94.65% |
| 3B 微调 | SFT 直接推理 | 94.63% | 94.62% |
| 14B 基座 | 最佳 prompt | 92.90% | 92.85% |
| 14B 基座 | reflection | 91.90% | 91.84% |
| 14B 微调 | 最佳 prompt | 96.13% | 96.12% |
| 14B 微调 | SFT 直接推理 | 96.20% | 96.19% |

## 报告与文档

高分实验报告：

`sentiment-agent-qlora/docs/实验报告-14B云端QLoRA与Prompt-Reflection高分版.md`

技术复现文档：

`sentiment-agent-qlora/docs/技术复现文档-14B云端QLoRA实验.md`

原本地 3B 项目文档：

`sentiment-agent-qlora/docs/`

## 关键实验设计

Prompt 实验包含五种模板：naive、label rules、JSON、few-shot、hidden-CoT JSON。结果显示，JSON 约束与隐藏式推理关注点最稳定，few-shot 在跨领域评论中不一定更优。

Reflection 实验将模型作为“情感分类复核器”，检查初始结果是否被转折、讽刺、局部夸赞或局部抱怨误导。实验显示，reflection 对未微调 3B 有增益，但在微调后和 14B 上不应无条件全量使用，更适合作为低置信度或复杂样本的条件触发机制。

LoRA/QLoRA 微调将任务格式和标签边界写入少量 adapter 参数。3B QLoRA 可训练参数约 29.93M，占 0.9607%；14B LoRA 可训练参数约 68.81M，占 0.4637%。14B 微调后完整推理 accuracy 达到 96.20%。

## 复现入口

本地 3B 代码入口：

`sentiment-agent-qlora/scripts/`

云端 14B 脚本：

`cloud_finetune/run_14b_prompt_reflection.sh`

`cloud_finetune/upload_14b_artifacts_to_oss.py`

`cloud_finetune/finalize_14b_upload.sh`

更多命令见：

`sentiment-agent-qlora/docs/技术复现文档-14B云端QLoRA实验.md`

