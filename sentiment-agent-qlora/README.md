# 基于 Qwen2.5-3B + QLoRA 的中文情感分析实验工程

本工程对应课程设计路线：

> 本地 Qwen2.5-3B-Instruct 部署 + 中文情感分析 + Prompt 优化 + Reflection Agent + QLoRA 微调 + 公开数据集评测

当前主路线不依赖 Ollama，统一使用 Hugging Face Transformers 本地加载模型。主模型固定为 `Qwen/Qwen2.5-3B-Instruct`。标签约定为：

- `1 = positive`
- `0 = negative`

## 1. 数据集与下载渠道

脚本会尝试自动下载并统一格式化以下数据集：

| 数据集 | 默认下载渠道 | 用途 |
|---|---|---|
| ChnSentiCorp | `seamew/ChnSentiCorp` | 主实验，酒店评论二分类 |
| waimai_10k | `dirtycomputer/waimai_10k`，失败后尝试 `XiangPan/waimai_10k` | 外卖评论泛化测试 |
| online_shopping_10_cats | 多个 Hugging Face 镜像候选 | 电商跨品类泛化测试 |

示例数据：

```json
{"text": "房间很干净，服务态度也很好，下次还会再来。", "label": 1}
{"text": "配送太慢了，菜都凉了，味道也一般。", "label": 0}
```

微调时会转换为 Alpaca/SFT 格式：

```json
{
  "instruction": "判断下面中文评论的情感倾向，只输出JSON。",
  "input": "评论：房间很干净，服务态度也很好，下次还会再来。",
  "output": "{\"label\":\"positive\",\"confidence\":1.0}"
}
```

## 2. Windows 11 + CUDA 环境

建议使用 Conda。你的机器是 RTX 4060 Laptop + i7-13700 + 16GB RAM，推荐先训练 3B，不建议一开始上 7B。

```powershell
conda create -n nlp-ft python=3.10 -y
conda activate nlp-ft
```

安装 PyTorch CUDA 版。CUDA 12.1 是比较稳的路线：

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

检查 GPU：

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

建议把 Windows 虚拟内存调到 32GB 以上。16GB 物理内存能跑，但下载模型、加载数据、训练同时进行时会比较紧。

## 3. 本地模型与实验路线

本工程有两种本地模型形态：

| 形态 | 目录/名称 | 用途 |
|---|---|---|
| 基座模型 | `models/hf/Qwen2.5-3B-Instruct` | Prompt baseline、Prompt optimization、Reflection baseline、QLoRA 基础模型 |
| 微调 adapter | `models/qwen25-3b-sentiment-qlora-final` | 与基座模型组合，得到微调后的情感分析模型 |

QLoRA 不会覆盖原始 3B 权重。推理时加载方式是：

```text
Qwen2.5-3B-Instruct 基座模型 + LoRA adapter = 微调后的情感分析模型
```

如果本地还没有 Hugging Face 格式模型，可下载到工程目录：

```powershell
hf download Qwen/Qwen2.5-3B-Instruct --local-dir models/hf/Qwen2.5-3B-Instruct --max-workers 4
```

国内网络可临时使用 HF 镜像：

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
hf download Qwen/Qwen2.5-3B-Instruct --local-dir models/hf/Qwen2.5-3B-Instruct --max-workers 4
```

Ollama 相关脚本仍保留作兼容，但不是当前推荐路线。

## 4. QLoRA 微调的具体流程

QLoRA 的实践流程不是“把模型重新训练一遍”，而是：

1. 下载基础模型 `Qwen/Qwen2.5-3B-Instruct`。
2. 用 4-bit NF4 量化方式加载基础模型，显著降低显存占用。
3. 冻结基础模型原始参数。
4. 在注意力层和 MLP 层上插入可训练的 LoRA 低秩矩阵。
5. 只训练 LoRA adapter 参数。
6. 保存 adapter，而不是保存完整 3B 模型。
7. 推理时加载基础模型 + adapter，得到微调后的情感分类模型。

本工程的默认 LoRA 配置：

| 参数 | 默认值 |
|---|---|
| base model | `Qwen/Qwen2.5-3B-Instruct` |
| quantization | 4-bit NF4 + double quant |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| dropout | 0.05 |
| learning rate | `2e-4` |
| epoch | 3 |
| cutoff length | 512 |
| batch size | 1 |
| gradient accumulation | 16 |
| optimizer | `paged_adamw_8bit` |

如果显存 OOM，按顺序降低：

1. `--grad-accum 8` 不会省显存太多，但会变快一些。
2. `--cutoff-len 256` 最有效。
3. `--lora-rank 8`。
4. 换 `Qwen/Qwen2.5-1.5B-Instruct`。

## 5. 运行步骤

所有命令都在本工程根目录执行。

```powershell
cd D:\自然语言处理\课设\sentiment-agent-qlora
```

### 5.1 准备数据

```powershell
python scripts/prepare_data.py
```

如果网络下载慢，可以先限制训练样本做通流程：

```powershell
python scripts/prepare_data.py --max-train-per-dataset 3000
```

输出目录：

- `data/processed/all/train_sft.jsonl`
- `data/processed/all/validation_sft.jsonl`
- `data/processed/all/test.jsonl`
- `data/llamafactory/dataset_info.json`

### 5.2 本地 HF Prompt Baseline / Prompt 优化评测

使用原始基座模型做不微调 prompt 对照：

```powershell
python scripts/evaluate_hf_prompts.py `
  --base-model models/hf/Qwen2.5-3B-Instruct `
  --limit 1000 `
  --out-dir results/hf_prompt_eval_base
```

脚本会依次评测：

- `p0_naive`：朴素 prompt。
- `p1_label_rules`：标签定义。
- `p2_json`：结构化 JSON 输出。
- `p3_few_shot`：few-shot。
- `p4_hidden_cot_json`：隐式 CoT，只输出 JSON。

单独测某个 prompt：

```powershell
python scripts/evaluate_hf_prompts.py `
  --base-model models/hf/Qwen2.5-3B-Instruct `
  --prompt p3_few_shot `
  --limit 1000 `
  --out-dir results/hf_prompt_eval_base_p3
```

输出：

- `results/hf_prompt_eval_base/summary.json`
- `results/hf_prompt_eval_base/*_metrics.json`
- `results/hf_prompt_eval_base/*_predictions.csv`

### 5.3 本地 HF Reflection Agent 评测

```powershell
python scripts/evaluate_hf_reflection.py `
  --base-model models/hf/Qwen2.5-3B-Instruct `
  --prompt p3_few_shot `
  --limit 1000 `
  --out-dir results/hf_reflection_eval_base
```

Reflection 只对低置信度或含“但是/不过/还行/再也不”等转折、弱情绪标记的样本触发。

### 5.4 QLoRA 微调

最小可运行命令：

正式训练命令：

```powershell
python scripts/train_qlora.py `
  --model-name models/hf/Qwen2.5-3B-Instruct `
  --output-dir models/qwen25-3b-sentiment-qlora-final `
  --run-name qwen25-3b-final `
  --resume-from-checkpoint none `
  --cutoff-len 384 `
  --batch-size 1 `
  --grad-accum 16 `
  --lora-rank 16 `
  --save-steps 100 `
  --logging-steps 10
```

快速冒烟测试：

```powershell
python scripts/train_qlora.py `
  --model-name models/hf/Qwen2.5-3B-Instruct `
  --output-dir models/qwen25-3b-sentiment-qlora-smoke `
  --max-train-samples 300 `
  --max-val-samples 100 `
  --save-steps 50 `
  --resume-from-checkpoint none
```

训练完成后 adapter 默认保存在：

```text
models/qwen25-3b-sentiment-qlora-final
```

完整训练日志保存在：

```text
results/train_logs/<run-name>
```

### 5.5 微调模型评测

```powershell
python scripts/evaluate_finetuned.py `
  --base-model models/hf/Qwen2.5-3B-Instruct `
  --adapter-path models/qwen25-3b-sentiment-qlora-final `
  --limit 1000 `
  --out-dir results/finetuned_eval_final
```

输出：

- `results/finetuned_eval_final/finetuned_metrics.json`
- `results/finetuned_eval_final/finetuned_predictions.csv`

### 5.6 微调后的 Prompt 优化评测

这一步仍然使用 prompt 模板，但后端换成“基座模型 + LoRA adapter”：

```powershell
python scripts/evaluate_hf_prompts.py `
  --base-model models/hf/Qwen2.5-3B-Instruct `
  --adapter-path models/qwen25-3b-sentiment-qlora-final `
  --limit 1000 `
  --out-dir results/hf_prompt_eval_finetuned
```

用途：观察微调后的模型在不同 prompt 下是否更稳定，是否减少格式错误。

### 5.7 微调后的 Reflection Agent 评测

```powershell
python scripts/evaluate_hf_reflection.py `
  --base-model models/hf/Qwen2.5-3B-Instruct `
  --adapter-path models/qwen25-3b-sentiment-qlora-final `
  --prompt p3_few_shot `
  --limit 1000 `
  --out-dir results/hf_reflection_eval_finetuned
```

用途：比较微调后是否还需要 Reflection，以及 Reflection 是否会修正或反而扰动已微调模型的判断。

画混淆矩阵：

```powershell
python scripts/plot_results.py --metrics results/finetuned_eval_final/finetuned_metrics.json --output results/finetuned_eval_final/confusion_matrix.png
```

### 5.8 Gradio 演示

微调 SFT 模型版本：

```powershell
python app.py `
  --backend hf `
  --base-model models/hf/Qwen2.5-3B-Instruct `
  --adapter-path models/qwen25-3b-sentiment-qlora-final
```

HF prompt/reflection 版本：

```powershell
python app.py `
  --backend hf `
  --hf-mode prompt `
  --base-model models/hf/Qwen2.5-3B-Instruct `
  --adapter-path models/qwen25-3b-sentiment-qlora-final `
  --prompt p3_few_shot `
  --reflection
```

浏览器打开：

```text
http://127.0.0.1:7860
```

## 6. LLaMA-Factory 可选训练流程

如果你更想用 LLaMA-Factory：

```powershell
pip install llamafactory
python scripts/prepare_data.py
llamafactory-cli train configs/llamafactory_qwen25_3b_qlora.yaml
```

这条路线的好处是训练日志、loss 图、参数管理更完整。课程报告里可以展示 `configs/llamafactory_qwen25_3b_qlora.yaml`。

## 7. Prompt、CoT 与 Reflection 实验结论写法

建议你的报告不要声称 CoT 一定显著提升。更稳的写法是：

- 情感分析大多数样本属于浅层语义分类，显式 CoT 对准确率提升有限。
- 显式输出推理链会增加输出长度和 JSON 解析失败风险。
- “内部分析但只输出 JSON”的 hidden-CoT prompt 对转折、混合情绪样本可能有帮助。
- Reflection 更适合低置信度样本复核和错误样本分析，而不是全量启用。

本工程对应实验：

- `p0_naive`：朴素 prompt。
- `p1_label_rules`：标签定义。
- `p2_json`：结构化输出。
- `p3_few_shot`：few-shot。
- `p4_hidden_cot_json`：隐式 CoT。
- `scripts/evaluate_hf_prompts.py`：本地 HF Prompt baseline / Prompt optimization。
- `scripts/evaluate_hf_reflection.py`：本地 HF 低置信度 Reflection Agent。

## 8. 报告中的预期结果表

最终建议报告里放这个表，然后填入你跑出来的真实数值：

| 方法 | Accuracy | Macro-F1 | 说明 |
|---|---:|---:|---|
| Zero-shot prompt | 待实验 | 待实验 | HF Qwen2.5-3B-Instruct, `p0_naive` |
| Few-shot prompt | 待实验 | 待实验 | HF Qwen2.5-3B-Instruct, `p3_few_shot` |
| Hidden-CoT prompt | 待实验 | 待实验 | HF Qwen2.5-3B-Instruct, `p4_hidden_cot_json` |
| Reflection Agent | 待实验 | 待实验 | HF Qwen2.5-3B-Instruct + Reflection |
| QLoRA 微调 | 0.9380 | 0.9380 | Qwen2.5-3B-Instruct + LoRA adapter, 1000 条测试样本 |
| 微调后 Prompt 优化 | 待实验 | 待实验 | 基座模型 + LoRA adapter + prompt templates |
| 微调后 Reflection Agent | 待实验 | 待实验 | 基座模型 + LoRA adapter + Reflection |

## 9. 常见问题

### bitsandbytes 报错

优先确认 PyTorch CUDA 可用。Windows 原生如果 bitsandbytes 问题较多，建议用 WSL2 Ubuntu 22.04 跑训练；Windows 原生仍可保留 Gradio 展示。

### 显存不足

先试：

```powershell
python scripts/train_qlora.py --cutoff-len 256 --lora-rank 8 --grad-accum 16
```

### Hugging Face 下载慢

可设置镜像或提前下载模型。课程实验中，先用 `--max-train-per-dataset 3000` 跑通完整流程更重要。

## 10. 参考来源

- ChnSentiCorp: https://huggingface.co/datasets/seamew/ChnSentiCorp
- waimai_10k: https://huggingface.co/datasets/dirtycomputer/waimai_10k
- Qwen2.5-3B-Instruct: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
- QLoRA paper: https://arxiv.org/abs/2305.14314
- PEFT LoRA docs: https://huggingface.co/docs/peft
- bitsandbytes docs: https://huggingface.co/docs/bitsandbytes
- LLaMA-Factory Qwen docs: https://qwen.readthedocs.io/en/v3.0/training/llama_factory.html

