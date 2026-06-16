# 基于 Qwen2.5 的中文评论情感分析系统：Prompt/Reflection 优化与 LoRA 微调实验报告 v7

## 摘要

本课程设计面向中文评论情感极性识别任务，完成了“本地 3B 验证 + 云端 14B 放大”的完整大模型应用实验。系统以 Qwen2.5-Instruct 系列为基础模型，使用 ChnSentiCorp、waimai_10k 与 online_shopping_10_cats 等公开中文评论数据构建二分类数据集，并围绕 Prompt Engineering、Reflection 复核、QLoRA/LoRA 参数高效微调、模型规模对比和云端吞吐量配置选择展开评测。实验结果显示，本地 Qwen2.5-3B-Instruct 经 QLoRA 微调后在 3000 条测试集上达到 94.63% accuracy；云端 Qwen2.5-14B-Instruct 在 8677 条全量测试集上，基座 direct baseline 经离线标准化解析后达到 90.05% accuracy，LoRA 微调后达到 96.20% accuracy 和 96.19% macro-F1。Prompt 设计中，JSON 结构化输出与隐藏式推理提示最稳定；Reflection 能修正部分非法标签和复杂转折样本，但在微调后可能出现过度修正，因此更适合作为条件触发模块。完整模型权重、LoRA adapter、运行配置、日志、metrics 与预测结果已上传至 OSS，关键结果已同步到本地项目目录。

## 第一章 绪论

### 1.1 任务背景

情感分析是自然语言处理中的典型文本分类任务，广泛应用于电商评论治理、酒店服务质量监测、外卖体验分析和用户反馈聚合。传统方法通常依赖人工特征、词袋模型、SVM 或浅层神经网络；预训练语言模型通过大规模语料学习上下文表示，显著提升了分类任务性能 [1], [2]。近年来，大语言模型和指令微调使情感分类可以被表述为“自然语言任务说明 + 结构化标签输出”的生成式分类问题 [3], [4]。

生成式分类具有部署灵活、迁移方便的优点，但在工程上也带来新的挑战：模型是否严格遵守输出格式，是否能够按整体语义而不是局部情绪词判断，是否能处理中文评论中的转折、讽刺、弱正面和局部负面。中文评论经常出现“整体满意但包含局部缺点”或“语气缓和但本质差评”的表达，这使其非常适合检验 prompt、reflection 与 LoRA 微调的实际价值。

### 1.2 任务定义

本实验输入为一条中文评论，输出为二分类情感标签：

```text
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。
```

在 JSON prompt 与 reflection 实验中，输出进一步规范为：

```json
{"label":"positive或negative","confidence":0到1之间的小数}
```

本项目不引入中性类别，也不做方面级情感分析。所有样本均按整体情感极性归入正类或负类。评测指标包括 accuracy、macro-F1、weighted-F1、非法输出率，以及 reflection 的触发次数、标签更改次数、纠正次数和误修正次数。Accuracy 衡量总体正确率，macro-F1 对正负两类等权平均，适合观察类别相对均衡时的泛化性能 [5]。

### 1.3 技术路线

本课程设计采用“本地低成本验证，云端大模型放大”的路线。本地 Qwen2.5-3B-Instruct 用于 prompt、reflection、QLoRA 微调和 3000 条测试集评测；云端 Qwen2.5-14B-Instruct 用于更大模型规模和 8677 条全量测试集评测。该设计可以先在本地确定稳定任务协议，再将成熟流程迁移到云端 14B，降低云端试错成本。

系统优化分为三层。第一层是 Prompt Engineering，通过标签定义、JSON 输出约束和隐藏式推理提示控制模型输出。第二层是 Reflection，通过二次复核处理低置信度、非法标签和复杂转折样本。第三层是 QLoRA/LoRA 微调，在冻结基座模型主体参数的基础上训练少量 adapter 参数，使任务格式和标签边界固化到模型行为中 [6], [7]。

## 第二章 数据集、模型与云端配置选择

### 2.1 数据集构成

实验使用三个公开中文评论来源：ChnSentiCorp、waimai_10k 与 online_shopping_10_cats。数据统一转换为 positive/negative 二分类格式，并生成普通评测文件与 SFT 指令微调文件。图 v7-7 展示了本地 3000 条测试集和云端 8677 条测试集的数据来源构成。

![v7 fig07: dataset composition](figures/v7_fig07_dataset_composition.svg)

图 v7-7. 本地 3000 条与云端 8677 条评测集的数据来源构成。

本地 3000 条测试集包含 online_shopping_10_cats 2174 条、ChnSentiCorp 413 条、waimai_10k 413 条；云端 8677 条全量测试集包含 online_shopping_10_cats 6278 条、ChnSentiCorp 1200 条、waimai_10k 1199 条。该构成覆盖电商、酒店和外卖三个场景，能够检验模型跨领域泛化能力。

### 2.2 模型与环境

本地实验使用 Qwen2.5-3B-Instruct，采用 4bit NF4 double quant 的 QLoRA 微调。云端实验使用 Qwen2.5-14B-Instruct，在华为云 Tesla V100-PCIE-32GB 上以 4bit 加载并进行 LoRA 微调。选择 Qwen2.5 系列的原因是其中文能力较强，且兼容 HuggingFace Transformers、PEFT、bitsandbytes 等主流工具链，便于实现课程设计要求中的部署、推理、微调和评测 [8], [9]。

云端环境记录为 PyTorch 1.12.1+cu113、Transformers 4.37.2、datasets 2.18.0、PEFT 0.7.1、scikit-learn 1.4.2。GPU 为 Tesla V100-PCIE-32GB。14B 模型采用 4bit 加载，是为了在单卡 V100 上同时满足显存、吞吐量和稳定性的要求。

### 2.3 推理与微调 Config 选择过程

在正式运行 14B 全量实验前，先进行云端灰度测试。灰度测试的目标不是追求单次样本最小延迟，而是在显存不溢出的前提下选择吞吐量较高、稳定性较好的 batch 与长度参数。具体过程如下。

推理配置方面，候选配置围绕 `batch_size`、`max_new_tokens` 和 `max_length` 展开测试。由于情感分类输出只需要短标签或短 JSON，因此 `max_new_tokens` 设置为 16；输入长度需要覆盖多数中文评论，同时避免过长上下文降低吞吐量，因此最终选择 `max_length=768`。灰度测试中，14B 4bit 推理在 `batch_size=16` 时可稳定运行，256 行测试约 58.6 秒，吞吐量约 4.37 rows/s，峰值 reserved 显存约 24186MB，距离 V100 32GB 上限仍有余量。因此最终推理 config 为：

```yaml
inference:
  batch_size: 16
  max_new_tokens: 16
  max_length: 768
  do_sample: false
  quantization: 4bit
```

微调配置方面，候选配置重点测试 `batch_size`、`cutoff_len`、显存峰值和单位时间样本吞吐量。训练时需要保留反向传播显存，因此 batch 不能照搬推理阶段。灰度结果显示，`batch_size=12`、`cutoff_len=384` 在 14B 4bit + LoRA + fp16 + gradient checkpointing 下可稳定训练，峰值 reserved 显存约 26064MB，兼顾吞吐量和安全余量。最终训练 config 为：

```yaml
training:
  method: LoRA
  batch_size: 12
  gradient_accumulation_steps: 1
  cutoff_len: 384
  lora_rank: 16
  lora_alpha: 32
  lora_dropout: 0.05
  learning_rate: 0.0002
  fp16: true
  gradient_checkpointing: true
  optim: adamw_torch
```

该过程体现了大模型工程中的基本原则：先用小批量灰度测试确定显存边界和吞吐量，再运行全量训练与评测，避免直接在全量任务上因 OOM 或低效参数造成资源浪费。

## 第三章 Prompt 与 Reflection 设计

### 3.1 固定样本

为了展示不同 prompt 的实际包装效果，本节固定使用同一条评论：

```text
味道不错，份量很足，建议都点小份。红薯超好吃就是太烂了容易碎
```

该样本真实标签为 `positive`。文本同时包含“味道不错”“份量很足”“超好吃”等正面信号，以及“太烂了容易碎”的局部负面描述。该样本能检验模型是否按整体满意度判断，而不是被局部缺点过度影响。

### 3.2 五类 Prompt 包装

`p0_naive` 是最小任务说明：

```text
判断下面评论是正面还是负面，只输出 positive 或 negative。

评论：味道不错，份量很足，建议都点小份。红薯超好吃就是太烂了容易碎
答案：
```

`p1_label_rules` 增加标签边界：

```text
你是中文情感分析分类器。请判断评论情感，只能输出 positive 或 negative。

标签定义：
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。

评论：味道不错，份量很足，建议都点小份。红薯超好吃就是太烂了容易碎
答案：
```

`p2_json` 进一步约束结构化输出：

```text
你是中文评论情感分析系统。请根据评论整体语义判断情感倾向。
只输出合法 JSON，不要输出其他文字。

标签定义：
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。

评论：味道不错，份量很足，建议都点小份。红薯超好吃就是太烂了容易碎

输出格式：
{"label":"positive或negative","confidence":0到1之间的小数}
```

`p3_few_shot` 使用少样本示范：

```text
你是中文情感分析分类器。只输出合法 JSON。

示例1：
评论：房间干净，服务热情，体验很好。
输出：{"label":"positive","confidence":0.95}

示例2：
评论：等了很久才送到，饭菜都凉了。
输出：{"label":"negative","confidence":0.93}

示例3：
评论：虽然价格便宜，但是隔音太差，晚上根本睡不好。
输出：{"label":"negative","confidence":0.91}

现在判断：
评论：味道不错，份量很足，建议都点小份。红薯超好吃就是太烂了容易碎
输出：
```

`p4_hidden_cot_json` 要求内部判断但不输出过程：

```text
请先在内部判断评论中表达的满意或不满意信号，特别注意转折、讽刺和局部夸赞。
不要输出分析过程，只输出最终合法 JSON。

标签定义：
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。

评论：味道不错，份量很足，建议都点小份。红薯超好吃就是太烂了容易碎

输出：
{"label":"positive或negative","confidence":0到1之间的小数}
```

这五类 prompt 分别对应从“最小指令”到“标签边界”“结构化输出”“示例诱导”“隐藏式推理关注点”的逐步增强。少样本提示参考了大语言模型 few-shot 能力 [3]，隐藏式推理提示则借鉴了 chain-of-thought 对复杂判断的启发 [10]，但为了工程可解析性不输出推理过程。

### 3.3 Reflection 包装

Reflection 的输入是评论和初始分类结果。若初始输出为：

```json
{"label":"mixed","confidence":0.87}
```

则复核 prompt 为：

```text
你是情感分类复核器。下面是一个初始分类结果。
请检查是否被转折、讽刺、局部正面描述或局部负面描述误导。
只输出修正后的合法 JSON，不要输出分析过程。

标签定义：
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。

评论：味道不错，份量很足，建议都点小份。红薯超好吃就是太烂了容易碎
初始结果：{"label":"mixed","confidence":0.87}

输出：
{"label":"positive或negative","confidence":0到1之间的小数}
```

复核后输出为：

```json
{"label":"positive","confidence":0.75}
```

该例说明 reflection 的合理用途之一是将非法标签或中间标签投影回合法二分类空间，并根据整体满意度修正模型输出。

## 第四章 本地 3000 条实验

本地 3B 实验承担了完整的低成本验证作用：验证 prompt 设计，评估 reflection 机制，完成 QLoRA 微调，并为云端 14B 实验提供一致的评测协议。

![v7 fig03: local 3000 progress](figures/v7_fig03_local3000_progress.svg)

图 v7-3. 本地 3B 在 3000 条测试集上的实验链路。底部白色标签表示相对上一阶段的 accuracy 变化。

本地 3B 直接基座推理 accuracy 为 91.47%；加入最佳 prompt 后达到 92.70%；基座 reflection 达到 93.10%。QLoRA 微调后，直接推理达到 94.63%，最佳 prompt 达到 94.67%。该结果说明本地实验不只是云端实验的准备步骤，而是已经形成“基座 -> prompt -> reflection -> QLoRA -> 再评测”的完整工作量链路。

从趋势看，prompt 对基座模型更重要，而微调后不同 prompt 间差距缩小。这符合 LoRA 的预期作用：通过低秩 adapter 学习任务特定方向，将标签边界和输出协议写入少量参数，从而降低推理时对长 prompt 的依赖 [6]。

## 第五章 云端 8677 条实验

云端 14B 实验在 8677 条全量测试集上运行。图 v7-1 同时展示 direct baseline、普通 prompt baseline 和结构化 JSON prompt baseline，用于观察不同输入包装方式下的基座模型表现。

![v7 fig01: protocol-aware baseline](figures/v7_fig01_protocol_baseline.svg)

图 v7-1. 14B direct baseline 与 prompt-based baseline 的对比。

14B 基座 direct inference 的原始输出已完整保存。为统一不同模型可能使用的 JSON 字段名和中文情感表达，本实验对保存的 raw 输出进行离线标准化解析，并将该结果作为 14B direct baseline。离线标准化解析后，14B 基座 direct baseline accuracy 为 90.05%、macro-F1 为 89.92%；其中 8088 条样本可直接映射为二分类标签，可解析样本 accuracy 为 94.76%。同一模型在 p2_json prompt 下达到 92.90%，与本地 3B p2_json 的 92.70% 处于同一量级。

![v7 fig04: cloud 8677 progress](figures/v7_fig04_cloud8677_progress.svg)

图 v7-4. 云端 14B 在 8677 条全量测试集上的实验链路。底部白色标签表示相对上一阶段的 accuracy 变化。

LoRA 微调后，14B 直接推理达到 96.20%，最佳 prompt 为 96.13%。微调后直接推理略高于复杂 prompt，说明模型已将任务格式和标签边界内化到 adapter 中，复杂 prompt 的边际收益下降。

![v7 fig02: prompt heatmap](figures/v7_fig02_prompt_heatmap.svg)

图 v7-2. Prompt 模板准确率热力图。

热力图显示，基座阶段 prompt 差异明显，p2_json 与 p4_hidden_cot_json 更稳健，p3_few_shot 在跨领域评论中表现较弱。微调后，3B 和 14B 的不同 prompt 结果均明显收敛，说明参数高效微调降低了模型对 prompt 表述差异的敏感性。

从不同 prompt 的作用机制看，p0_naive 虽然最简洁，但只给出任务目标，缺少标签语义和输出结构约束，因此适合作为下限基线。p1_label_rules 将 positive 与 negative 的判定边界显式写入提示词，能够减少模型被局部情绪词误导的概率，但仍然只输出裸标签，不利于后续置信度分析。p2_json 在 p1 的基础上加入合法 JSON 约束，使输出更容易被程序解析，也是基座模型阶段表现最稳定的方案之一。p3_few_shot 引入少样本示例，理论上可以帮助模型模仿分类过程 [3]，但本实验跨电商、酒店、外卖多个领域，少量示例反而可能带来场景偏置，因此在两个基座模型上均弱于 p2_json。p4_hidden_cot_json 要求模型内部关注转折、讽刺和局部评价，但不输出推理过程，兼顾了复杂语义判断和工程可解析性；微调后该 prompt 与直接 SFT 推理性能非常接近，说明它适合作为高可靠推理模板。

## 第六章 Reflection 机制分析

Reflection 并不是无条件增益模块。图 v7-5 汇总了 14B 全量实验中 reflection 的触发、改标签、纠正和误修正情况。

![v7 fig05: reflection accounting](figures/v7_fig05_reflection_accounting.svg)

图 v7-5. 14B 全量评测中的 reflection 账本。

14B 基座阶段，reflection 触发 2785 次，改标签 910 次，其中修正 582 条，误修正 36 条。此时 reflection 有明显价值，因为基座模型仍会输出 `mixed`、`neutral` 等非法或中间标签，也会被局部评价误导。14B LoRA 微调后，reflection 触发 2426 次，但只修正 39 条，同时误修正 58 条。该结果说明，微调后的初始分类器已经较强，强制复核反而可能导致过度怀疑和误改。

一个成功复核样例如下：

```text
评论：还可以，比预计时间晚了一小时到，不过还好
真实标签：negative
初始输出：{"label":"positive","confidence":0.8}
Reflection 后：{"label":"negative","confidence":1.0}
```

该评论表面有“还可以”“还好”，但核心事实是“晚了一小时”。Reflection prompt 明确要求检查局部正面描述是否掩盖整体负面体验，因此能完成修正。

一个误修正样例如下：

```text
评论：凉面送来的时候有些软～但还是很好吃
真实标签：positive
初始输出：{"label":"positive","confidence":0.9}
Reflection 后：{"label":"negative","confidence":1.0}
```

该评论整体结论是“还是很好吃”，局部缺点是“有些软”。初始模型判断正确，但 reflection 过度放大局部负面，导致误改。因此，更合理的工程策略是条件触发：仅在输出非法、置信度较低、或文本包含明显转折风险时调用 reflection，而不是对全部样本默认启用。

## 第七章 微调效果与错误分布

### 7.1 混淆矩阵

![v7 fig06: confusion matrices](figures/v7_fig06_confusion_side_by_side.svg)

图 v7-6. 3B 与 14B 微调后的混淆矩阵。

本地 3B 在 3000 条测试集中，负类 1578 条中正确 1499 条，正类 1422 条中正确 1340 条。云端 14B 在 8677 条测试集中，负类 4533 条中正确 4387 条，正类 4144 条中正确 3960 条。两者错误模式相似：正类中包含明显局部缺点时容易被误判为负类，负类中含有“还可以”“味道可以”等弱正面表达时容易被误判为正类。

### 7.2 参数效率

![v7 fig08: LoRA efficiency](figures/v7_fig08_lora_efficiency_bubble.svg)

图 v7-8. QLoRA/LoRA 训练效率概览。

3B QLoRA 可训练参数约 29.93M，占总参数 0.9607%；14B LoRA 可训练参数约 68.81M，占总参数 0.4637%。14B 训练 1 epoch，耗时约 8.39 小时，train_loss 为 0.0170；3B 训练 3 epoch，耗时约 8.75 小时，train_loss 为 0.0176。尽管可训练参数比例低于 1%，14B LoRA 最终 accuracy 达到 96.20%。这说明本任务主要需要学习情感标签边界、输出格式和领域分布，而不需要全参数更新。

LoRA 的低秩适配思想能够显著降低训练成本 [6]；QLoRA 进一步通过量化基座权重降低显存占用 [7]。本项目在 3B 与 14B 两个规模上都验证了该路线的可行性。

## 第八章 系统实现与可复现性

### 8.1 系统实现结构

系统由五个模块组成：数据处理、prompt 推理、reflection 复核、LoRA/QLoRA 训练、实验管理与归档。数据处理模块将公开评论数据统一为二分类 JSONL；prompt 模块维护五套模板并记录不同包装方式的评测结果；reflection 模块根据初始输出进行二次复核；训练模块使用 PEFT 注入 LoRA adapter；实验管理模块统一保存配置、环境、日志、metrics、预测 CSV 和上传 manifest。该实现方式使实验链路从数据生成、模型训练、推理评测到结果归档均可追踪。

### 8.2 OSS 中的实际运行产物保存

14B 完整权重、LoRA adapter、run 配置、日志、metrics、预测文件和 manifest 已上传至：

```text
nlp-course-design/qwen25-14b-sentiment/cloud-14b4bit-full-20260529-1935/
```

该 OSS 目录承担“完整实验产物归档”的作用，主要用于保存云端运行后体积较大、但对审阅核验有价值的文件。其内容包括 14B base model 文件、LoRA adapter、训练配置、推理配置、训练日志、评测日志、metrics、预测 CSV、Prompt/Reflection 结果以及上传清单。通过该归档，可以核验云端 14B 实验并非只保留最终表格，而是保留了可追溯的运行证据。

本地同步目录为：

```text
cloud_finetune/full_runs/cloud-14b4bit-full-20260529-1935-final/
```

该本地目录保存了从 OSS 同步回项目目录的最终实验产物，便于报告撰写、离线指标复核和图表生成。其中 14B baseline 的原始输出与离线标准化解析结果分别保存在 `base_full_infer/` 与 `base_full_infer_reparsed/`，LoRA 微调后的全量推理结果保存在 `finetuned_full_infer/`，Prompt/Reflection 补充实验结果保存在对应的 `base_prompt_eval_full8677/`、`base_reflection_eval_full8677/`、`finetuned_prompt_eval_full8677/` 和 `finetuned_reflection_eval_full8677/` 目录中。

### 8.3 GitHub 仓库复现概要

为了使审阅者不依赖个人本地路径或私有云服务器，项目同时整理为 GitHub 复现仓库：

```text
https://github.com/peckerclaw/NLP-curriculum-design.git
```

GitHub 仓库主要保存可公开复现的代码、配置、文档、报告图表、离线解析脚本和关键 metrics 摘要。审阅者可从该仓库获取数据处理脚本、3B 本地实验脚本、14B 云端实验脚本、Prompt/Reflection 评测脚本、LoRA/QLoRA 配置、v7 实验报告以及 v3 技术复现文档。考虑到 14B 基座模型权重体积较大且应遵循原模型发布协议，GitHub 仓库不重复提交完整 base model；复现时从官方模型源下载基座模型，并结合仓库中的脚本、配置和已发布 adapter/结果产物进行核验。

### 8.4 图表与文档版本化

v7 图表脚本为：

```text
scripts/build_v7_figures.py
```

所有 v7 图像均以 `v7_fig` 前缀保存于：

```text
sentiment-agent-qlora/docs/figures/
```

## 第九章 总结与展望

本课程设计完成了本地 3B 与云端 14B 两条实验线，覆盖 prompt、reflection、QLoRA/LoRA 微调、全量评测、结果上传和文档复现。主要结论如下。

第一，本地 3000 条实验构成完整验证链路。3B QLoRA 从直接基座 91.47% 提升到 94.63%，验证了本地方案有效性。

第二，云端 14B 放大实验进一步提升性能。14B LoRA 在 8677 条全量测试集上达到 96.20% accuracy 与 96.19% macro-F1。

第三，Prompt Engineering 对基座模型至关重要。JSON 结构化输出和隐藏式推理提示更稳定；few-shot 在跨领域评论场景下可能因示例覆盖不足而下降。

第四，Reflection 应条件触发。它能修正非法标签和复杂转折样本，但微调后可能过度修正，不适合全量默认启用。

第五，云端实验的推理与训练配置通过灰度测试确定，保证了吞吐量、显存安全和稳定性之间的平衡。

后续工作可从四方面继续改进：加入中性或方面级情感标签；基于错误样本进行主动学习；对 confidence 做校准评估；比较 Qwen、DeepSeek、Llama 等不同模型家族在中文评论情感任务上的鲁棒性。

## 参考文献

[1] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,” NAACL, 2019.

[2] A. Vaswani et al., “Attention Is All You Need,” NeurIPS, 2017.

[3] T. B. Brown et al., “Language Models are Few-Shot Learners,” NeurIPS, 2020.

[4] J. Wei et al., “Finetuned Language Models are Zero-Shot Learners,” ICLR, 2022.

[5] B. Liu, Sentiment Analysis and Opinion Mining. Morgan & Claypool Publishers, 2012.

[6] E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” ICLR, 2022.

[7] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs,” NeurIPS, 2023.

[8] A. Yang et al., “Qwen2.5 Technical Report,” arXiv, 2024.

[9] HuggingFace, “PEFT: Parameter-Efficient Fine-Tuning,” https://github.com/huggingface/peft.

[10] J. Wei et al., “Chain-of-Thought Prompting Elicits Reasoning in Large Language Models,” NeurIPS, 2022.

[11] L. Ouyang et al., “Training Language Models to Follow Instructions with Human Feedback,” NeurIPS, 2022.

[12] T. Dettmers, M. Lewis, Y. Belkada, and L. Zettlemoyer, “LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale,” NeurIPS, 2022.

[13] X. Zhang, J. Zhao, and Y. LeCun, “Character-level Convolutional Networks for Text Classification,” NeurIPS, 2015.

[14] DataWhale, “动手学 Ollama,” https://datawhalechina.github.io/handy-ollama/.

## 附录 A：关键结果摘要

本地 3B / 3000 条：基座直接推理 91.47%，最佳基座 prompt 92.70%，基座 reflection 93.10%，QLoRA 直接推理 94.63%，QLoRA 最佳 prompt 94.67%。

云端 14B / 8677 条：基座 direct baseline 离线标准化解析 90.05%，基座 p2_json 92.90%，基座 reflection 91.90%，LoRA 直接推理 96.20%，LoRA 最佳 prompt 96.13%。

## 附录 B：主要文件路径

```text
sentiment-agent-qlora/docs/实验报告-14B云端QLoRA与Prompt-Reflection高分版-v7.md
sentiment-agent-qlora/docs/figures/v7_fig01_protocol_baseline.svg
sentiment-agent-qlora/docs/figures/v7_fig02_prompt_heatmap.svg
sentiment-agent-qlora/docs/figures/v7_fig03_local3000_progress.svg
sentiment-agent-qlora/docs/figures/v7_fig04_cloud8677_progress.svg
sentiment-agent-qlora/docs/figures/v7_fig05_reflection_accounting.svg
sentiment-agent-qlora/docs/figures/v7_fig06_confusion_side_by_side.svg
sentiment-agent-qlora/docs/figures/v7_fig07_dataset_composition.svg
sentiment-agent-qlora/docs/figures/v7_fig08_lora_efficiency_bubble.svg
scripts/build_v7_figures.py
```





