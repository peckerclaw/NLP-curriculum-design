"""Prompt templates used by the prompt-optimization experiments."""

SYSTEM_PROMPT = "你是一个严谨的中文情感分析分类器。"

PROMPTS = {
    "p0_naive": """判断下面评论是正面还是负面，只输出 positive 或 negative。

评论：{text}
答案：""",
    "p1_label_rules": """你是中文情感分析分类器。请判断评论情感，只能输出 positive 或 negative。

标签定义：
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。

评论：{text}
答案：""",
    "p2_json": """你是中文评论情感分析系统。请根据评论整体语义判断情感倾向。
只输出合法 JSON，不要输出其他文字。

标签定义：
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。

评论：{text}

输出格式：
{{"label":"positive或negative","confidence":0到1之间的小数}}""",
    "p3_few_shot": """你是中文情感分析分类器。只输出合法 JSON。

示例1：
评论：房间干净，服务热情，体验很好。
输出：{{"label":"positive","confidence":0.95}}

示例2：
评论：等了很久才送到，饭菜都凉了。
输出：{{"label":"negative","confidence":0.93}}

示例3：
评论：虽然价格便宜，但是隔音太差，晚上根本睡不好。
输出：{{"label":"negative","confidence":0.91}}

现在判断：
评论：{text}
输出：""",
    "p4_hidden_cot_json": """请先在内部判断评论中表达的满意或不满意信号，特别注意转折、讽刺和局部夸赞。
不要输出分析过程，只输出最终合法 JSON。

标签定义：
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。

评论：{text}

输出：
{{"label":"positive或negative","confidence":0到1之间的小数}}""",
}

REFLECTION_PROMPT = """你是情感分类复核器。下面是一个初始分类结果。
请检查是否被转折、讽刺、局部正面描述或局部负面描述误导。
只输出修正后的合法 JSON，不要输出分析过程。

标签定义：
positive：整体满意、推荐、夸赞、正向体验。
negative：整体不满、抱怨、差评、负向体验。

评论：{text}
初始结果：{initial_result}

输出：
{{"label":"positive或negative","confidence":0到1之间的小数}}"""


def build_prompt(name: str, text: str) -> str:
    """Render a prompt by name."""
    if name not in PROMPTS:
        raise KeyError(f"Unknown prompt template: {name}")
    return PROMPTS[name].format(text=text)


def build_sft_prompt(text: str) -> str:
    """Instruction used for supervised fine-tuning data."""
    return f"判断下面中文评论的情感倾向，只输出JSON。\n\n评论：{text}"

