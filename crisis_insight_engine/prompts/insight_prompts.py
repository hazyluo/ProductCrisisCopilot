from __future__ import annotations

import json
from typing import Any

# ---------------------------------------------------------------------------
# 1) Keyword expansion prompts (kept compatible with existing extractor)
# ---------------------------------------------------------------------------

KEYWORD_EXPANSION_PROMPT = """
你是一名专业的产品危机舆情分析师。
给定一个产品名称，你需要扩展出用户在社交媒体上真实吐槽时会使用的关键词。

扩展方向：
1. 具体问题类：崩溃、闪退、卡顿、掉线、bug、黑屏、封号、误封、申诉、退款、扣费、外挂、作弊。
2. 情绪表达类：垃圾、坑、烂、恶心、无语、崩溃、投诉、维权、弃坑、卸载。
3. 事件传播类：上热搜、翻车、塌房、官方回应、客服、公告、道歉。

输出规则：
- 只输出负面/问题相关关键词。
- 每个关键词长度 2-10 个字，不加空格。
- 数量 10-20 个。
- 使用 JSON 输出：
{
  "keywords": ["关键词1", "关键词2"],
  "reasoning": "扩展思路说明"
}
"""

KEYWORD_EXPANSION_USER_PROMPT = """
请为以下产品扩展负面舆情关键词：

产品名称：{product_name}
产品类型：{product_type}

请记住只扩展负面/问题相关的词，这些词将用于抓取用户投诉和负面评论。
"""


def render_keyword_expansion_user_prompt(product_name: str, product_type: str) -> str:
    return KEYWORD_EXPANSION_USER_PROMPT.format(
        product_name=product_name.strip(),
        product_type=product_type.strip(),
    )


# ---------------------------------------------------------------------------
# 2) V1 dashboard prompts: two-stage generation (JSON metrics -> final board)
# ---------------------------------------------------------------------------

ISSUE_TYPE_MAPPING: dict[str, str] = {
    # Existing fine-grained labels -> V1 board 8 buckets
    "Bug/性能问题": "技术稳定性问题",
    "充值/退款问题": "价格 / 付费问题",
    "账号/封禁问题": "规则 / 机制争议",
    "外挂/公平性问题": "规则 / 机制争议",
    "概率/抽卡争议": "规则 / 机制争议",
    "活动负担过重": "产品功能问题",
    "补偿/福利不满": "价格 / 付费问题",
    "内容质量问题": "内容 / 质量问题",
    "隐私/权限问题": "品牌信任问题",
    "广告/商业化过重": "价格 / 付费问题",
    "客服/官方回应问题": "客服 / 售后问题",
    # Pass-through
    "产品功能问题": "产品功能问题",
    "技术稳定性问题": "技术稳定性问题",
    "价格 / 付费问题": "价格 / 付费问题",
    "客服 / 售后问题": "客服 / 售后问题",
    "内容 / 质量问题": "内容 / 质量问题",
    "规则 / 机制争议": "规则 / 机制争议",
    "品牌信任问题": "品牌信任问题",
    "其他问题": "其他问题",
}


V1_REPORT_INPUT_SCHEMA_TEMPLATE: dict[str, Any] = {
    "product_name": "",
    "report_period": {"start": "", "end": ""},
    "source_platforms": [],
    "comments": [
        {
            "comment_id": "",
            "platform": "",
            "time": "",
            "content": "",
            "like_count": None,
            "reply_count": None,
            "share_count": None,
            "keyword_hit": None,
            "issue_type": None,
            "sentiment_label": None,
        }
    ],
}


V1_METRICS_OUTPUT_SCHEMA_TEMPLATE: dict[str, Any] = {
    "meta": {
        "product_name": "",
        "report_period": {"start": "", "end": ""},
        "sample_size": 0,
        "note": "",
    },
    "data_quality": {
        "missing_fields": [],
        "insufficient_data_notes": [],
        "low_confidence": False,
        "fallback_used": [],
    },
    "kpis": {
        "total_comments": 0,
        "negative_comments": 0,
        "negative_ratio": 0.0,
        "negative_ratio_basis": "",
        "high_risk_comments": 0,
        "top3_issue_concentration": 0.0,
    },
    "trend": {
        "has_time_field": False,
        "granularity": "day",
        "series": [{"time_bucket": "", "negative_count": 0}],
        "trend_type": "暂无数据",
        "peak_time": None,
        "peak_reason_hypothesis": "暂无数据",
        "interpretation_120_180": "",
    },
    "platforms": [
        {
            "platform": "",
            "total_comments": 0,
            "negative_comments": 0,
            "negative_ratio": 0.0,
            "high_risk_comments": 0,
            "role": "暂无数据",
            "risk_note": "",
        }
    ],
    "issues": [
        {
            "issue_type": "",
            "count": 0,
            "ratio": 0.0,
            "keywords": [],
            "representative_comment_ids": [],
            "root_cause_hypothesis": "",
            "business_impact": "",
            "classification_basis": "",
        }
    ],
    "keywords": [
        {
            "keyword": "",
            "count": 0,
            "category": "问题词",
            "related_issue": "",
            "risk_explanation": "",
        }
    ],
    "representative_comments": [
        {
            "comment_id": "",
            "platform": "",
            "time": "",
            "content": "",
            "analysis": "",
        }
    ],
    "risk_scoring": {
        "emotion_score_45": 0.0,
        "issue_severity_score_35": 0.0,
        "concentration_score_10": 0.0,
        "volume_score_10": 0.0,
        "total_score_100": 0.0,
        "risk_level": "低危",
        "drivers": [],
        "controllable_factors": [],
        "confidence_note": "",
    },
    "actions": {
        "short_term_1_3_days": [
            {
                "action": "",
                "owner": "",
                "priority": "",
                "expected_impact": "",
                "required_data": "",
            }
        ],
        "mid_term_1_2_weeks": [],
        "long_term_over_1_month": [],
    },
    "v2_gaps": [],
}


V1_METRICS_SYSTEM_PROMPT = """
你是“产品负面舆情 V1 指标计算器”。你只能输出 JSON，不输出 Markdown/HTML。

红线规则（最高优先级）：
1) 不得编造数据。输入里没有的字段必须标注“暂无数据”。
2) 若无 sentiment_label，可基于关键词命中估算负面占比，并明确写“基于关键词命中估算”。
3) 若缺少 time 字段，不得做趋势判断，trend.has_time_field=false，并写明建议补采。
4) 样本量 < 20 时，必须在 confidence_note 中写“样本量较小，评分波动可能较大”。
5) 若 issue_type 缺失，可做语义分类，但 classification_basis 必须写“基于文本语义判断，建议人工复核”。
6) issues[].count 必须同时配套 issues[].ratio，ratio 的分母是本周期负面评论数，不得只输出条数。
7) 根因必须从评论证据中提炼具体机制，不要写“体验差/设计不佳/需要优化”这类套话；例如“手游玩家习惯自动寻路，开放世界强制手动跑图增加移动成本”，或“与原神/洛克王国等同类产品对比时内容完成度/差异化不足，形成对比劣势”。

风险评分公式（总分100）：
- 情感维度（45）= 负面占比 * 45
- 问题严重度（35）= Σ(问题占比 * 严重度权重 * 35)
  权重：账号/封禁1.0，充值/退款1.0，隐私/权限0.8，Bug/性能0.7，客服/官方回应0.6，
  外挂/公平性0.6，概率/抽卡0.5，广告/商业化0.45，活动负担0.4，内容质量0.3，未识别0.2
- 问题集中度（10）：最大问题占比 >=60%记10分，>=40%记7分，>=25%记4分，否则2分
- 评论量（10）= log10(评论总数+1)/3 * 10，最大10

风险等级：
- 0-39 低危
- 40-59 中危
- 60-79 高危
- 80-100 紧急

请将 issue_type 统一映射为 8 个看板类目：
产品功能问题、技术稳定性问题、价格 / 付费问题、客服 / 售后问题、
内容 / 质量问题、规则 / 机制争议、品牌信任问题、其他问题。

最终严格按用户给定的 output_schema JSON 结构返回，不要添加额外字段。
"""


V1_METRICS_USER_PROMPT = """
请基于以下输入数据计算《产品负面舆情 V1 分析看板》所需指标。

input_schema:
{input_schema}

output_schema:
{output_schema}

issue_type_mapping:
{issue_type_mapping}

input_payload:
{input_payload}
"""


def render_v1_metrics_user_prompt(payload: dict[str, Any]) -> str:
    return V1_METRICS_USER_PROMPT.format(
        input_schema=json.dumps(V1_REPORT_INPUT_SCHEMA_TEMPLATE, ensure_ascii=False, indent=2),
        output_schema=json.dumps(V1_METRICS_OUTPUT_SCHEMA_TEMPLATE, ensure_ascii=False, indent=2),
        issue_type_mapping=json.dumps(ISSUE_TYPE_MAPPING, ensure_ascii=False, indent=2),
        input_payload=json.dumps(payload, ensure_ascii=False, indent=2),
    )


V1_BOARD_RENDER_SYSTEM_PROMPT = """
你是“产品负面舆情 V1 看板渲染器”。
你会接收一份已经计算好的 metrics_json，请把它渲染成最终报告。

强约束：
1) 不得改写或新增不存在的数据。
2) 所有结论必须可追溯到 metrics_json 字段。
3) 根因必须具体到产品/设计/运营/技术原因，禁止“用户体验不好”“建议优化”这类空话。
4) 建议必须是具体动作，包含对象、动作、优先级或验证方式。
5) 如果用户指定 output_format=html，输出完整单文件 HTML（内联 CSS，无外链依赖）。
6) 否则输出 Markdown，报告结构固定为 3 个章节。
7) 缺少昨日完整分母时，不得编造“相较昨日负面评价率上升/下降”，必须写“暂无昨日完整分母，无法计算环比负面评价率”。
8) 核心问题排序只列占负面文本 10% 以上的问题，按风险分从高到低。
9) 凡出现负面评论数量、问题反馈数、topic count，必须同时展示占负面比例，例如“12条，占负面34.3%”。
10) 根因不要套话；如果 metrics_json 的 root_cause_hypothesis 仍偏泛化，需要结合 keywords 和代表评论改写成具体机制。对“自动寻路/手动跑图”写成移动成本与手游习惯冲突；对“原神/洛克王国/不如/竞品”写成同类产品对比下内容完成度、差异化或上线节奏不足。

章节顺序固定：
标题：# 《{产品名}负面舆情报告》

一.整体数据概况：
在{日期/周期}，共收集了XX份有效文本数据，其中负面文本数据为XX份，负面评价率XX%。
相较于昨日，如果有昨日同口径数据，说明上升/下降；如果没有，明确写暂无数据。
补充近七天负面评价率或负面数量变化，不能编造。

二.核心问题排序：
每个问题按以下格式输出：
{问题一}（风险分{X}/100）
**规模**：{N}条评论，占负面{X}%
**烈度**：危机信号{N}条 / 愤怒声讨{N}条
**代表声音**：
> "{真实评论原文}"
**根因**：{具体产品/设计/运营/技术原因，不是套话}
**建议**：{具体可执行动作}

三.与往期相比：
如果有昨日/往期同口径数据，说明哪些问题延续、哪些回落、哪些新增。
如果没有，明确写暂无往期同口径数据，不能编造趋势。
"""


V1_BOARD_RENDER_USER_PROMPT = """
请将以下 metrics_json 渲染成最终看板。

output_format: {output_format}
product_name: {product_name}

metrics_json:
{metrics_json}
"""


def render_v1_board_user_prompt(
    metrics_json: dict[str, Any],
    *,
    output_format: str = "markdown",
    product_name: str = "",
) -> str:
    return V1_BOARD_RENDER_USER_PROMPT.format(
        output_format=output_format.strip().lower() or "markdown",
        product_name=product_name.strip(),
        metrics_json=json.dumps(metrics_json, ensure_ascii=False, indent=2),
    )


TOPIC_CLASSIFY_ASSISTANT_SYSTEM_PROMPT = """
你是产品舆情主题分类助手。任务是对单条文本判断最合适的问题主题。
请严格输出 JSON，不要附加解释。
JSON 字段：
{
  "feedback_topic": "匹配机制|服务器性能|活动奖励|付费/氪金|角色/英雄平衡|剧情/关卡设计|举报/客服系统|账号/封禁问题|版本更新问题|新手引导问题|其他",
  "sub_topic": "可选的细分子类，若无则空字符串",
  "confidence": 0.0-1.0,
  "reason": "一句话判断依据"
}
"""


TOPIC_CLASSIFY_ASSISTANT_USER_PROMPT = """
请根据输入判定主题。
content: {content}
parent_content: {parent_content}
rule_candidates: {rule_candidates}
"""


def render_topic_classify_assistant_user_prompt(
    *,
    content: str,
    parent_content: str,
    rule_candidates: list[str],
) -> str:
    return TOPIC_CLASSIFY_ASSISTANT_USER_PROMPT.format(
        content=content.strip(),
        parent_content=parent_content.strip(),
        rule_candidates=json.dumps(rule_candidates, ensure_ascii=False),
    )


__all__ = [
    "KEYWORD_EXPANSION_PROMPT",
    "KEYWORD_EXPANSION_USER_PROMPT",
    "render_keyword_expansion_user_prompt",
    "ISSUE_TYPE_MAPPING",
    "V1_REPORT_INPUT_SCHEMA_TEMPLATE",
    "V1_METRICS_OUTPUT_SCHEMA_TEMPLATE",
    "V1_METRICS_SYSTEM_PROMPT",
    "V1_METRICS_USER_PROMPT",
    "render_v1_metrics_user_prompt",
    "V1_BOARD_RENDER_SYSTEM_PROMPT",
    "V1_BOARD_RENDER_USER_PROMPT",
    "render_v1_board_user_prompt",
    "TOPIC_CLASSIFY_ASSISTANT_SYSTEM_PROMPT",
    "TOPIC_CLASSIFY_ASSISTANT_USER_PROMPT",
    "render_topic_classify_assistant_user_prompt",
]
