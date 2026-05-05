from __future__ import annotations

from datetime import datetime
import html
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from crisis_insight_engine.nodes.report_summary_node import run_report_summary_node
from crisis_insight_engine.prompts.insight_prompts import (
    V1_BOARD_RENDER_SYSTEM_PROMPT,
    render_v1_board_user_prompt,
)
from crisis_insight_engine.tools.risk_scorer import HIGH_RISK_THRESHOLD, risk_scorer
from crisis_insight_engine.tools.topic_cluster import classify_issue_records
from report_engine.report_reviewer import review_and_revise_report_text, review_report_metrics


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_sentiment(value: Any) -> str:
    text = _safe_str(value).lower()
    if text in {"negative", "neg", "label_0", "0"}:
        return "negative"
    if text in {"positive", "pos", "label_1", "1"}:
        return "positive"
    if text in {"neutral", "neu"}:
        return "neutral"
    return text or "unknown"


def _comment_risk_score(comment: Mapping[str, Any]) -> float:
    score = _safe_float(comment.get("risk_score"), -1.0)
    if score >= 0:
        return score
    likes = _safe_int(comment.get("like_count", comment.get("likes")))
    replies = _safe_int(comment.get("reply_count", comment.get("comment_count", comment.get("comments"))))
    shares = _safe_int(comment.get("share_count", comment.get("shares", comment.get("share"))))
    sentiment = _normalize_sentiment(comment.get("sentiment_label", comment.get("sentiment")))
    sentiment_bonus = 10.0 if sentiment == "negative" else 0.0
    return sentiment_bonus + likes * 0.5 + replies * 1.0 + shares * 2.0


def _looks_negative(comment: Mapping[str, Any]) -> bool:
    sentiment = _normalize_sentiment(comment.get("sentiment_label", comment.get("sentiment")))
    if sentiment == "negative":
        return True
    risk_level = _safe_str(comment.get("risk_level"))
    if "高" in risk_level or "危" in risk_level:
        return True
    content = _safe_str(comment.get("content"))
    negative_terms = (
        "差",
        "崩",
        "卡",
        "闪退",
        "黑屏",
        "掉线",
        "封号",
        "退款",
        "投诉",
        "垃圾",
        "恶心",
        "失望",
        "凉了",
    )
    return any(term in content for term in negative_terms)


def _format_report_date_range(period: Mapping[str, Any]) -> str:
    start = _safe_str(period.get("start"))
    end = _safe_str(period.get("end"))
    if start and end and start != end:
        return f"{start} 至 {end}"
    return start or end or "本周期"


def _build_direct_raw_report_prompt(input_payload: Mapping[str, Any], *, output_format: str) -> tuple[str, str, dict[str, Any]]:
    comments = [dict(x) for x in input_payload.get("comments", []) if isinstance(x, Mapping)]
    negative_comments = [x for x in comments if _looks_negative(x)]
    if not negative_comments:
        negative_comments = comments

    sorted_comments = sorted(negative_comments, key=_comment_risk_score, reverse=True)
    raw_lines: list[str] = []
    for idx, comment in enumerate(sorted_comments, start=1):
        day = _safe_str(comment.get("time"))[:10]
        content = _safe_str(comment.get("content")).replace("\n", " ")
        if not content:
            continue
        risk = _comment_risk_score(comment)
        raw_lines.append(f"{idx}. [{day}] risk={risk:.1f} {content[:500]}")

    total_count = len(comments)
    negative_count = len(negative_comments)
    product_name = _safe_str(input_payload.get("product_name")) or "未命名产品"
    period = input_payload.get("report_period", {})
    date_range = _format_report_date_range(period if isinstance(period, Mapping) else {})
    negative_rate = (negative_count / total_count * 100.0) if total_count else 0.0
    fmt = _safe_str(output_format).lower() or "markdown"
    format_rule = "请输出完整 HTML 文档。" if fmt == "html" else "请输出 Markdown。"

    system_prompt = f"""
你是一个游戏产品舆情分析专家。
根据以下真实用户评论，生成一份危机分析报告。{format_rule}

报告格式：

# 《{product_name}负面舆情报告》

一. 整体数据概况
在{date_range}，共收集{total_count}份有效文本，
其中负面{negative_count}份，负面率{negative_rate:.1f}%。

近期负面数量变化：
[按日期统计，从评论时间字段归纳]

二. 核心问题排序
[从评论原文中自然归纳问题类型，不要预设类别]
[只列出占负面10%以上的问题]
[每个问题必须包含：]
- 规模：N条，占负面X%（不能只写条数）
- 烈度：危机信号N条/愤怒声讨N条
- 代表声音：直接引用原文（不要改写）
- 根因：具体的产品/设计/运营原因，不能是套话；如果原文提到自动寻路/手动跑图，要写清“手游玩家习惯自动寻路，开放世界强制手动跑图增加移动成本”；如果提到原神/洛克王国/竞品/不如，要写清“与同类产品对比下内容完成度、差异化或上线节奏不足，形成对比劣势”
- 建议：具体可执行的动作，有负责人和时间

三. 与往期相比
[暂无历史数据时写：首次分析，建议每日运行积累对比]

严格要求：
1. 根因不能写"用户体验差"、"信号不足"这类套话，必须落到可解释的产品机制、设计取舍、运营节奏或竞品对比
2. 建议必须有具体动作，不能写"建议关注"
3. 代表声音必须是原文，不能改写或总结
4. 如果某个问题归因不清楚，直接说"原因待确认，建议人工核查这N条评论"
5. 不要出现"其他问题"这个分类，所有评论都要尝试归类
"""
    user_prompt = f"""
以下是{product_name}的真实用户负面评论，已按风险分从高到低排序：

{chr(10).join(raw_lines)}
"""
    meta = {
        "total_comments": total_count,
        "negative_comments": negative_count,
        "used_comments": len(raw_lines),
        "date_range": date_range,
    }
    return system_prompt, user_prompt, meta


def _invoke_llm(client: Any, *, system_prompt: str, user_prompt: str) -> str:
    if client is None:
        raise RuntimeError("llm client is not configured")
    if hasattr(client, "chat"):
        chat = getattr(client, "chat")
        try:
            return str(chat(system=system_prompt, user=user_prompt))
        except TypeError:
            return str(chat(f"{system_prompt}\n\n{user_prompt}"))
    if callable(client):
        return str(client(system_prompt=system_prompt, user_prompt=user_prompt))
    raise TypeError("Unsupported llm client, expect chat(...) or callable")


def _derive_topic_metrics_from_comments(comments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [dict(x) for x in comments if isinstance(x, Mapping)]
    if not rows:
        return {"topic_risk_ranking": [], "low_freq_high_risk_topics": [], "topic_intensity_distribution": {}}

    # 先情绪判断，再只对负面做 topic 三维标签。
    negative_rows = [
        r
        for r in rows
        if _normalize_sentiment(r.get("sentiment_label", r.get("sentiment"))) == "negative"
    ]
    if not negative_rows:
        return {"topic_risk_ranking": [], "low_freq_high_risk_topics": [], "topic_intensity_distribution": {}}

    rows_with_topic = [
        r
        for r in negative_rows
        if _safe_str(r.get("feedback_topic") or r.get("primary_issue") or r.get("issue_type"))
    ]
    rows_without_topic = [r for r in negative_rows if r not in rows_with_topic]

    issue_rows: list[dict[str, Any]] = []
    for r in rows_with_topic:
        topic = _safe_str(r.get("feedback_topic") or r.get("primary_issue") or r.get("issue_type"))
        issue_rows.append(
            {
                **r,
                "comment_id": _safe_str(r.get("comment_id")),
                "text_clean": _safe_str(r.get("text_clean", r.get("content"))),
                "sentiment": _normalize_sentiment(r.get("sentiment_label", r.get("sentiment"))),
                "primary_issue": topic,
                "feedback_topic": topic,
                "matched_keywords": _safe_str(r.get("matched_keywords", r.get("keyword_hit"))),
                "topic_confidence": _safe_float(r.get("topic_confidence"), 0.65),
                "issue_confidence": _safe_float(r.get("issue_confidence"), 0.65),
                "emotion_intensity": _safe_str(r.get("emotion_intensity")) or "情绪抱怨",
                "spread_potential": _safe_str(r.get("spread_potential")) or "低",
                "risk_score": _safe_float(r.get("risk_score"), 0.0),
                "risk_level": _safe_str(r.get("risk_level")) or "低",
            }
        )
    if rows_without_topic:
        issue_rows.extend(classify_issue_records(rows_without_topic, llm_client=None))
    risk = risk_scorer.score(issue_rows)

    topic_intensity_distribution: dict[str, dict[str, int]] = {}
    topic_spread_distribution: dict[str, dict[str, int]] = {}
    topic_representative_comments: dict[str, list[dict[str, Any]]] = {}

    by_topic: dict[str, list[dict[str, Any]]] = {}
    for row in issue_rows:
        topic = _safe_str(row.get("feedback_topic") or row.get("primary_issue")) or "其他"
        by_topic.setdefault(topic, []).append(row)

    topic_source_counts: dict[str, int] = {}
    for row in rows:
        topic = _safe_str(row.get("feedback_topic") or row.get("primary_issue") or row.get("issue_type"))
        if not topic:
            continue
        source_count = _safe_int(row.get("topic_sample_size"))
        if source_count > 0:
            topic_source_counts[topic] = max(topic_source_counts.get(topic, 0), source_count)

    for topic, topic_rows in by_topic.items():
        intensity_counter = {"危机信号": 0, "愤怒声讨": 0, "情绪抱怨": 0, "理性反馈": 0}
        spread_counter = {"高": 0, "中高": 0, "中": 0, "低": 0}
        for r in topic_rows:
            intensity = _safe_str(r.get("emotion_intensity"))
            spread = _safe_str(r.get("spread_potential"))
            if intensity in intensity_counter:
                intensity_counter[intensity] += 1
            if spread in spread_counter:
                spread_counter[spread] += 1
        topic_intensity_distribution[topic] = intensity_counter
        topic_spread_distribution[topic] = spread_counter
        reps = sorted(topic_rows, key=lambda x: _safe_float(x.get("risk_score")), reverse=True)[:2]
        topic_representative_comments[topic] = [
            {
                "comment_id": _safe_str(x.get("comment_id")),
                "content": _safe_str(x.get("text_clean", x.get("content"))),
                "risk_score": _safe_float(x.get("risk_score")),
            }
            for x in reps
        ]

    low_freq_high_risk = [
        row
        for row in risk.topic_ranking
        if _safe_int(row.get("count")) <= 3 and _safe_float(row.get("topic_risk_score")) >= 70
    ]

    topic_ranking = []
    for row in risk.topic_ranking:
        item = dict(row)
        topic = _safe_str(item.get("topic"))
        if topic in topic_source_counts:
            item["count"] = topic_source_counts[topic]
            item["count_basis"] = "source_negative_topic_sample_size"
        topic_ranking.append(item)

    return {
        "topic_risk_ranking": topic_ranking,
        "topic_source_counts": topic_source_counts,
        "topic_intensity_distribution": topic_intensity_distribution,
        "topic_spread_distribution": topic_spread_distribution,
        "topic_representative_comments": topic_representative_comments,
        "low_freq_high_risk_topics": low_freq_high_risk,
    }


def _build_executive_summary(metrics: Mapping[str, Any]) -> str:
    kpi = metrics.get("kpis", {})
    risk = metrics.get("risk_scoring", {})
    topic_ranking = metrics.get("topic_risk_ranking", [])
    top_topics = []
    if isinstance(topic_ranking, Sequence):
        for x in list(topic_ranking)[:3]:
            if isinstance(x, Mapping):
                name = _safe_str(x.get("topic"))
                if name:
                    top_topics.append(name)
    topic_text = "、".join(top_topics) if top_topics else "暂无数据"
    return (
        f"本周期共采集 {_safe_int(kpi.get('total_comments'))} 条反馈，负面占比 {_safe_float(kpi.get('negative_ratio')):.1%}。"
        f"核心问题集中在 {topic_text}。"
        f"整体风险等级为 {_safe_str(risk.get('risk_level')) or '暂无数据'}，"
        "建议优先处理高风险 topic，并同步客服与运营口径。"
    )


def _render_topic_ranking_md(metrics: Mapping[str, Any]) -> str:
    ranking = metrics.get("topic_risk_ranking", [])
    if not isinstance(ranking, Sequence) or not ranking:
        return "暂无数据"
    negative_total = max(1, _safe_int(metrics.get("kpis", {}).get("negative_comments")))
    lines = [
        "| Topic | 反馈数 | 占负面 | Topic Risk | 风险等级 | 高风险占比 |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in ranking:
        if not isinstance(row, Mapping):
            continue
        count = _safe_int(row.get("count"))
        negative_share = count / negative_total
        lines.append(
            f"| {_safe_str(row.get('topic'))} | {count} | {negative_share:.1%} | "
            f"{_safe_float(row.get('topic_risk_score')):.1f} | {_safe_str(row.get('risk_level'))} | "
            f"{_safe_float(row.get('high_risk_ratio')):.1%} |"
        )
    return "\n".join(lines)


def _render_topic_distributions_md(metrics: Mapping[str, Any]) -> str:
    intensity_map = metrics.get("topic_intensity_distribution", {})
    spread_map = metrics.get("topic_spread_distribution", {})
    if not isinstance(intensity_map, Mapping) or not intensity_map:
        return "暂无数据"
    blocks: list[str] = []
    for topic, dist in intensity_map.items():
        if not isinstance(dist, Mapping):
            continue
        spread = spread_map.get(topic, {})
        blocks.append(f"### {topic}")
        blocks.append(
            f"- 烈度分布：危机信号 {int(dist.get('危机信号', 0))} / 愤怒声讨 {int(dist.get('愤怒声讨', 0))} / "
            f"情绪抱怨 {int(dist.get('情绪抱怨', 0))} / 理性反馈 {int(dist.get('理性反馈', 0))}"
        )
        if isinstance(spread, Mapping):
            blocks.append(
                f"- 传播潜力：高 {int(spread.get('高', 0))} / 中高 {int(spread.get('中高', 0))} / "
                f"中 {int(spread.get('中', 0))} / 低 {int(spread.get('低', 0))}"
            )
    return "\n".join(blocks) if blocks else "暂无数据"


def _render_representative_comments_md(metrics: Mapping[str, Any]) -> str:
    reps = metrics.get("topic_representative_comments", {})
    if not isinstance(reps, Mapping) or not reps:
        return "暂无数据"
    lines: list[str] = []
    for topic, rows in reps.items():
        lines.append(f"### {topic}")
        if not isinstance(rows, Sequence) or not rows:
            lines.append("- 暂无数据")
            continue
        for i, row in enumerate(rows, start=1):
            if not isinstance(row, Mapping):
                continue
            lines.append(
                f"{i}. {_safe_str(row.get('content'))} (risk={_safe_float(row.get('risk_score')):.1f})"
            )
    return "\n".join(lines)


def _render_low_freq_high_risk_md(metrics: Mapping[str, Any]) -> str:
    rows = metrics.get("low_freq_high_risk_topics", [])
    if not isinstance(rows, Sequence) or not rows:
        return "暂无数据"
    negative_total = max(1, _safe_int(metrics.get("kpis", {}).get("negative_comments")))
    lines = ["| Topic | 反馈数 | 占负面 | Topic Risk |", "|---|---:|---:|---:|"]
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        count = _safe_int(row.get("count"))
        lines.append(
            f"| {_safe_str(row.get('topic'))} | {count} | {count / negative_total:.1%} | {_safe_float(row.get('topic_risk_score')):.1f} |"
        )
    return "\n".join(lines)


def _latest_trend_bucket(metrics: Mapping[str, Any]) -> str:
    trend = metrics.get("trend", {})
    if not isinstance(trend, Mapping):
        return "本周期"
    series = trend.get("series", [])
    if isinstance(series, Sequence) and series:
        last = list(series)[-1]
        if isinstance(last, Mapping):
            return _safe_str(last.get("time_bucket")) or "本周期"
    meta = metrics.get("meta", {})
    if isinstance(meta, Mapping):
        period = meta.get("report_period", {})
        if isinstance(period, Mapping):
            return _safe_str(period.get("end") or period.get("start")) or "本周期"
    return "本周期"


def _negative_ratio_comparison_text(metrics: Mapping[str, Any]) -> str:
    trend = metrics.get("trend", {})
    series = trend.get("series", []) if isinstance(trend, Mapping) else []
    if not isinstance(series, Sequence) or len(series) < 2:
        return "暂无昨日完整分母数据，无法计算相较昨日的负面评价率升降。"
    return "当前仅有按日负面数量，缺少每日总评论分母，无法严谨计算负面评价率环比。"


def _seven_day_trend_text(metrics: Mapping[str, Any]) -> str:
    trend = metrics.get("trend", {})
    series = trend.get("series", []) if isinstance(trend, Mapping) else []
    if not isinstance(series, Sequence) or not series:
        return "暂无近七天趋势数据。"
    points = []
    for row in list(series)[-7:]:
        if isinstance(row, Mapping):
            points.append(f"{_safe_str(row.get('time_bucket'))}:{_safe_int(row.get('negative_count'))}")
    return "近七天负面数量变化：" + " / ".join(points) if points else "暂无近七天趋势数据。"


def _representative_for_topic(metrics: Mapping[str, Any], topic: str) -> str:
    reps = metrics.get("topic_representative_comments", {})
    if isinstance(reps, Mapping):
        rows = reps.get(topic, [])
        if isinstance(rows, Sequence) and rows:
            first = rows[0]
            if isinstance(first, Mapping):
                content = _safe_str(first.get("content"))
                if content:
                    return content
    reps2 = metrics.get("representative_comments", [])
    if isinstance(reps2, Sequence):
        for row in reps2:
            if isinstance(row, Mapping) and _safe_str(row.get("content")):
                return _safe_str(row.get("content"))
    return "暂无代表原文"


def _issue_detail_for_topic(metrics: Mapping[str, Any], topic: str) -> Mapping[str, Any]:
    issues = metrics.get("issues", [])
    if isinstance(issues, Sequence):
        for issue in issues:
            if isinstance(issue, Mapping) and _safe_str(issue.get("issue_type")) == topic:
                return issue
    return {}


def _render_core_issue_blocks(metrics: Mapping[str, Any]) -> str:
    kpi = metrics.get("kpis", {})
    negative_total = max(1, _safe_int(kpi.get("negative_comments")))
    ranking = metrics.get("topic_risk_ranking", [])
    if not isinstance(ranking, Sequence) or not ranking:
        return "暂无数据。"

    rows = []
    for row in ranking:
        if not isinstance(row, Mapping):
            continue
        count = _safe_int(row.get("count"))
        ratio = count / negative_total
        if ratio >= 0.10:
            rows.append(row)

    rows = sorted(rows, key=lambda x: _safe_float(x.get("topic_risk_score")), reverse=True)
    if not rows:
        return "暂无占负面 10% 以上的核心问题。"

    blocks: list[str] = []
    intensity_map = metrics.get("topic_intensity_distribution", {})
    for idx, row in enumerate(rows, start=1):
        topic = _safe_str(row.get("topic")) or f"问题{idx}"
        count = _safe_int(row.get("count"))
        ratio = count / negative_total
        score = _safe_float(row.get("topic_risk_score"))
        dist = intensity_map.get(topic, {}) if isinstance(intensity_map, Mapping) else {}
        crisis = _safe_int(dist.get("危机信号")) if isinstance(dist, Mapping) else 0
        anger = _safe_int(dist.get("愤怒声讨")) if isinstance(dist, Mapping) else 0
        detail = _issue_detail_for_topic(metrics, topic)
        root_cause = _safe_str(detail.get("root_cause_hypothesis")) or "当前根因证据不足，建议结合原始评论人工复核。"
        suggestion = _safe_str(detail.get("business_impact"))
        if suggestion:
            suggestion = f"围绕该影响建立处理动作：{suggestion}"
        else:
            suggestion = "补充抽样复核该 topic 的原始评论，并将高频场景拆成产品/运营待办。"
        representative = _representative_for_topic(metrics, topic)
        blocks.append(
            f"### {idx}. {topic}（风险分 {score:.1f}/100）\n"
            f"**规模**：{count}条评论，占负面{ratio:.1%}\n\n"
            f"**烈度**：危机信号{crisis}条 / 愤怒声讨{anger}条\n\n"
            f"**代表声音**：\n> \"{representative}\"\n\n"
            f"**根因**：{root_cause}\n\n"
            f"**建议**：{suggestion}"
        )
    return "\n\n".join(blocks)


def _render_period_comparison(metrics: Mapping[str, Any]) -> str:
    ranking = metrics.get("topic_risk_ranking", [])
    if not isinstance(ranking, Sequence) or not ranking:
        return "暂无往期数据，无法判断哪些问题延续、回落或新增。"
    top_topics = [
        _safe_str(row.get("topic"))
        for row in list(ranking)[:3]
        if isinstance(row, Mapping) and _safe_str(row.get("topic"))
    ]
    top_text = "、".join(top_topics) if top_topics else "暂无数据"
    return (
        f"当前缺少昨日同口径 topic 分布，无法计算严格环比。就本期结构看，{top_text} 是主要负面构成。"
        "建议后续保存每日 topic 分布，才能判断某问题是否延续、回落，或成为新的问题源。"
    )


def render_markdown_board(metrics_json: Mapping[str, Any], *, product_name: str = "") -> str:
    product = product_name or _safe_str(metrics_json.get("meta", {}).get("product_name")) or "未命名产品"
    kpi = metrics_json.get("kpis", {})
    date_text = _latest_trend_bucket(metrics_json)

    return f"""# 《{product}负面舆情报告》

## 一. 整体数据概况
在{date_text}，共收集了{_safe_int(kpi.get('total_comments'))}份有效文本数据，其中负面文本数据为{_safe_int(kpi.get('negative_comments'))}份，负面评价率{_safe_float(kpi.get('negative_ratio')):.1%}。
{_negative_ratio_comparison_text(metrics_json)}
{_seven_day_trend_text(metrics_json)}

## 二. 核心问题排序
按风险分从高到低，仅列出占负面文本 10% 以上的问题。

{_render_core_issue_blocks(metrics_json)}

## 三. 与往期相比
{_render_period_comparison(metrics_json)}
"""


def _render_actions_block(rows: Any) -> str:
    if not isinstance(rows, Sequence) or not rows:
        return "- 暂无数据"
    lines = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        lines.append(
            f"- 动作：{_safe_str(row.get('action')) or '暂无'}；负责：{_safe_str(row.get('owner')) or '暂无'}；"
            f"优先级：{_safe_str(row.get('priority')) or '暂无'}；预期：{_safe_str(row.get('expected_impact')) or '暂无'}"
        )
    return "\n".join(lines) if lines else "- 暂无数据"


def _render_llm_review_section(review: Mapping[str, Any]) -> str:
    status = _safe_str(review.get("status")) or "unknown"
    score = review.get("score")
    score_text = "暂无" if score is None else f"{_safe_float(score):.1f}"
    findings = review.get("findings", [])
    lines = [
        "## LLM 报告审查与修订记录",
        f"- 审查状态：{status}",
        f"- 审查评分：{score_text}",
    ]
    if isinstance(findings, Sequence) and findings:
        lines.append("- 审查发现：")
        for item in findings[:8]:
            if not isinstance(item, Mapping):
                continue
            lines.append(
                f"  - [{_safe_str(item.get('level')) or 'info'}] "
                f"{_safe_str(item.get('message')) or '暂无'}；"
                f"修复：{_safe_str(item.get('fix')) or _safe_str(item.get('suggestion')) or '暂无'}"
            )
    else:
        lines.append("- 审查发现：暂无")
    return "\n".join(lines)


def _append_llm_review_section(report_text: str, review: Mapping[str, Any], *, output_format: str) -> str:
    if "LLM 报告审查与修订记录" in report_text:
        return report_text
    section = _render_llm_review_section(review)
    if _safe_str(output_format).lower() == "html":
        escaped = html.escape(section).replace("\n", "<br/>")
        marker = "</body>"
        if marker in report_text:
            return report_text.replace(marker, f"<div class=\"card\">{escaped}</div>\n</body>")
        return report_text + f"\n<div class=\"card\">{escaped}</div>"
    return report_text.rstrip() + "\n\n" + section + "\n"


def render_html_board(metrics_json: Mapping[str, Any], *, product_name: str = "") -> str:
    # Minimal HTML wrapper using markdown renderer content.
    md = render_markdown_board(metrics_json, product_name=product_name)
    body = html.escape(md).replace("\n", "<br/>")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(product_name or _safe_str(metrics_json.get("meta", {}).get("product_name")) or "未命名产品")} 负面舆情报告</title>
<style>
body {{ background:#FAFAFA; color:#111827; font-family:"Microsoft YaHei","PingFang SC",sans-serif; margin:0; padding:24px; }}
.card {{ background:#FFFFFF; border:1px solid #E5E7EB; border-radius:12px; padding:16px; line-height:1.7; white-space:normal; }}
</style>
</head>
<body>
<div class="card">{body}</div>
</body>
</html>"""


class ReportGenerator:
    def __init__(self, *, metrics_llm_client: Any | None = None, render_llm_client: Any | None = None) -> None:
        self.metrics_llm_client = metrics_llm_client
        self.render_llm_client = render_llm_client
        self._last_render_fallback_reason = ""

    def generate_metrics(
        self,
        input_payload: Mapping[str, Any],
        *,
        llm_client: Any | None = None,
    ) -> dict[str, Any]:
        return run_report_summary_node(input_payload, llm_client=llm_client or self.metrics_llm_client)

    def render_board(
        self,
        metrics_json: Mapping[str, Any],
        *,
        output_format: str = "markdown",
        product_name: str = "",
        llm_client: Any | None = None,
    ) -> str:
        fmt = _safe_str(output_format).lower() or "markdown"
        renderer = llm_client or self.render_llm_client
        self._last_render_fallback_reason = ""
        if renderer is not None:
            try:
                prompt = render_v1_board_user_prompt(
                    dict(metrics_json),
                    output_format=fmt,
                    product_name=product_name,
                )
                return _invoke_llm(renderer, system_prompt=V1_BOARD_RENDER_SYSTEM_PROMPT, user_prompt=prompt)
            except Exception as exc:
                self._last_render_fallback_reason = f"render_llm_error:{type(exc).__name__}"

        if fmt == "html":
            return render_html_board(metrics_json, product_name=product_name)
        return render_markdown_board(metrics_json, product_name=product_name)

    def generate(
        self,
        input_payload: Mapping[str, Any],
        *,
        output_format: str = "markdown",
        output_path: str | Path | None = None,
        metrics_llm_client: Any | None = None,
        render_llm_client: Any | None = None,
    ) -> dict[str, Any]:
        metrics = self.generate_metrics(input_payload, llm_client=metrics_llm_client)

        dq = metrics.setdefault("data_quality", {})
        if not isinstance(dq, dict):
            dq = {}
            metrics["data_quality"] = dq
        fallback_used = dq.setdefault("fallback_used", [])
        if not isinstance(fallback_used, list):
            fallback_used = []
            dq["fallback_used"] = fallback_used

        # P3: enrich with topic risk / intensity / spread / low-frequency-high-risk.
        comments = input_payload.get("comments", [])
        if isinstance(comments, Sequence):
            metrics.update(_derive_topic_metrics_from_comments(comments))

        # P4: quality review after draft metrics.
        metrics["review"] = review_report_metrics(metrics)

        active_render_llm = render_llm_client if render_llm_client is not None else self.render_llm_client
        if active_render_llm is None:
            fallback_used.append("render_llm_not_configured")

        fmt = _safe_str(output_format).lower() or "markdown"
        if fmt not in {"markdown", "html"}:
            fmt = "markdown"

        product = (
            _safe_str(input_payload.get("product_name"))
            or _safe_str(metrics.get("meta", {}).get("product_name"))
            or "未命名产品"
        )
        report_text = self.render_board(
            metrics,
            output_format=fmt,
            product_name=product,
            llm_client=active_render_llm,
        )
        if self._last_render_fallback_reason:
            fallback_used.append(self._last_render_fallback_reason)
        if active_render_llm is None:
            fallback_used.append("review_llm_not_configured")
            metrics["llm_report_review"] = {
                "status": "skipped",
                "score": None,
                "findings": [],
                "error": "llm client is not configured",
            }
        else:
            report_text, llm_report_review, review_ok = review_and_revise_report_text(
                report_text=report_text,
                metrics=metrics,
                output_format=fmt,
                llm_client=active_render_llm,
            )
            metrics["llm_report_review"] = llm_report_review
            if not review_ok:
                error_type = _safe_str(llm_report_review.get("error_type"))
                fallback_used.append(f"review_llm_fallback:{error_type or llm_report_review.get('status', 'unknown')}")
            report_text = _append_llm_review_section(report_text, llm_report_review, output_format=fmt)

        suffix = ".html" if fmt == "html" else ".md"
        if output_path is None:
            outputs_dir = Path(__file__).resolve().parent / "outputs"
            outputs_dir.mkdir(parents=True, exist_ok=True)
            safe_product = re.sub(r"[^\w\-]+", "_", product).strip("_") or "report"
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            target = outputs_dir / f"{safe_product}_v1_report_{ts}{suffix}"
        else:
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)

        target.write_text(report_text, encoding="utf-8-sig")
        return {
            "output_path": str(target),
            "output_format": fmt,
            "report_text": report_text,
            "metrics_json": metrics,
            "fallback_used": list(dict.fromkeys(str(x) for x in fallback_used)),
        }

    def generate_direct_raw(
        self,
        input_payload: Mapping[str, Any],
        *,
        output_format: str = "markdown",
        output_path: str | Path | None = None,
        render_llm_client: Any | None = None,
    ) -> dict[str, Any]:
        active_llm = render_llm_client if render_llm_client is not None else self.render_llm_client
        if active_llm is None:
            raise RuntimeError("report llm client is not configured")

        fmt = _safe_str(output_format).lower() or "markdown"
        if fmt not in {"markdown", "html"}:
            fmt = "markdown"

        system_prompt, user_prompt, meta = _build_direct_raw_report_prompt(input_payload, output_format=fmt)
        report_text = _invoke_llm(active_llm, system_prompt=system_prompt, user_prompt=user_prompt)
        report_text = _safe_str(report_text)
        if not report_text:
            raise RuntimeError("report llm returned empty content")

        suffix = ".html" if fmt == "html" else ".md"
        if output_path is None:
            outputs_dir = Path(__file__).resolve().parent / "outputs"
            outputs_dir.mkdir(parents=True, exist_ok=True)
            product = _safe_str(input_payload.get("product_name")) or "report"
            safe_product = re.sub(r"[^\w\-]+", "_", product).strip("_") or "report"
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            target = outputs_dir / f"{safe_product}_direct_raw_report_{ts}{suffix}"
        else:
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)

        target.write_text(report_text, encoding="utf-8-sig")
        return {
            "output_path": str(target),
            "output_format": fmt,
            "report_text": report_text,
            "metrics_json": {"direct_raw_report": meta},
            "fallback_used": [],
        }


def generate_v1_report(
    input_payload: Mapping[str, Any],
    *,
    output_format: str = "markdown",
    output_path: str | Path | None = None,
    metrics_llm_client: Any | None = None,
    render_llm_client: Any | None = None,
) -> dict[str, Any]:
    generator = ReportGenerator(
        metrics_llm_client=metrics_llm_client,
        render_llm_client=render_llm_client,
    )
    return generator.generate(
        input_payload,
        output_format=output_format,
        output_path=output_path,
        metrics_llm_client=metrics_llm_client,
        render_llm_client=render_llm_client,
    )


def generate_direct_raw_report(
    input_payload: Mapping[str, Any],
    *,
    output_format: str = "markdown",
    output_path: str | Path | None = None,
    render_llm_client: Any | None = None,
) -> dict[str, Any]:
    generator = ReportGenerator(render_llm_client=render_llm_client)
    return generator.generate_direct_raw(
        input_payload,
        output_format=output_format,
        output_path=output_path,
        render_llm_client=render_llm_client,
    )


__all__ = [
    "ReportGenerator",
    "generate_direct_raw_report",
    "generate_v1_report",
    "render_markdown_board",
    "render_html_board",
]
