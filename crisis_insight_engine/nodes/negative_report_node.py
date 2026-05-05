from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import json
import re
from typing import Any, Mapping, Sequence


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _parse_datetime(value: Any) -> datetime | None:
    text = _safe_str(value)
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _date_range_text(period: Mapping[str, Any] | None, units: Sequence[Mapping[str, Any]]) -> str:
    start = _safe_str((period or {}).get("start")) if isinstance(period, Mapping) else ""
    end = _safe_str((period or {}).get("end")) if isinstance(period, Mapping) else ""
    if not start or not end:
        dates = [_parse_datetime(x.get("time")) for x in units]
        dates = [x for x in dates if x is not None]
        if dates:
            start = start or min(dates).date().isoformat()
            end = end or max(dates).date().isoformat()
    if start and end and start != end:
        return f"{start}至{end}"
    return start or end or "本周期"


def _negative_trend(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    for unit in units:
        dt = _parse_datetime(unit.get("time"))
        if dt is not None:
            counter[dt.date().isoformat()] += 1
    return [{"date": day, "negative_count": counter[day]} for day in sorted(counter)]


def _topic_priority(topic: Mapping[str, Any], negative_total: int) -> str:
    count = _safe_int(topic.get("count"))
    ratio = count / max(1, negative_total)
    intensity = topic.get("intensity", {}) if isinstance(topic.get("intensity"), Mapping) else {}
    crisis = _safe_int(intensity.get("危机信号"))
    anger = _safe_int(intensity.get("愤怒"))
    if crisis > 0 or ratio >= 0.15:
        return "P0"
    if ratio >= 0.10 or anger >= max(1, count // 2):
        return "P1"
    return "P2"


def _priority_icon(priority: str) -> str:
    return {"P0": "🔴", "P1": "🟠", "P2": "🟡"}.get(priority, "🟡")


def _deadline(priority: str) -> str:
    today = date.today()
    days = {"P0": 7, "P1": 14, "P2": 30}.get(priority, 30)
    return (today + timedelta(days=days)).isoformat()


def _extract_action_parts(topic: str, priority: str) -> dict[str, str]:
    if any(x in topic for x in ("难", "关卡", "Boss", "boss", "新手")):
        action = "复盘失败率最高的关卡和Boss机制，给出难度分层、AI助战或教学补强方案"
        owner = "产品 + 数值策划"
    elif any(x in topic for x in ("服务器", "稳定", "闪退", "卡顿", "崩溃")):
        action = "排查崩溃、卡顿和登录链路日志，发布修复排期和临时补偿口径"
        owner = "技术 + 运营"
    elif any(x in topic for x in ("付费", "退款", "充值", "氪金", "定价")):
        action = "核对异常订单和价格争议样本，明确退款SLA、权益说明和补偿规则"
        owner = "商业化 + 客服"
    elif "客服" in topic:
        action = "建立高频问题专队，补充FAQ并公示工单处理进度"
        owner = "客服 + 运营"
    else:
        action = "抽样复核高烈度原文，拆解为产品、技术或运营问题单"
        owner = "产品运营"
    return {"priority": priority, "action": action, "owner": owner, "deadline": _deadline(priority)}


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
    raise TypeError("Unsupported llm client")


def _fallback_root_cause(topic: str) -> str:
    if "难" in topic or "关卡" in topic:
        return "关卡数值、教学节奏或 boss 机制与目标用户当前能力不匹配，导致连续失败和劝退感。"
    if "服务器" in topic or "稳定" in topic:
        return "客户端稳定性、网络重连或服务器承载链路存在异常，影响核心使用流程。"
    if "付费" in topic or "退款" in topic:
        return "支付到账、权益说明或退款处理链路不透明，造成用户利益受损感。"
    if "客服" in topic:
        return "客服响应和工单闭环不足，用户问题没有获得明确处理进度。"
    return "原因待确认，建议结合原始内容、版本变更和客服工单做人工核查。"


def _dashboard_signal(negative_rate: float, crisis_count: int) -> tuple[str, str]:
    if negative_rate > 0.35:
        rate_signal = "🔴 异常"
    elif negative_rate >= 0.20:
        rate_signal = "⚠️ 偏高"
    else:
        rate_signal = "✅ 正常"
    if crisis_count > 5:
        crisis_signal = "🔴 需立即关注"
    elif crisis_count >= 1:
        crisis_signal = "⚠️ 有升级风险"
    else:
        crisis_signal = "✅ 未见明显危机"
    return rate_signal, crisis_signal


def _clean_pressure_counts(clean_records: Sequence[Mapping[str, Any]] | None) -> tuple[int, int]:
    emotion = 0
    social = 0
    for row in clean_records or []:
        reason = _safe_str(row.get("clean_reason"))
        category = _safe_str(row.get("llm_category"))
        if reason == "llm_emotion_vent" or category == "emotion_vent":
            emotion += 1
        if reason in {"llm_social_request", "rule_social_request"} or category == "social_request":
            social += 1
    return emotion, social


def _fallback_report(payload: Mapping[str, Any]) -> str:
    product = _safe_str(payload.get("product_name")) or "未命名产品"
    total = _safe_int(payload.get("total_units"))
    negative = _safe_int(payload.get("negative_units"))
    negative_rate = (negative / total) if total else 0.0
    topics = payload.get("topics", {})
    trend = payload.get("negative_trend", [])
    pressure = payload.get("emotion_pressure", {}) if isinstance(payload.get("emotion_pressure"), Mapping) else {}
    echo_total = _safe_int(pressure.get("echo_count"))
    emotion_vent = _safe_int(pressure.get("emotion_vent_count"))
    social_request = _safe_int(pressure.get("social_request_count"))

    crisis_total = 0
    top_topic = "暂无明确问题"
    top_post = "暂无"
    if isinstance(topics, Mapping) and topics:
        ranked_topic_items = sorted(
            (
                (name, value)
                for name, value in topics.items()
                if isinstance(value, Mapping) and _safe_str(name) != "其他观察"
            ),
            key=lambda x: (_safe_int(x[1].get("count")), _safe_int(x[1].get("total_reach"))),
            reverse=True,
        )
        if ranked_topic_items:
            top_topic = _safe_str(ranked_topic_items[0][0])
            top_post = _safe_str(ranked_topic_items[0][1].get("representative_post"))[:20] or "暂无"
        for _, value in ranked_topic_items:
            intensity = value.get("intensity", {}) if isinstance(value.get("intensity"), Mapping) else {}
            crisis_total += _safe_int(intensity.get("危机信号"))
    else:
        ranked_topic_items = []
    rate_signal, crisis_signal = _dashboard_signal(negative_rate, crisis_total)

    lines = [
        f"# 《{product}负面舆情决策地图》",
        "",
        "## 一. 危机仪表盘",
        "| 指标 | 数值 | 信号 |",
        "|------|------|------|",
        f"| 有效文本总量 | {total} 份 | - |",
        f"| 负面率 | {negative_rate:.1%} | {rate_signal} |",
        f"| 负面趋势 | {json.dumps(trend, ensure_ascii=False)} | 按日期观察 |",
        f"| 最高烈度条数 | 危机信号 {crisis_total} 条 | {crisis_signal} |",
        f"| 最高风险帖 | {top_post} | 长文多问题帖需优先复核 |",
        "",
        f"> 一句话结论：{top_topic}是当前核心矛盾，近期负面量需按日继续观察，建议优先推进对应P0/P1问题单。",
        "",
        "## 二. 问题优先级矩阵",
    ]
    emitted = 0
    actions: list[dict[str, str]] = []
    for name, value in ranked_topic_items:
        count = _safe_int(value.get("count"))
        ratio = count / max(1, negative)
        if ratio <= 0.10:
            continue
        priority = _topic_priority(value, negative)
        action = _extract_action_parts(_safe_str(name), priority)
        actions.append(action)
        emitted += 1
        intensity = value.get("intensity", {}) if isinstance(value.get("intensity"), Mapping) else {}
        crisis = _safe_int(intensity.get("危机信号"))
        anger = _safe_int(intensity.get("愤怒"))
        complaint = _safe_int(intensity.get("抱怨"))
        post = _safe_str(value.get("representative_post"))
        lines.extend(
            [
                "",
                f"### {_priority_icon(priority)} {priority} {_safe_str(name)}",
                f"- 规模：{count}件，占负面{ratio:.1%}",
                f"- 烈度：危机{crisis}件 / 愤怒{anger}件 / 抱怨{complaint}件",
                "- 趋势：近3天新增待确认（需接入历史日粒度数据）",
                f"- 玩家原话：{post}",
                f"- 根因：{_fallback_root_cause(_safe_str(name))}",
                f"- 建议：{action['action']}；负责人：{action['owner']}；截止：{action['deadline']}",
            ]
        )
    if emitted == 0:
        lines.append("暂无可进入优先级矩阵的问题。")
    lines.extend(["", "## 三. 趋势与异常", "### 负面加速信号"])
    if isinstance(trend, Sequence) and trend:
        for row in trend:
            if isinstance(row, Mapping):
                lines.append(f"- {_safe_str(row.get('date'))}: 负面 {_safe_int(row.get('negative_count'))} 件")
    else:
        lines.append("- 暂无可解析日期，无法判断加速信号。")
    lines.extend(["", "### 高传播风险帖"])
    high_spread = [
        unit for unit in payload.get("negative_unit_samples", [])
        if isinstance(unit, Mapping)
        and _safe_int(unit.get("post_length")) > 300
        and _safe_int(unit.get("topic_count")) >= 2
    ] if isinstance(payload.get("negative_unit_samples"), Sequence) else []
    if high_spread:
        for unit in high_spread[:5]:
            lines.append(
                f"- {_safe_str(unit.get('summary'))} | 字数：{_safe_int(unit.get('post_length'))} | "
                f"涉及问题：{_safe_str(unit.get('topics'))} | 风险：被媒体引用概率高"
            )
    else:
        lines.append("- 本期无高传播风险帖。")
    lines.extend(
        [
            "",
            "## 四. 情绪压力指标",
            f"- 纯情绪宣泄：{emotion_vent}件（占有效文本{emotion_vent / max(1, total):.1%}）",
            "  → 解读：该指标反映无具体问题但情绪压力外溢的规模。",
            f"- 代肝/求组队：{social_request}件（占有效文本{social_request / max(1, total):.1%}）",
            "  → 解读：比例偏高时通常说明游戏肝度、协作门槛或单人通关压力突出。",
            f"- 附和共鸣总数：{echo_total}条",
            "  → 解读：共鸣数越高，说明问题越可能形成社交扩散。",
            "",
            "## 五. 处置建议表",
            "| 优先级 | 具体动作 | 负责团队 | 截止时间 |",
            "|--------|----------|----------|----------|",
        ]
    )
    for action in actions:
        lines.append(
            f"| {action['priority']} | {action['action']} | {action['owner']} | {action['deadline']} |"
        )
    return "\n".join(lines)


def run_negative_report_node(
    *,
    product_name: str | None,
    report_period: Mapping[str, Any] | None,
    all_units: Sequence[Mapping[str, Any]],
    negative_units: Sequence[Mapping[str, Any]],
    merged_topics: Mapping[str, Any],
    clean_records: Sequence[Mapping[str, Any]] | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """
    Third LLM call: generate the final markdown report from merged topic summary.
    """
    emotion_vent_count, social_request_count = _clean_pressure_counts(clean_records)
    echo_count = sum(_safe_int(unit.get("echo_count")) for unit in negative_units)
    samples = []
    for unit in negative_units:
        if not isinstance(unit, Mapping):
            continue
        topics = unit.get("free_topics", [])
        if isinstance(topics, Sequence) and not isinstance(topics, (str, bytes)):
            topic_text = "、".join(_safe_str(x) for x in topics if _safe_str(x))
            topic_count = len([x for x in topics if _safe_str(x)])
        else:
            topic_text = _safe_str(topics)
            topic_count = 1 if topic_text else 0
        post = _safe_str(unit.get("post_content", unit.get("content")))
        samples.append(
            {
                "summary": post[:50],
                "post_length": len(post),
                "topic_count": topic_count,
                "topics": topic_text,
            }
        )
    payload = {
        "product_name": product_name or "未命名产品",
        "date_range": _date_range_text(report_period, all_units),
        "total_units": len(all_units),
        "negative_units": len(negative_units),
        "negative_rate": round(len(negative_units) / len(all_units), 4) if all_units else 0.0,
        "negative_trend": _negative_trend(negative_units),
        "topics": dict(merged_topics),
        "emotion_pressure": {
            "emotion_vent_count": emotion_vent_count,
            "social_request_count": social_request_count,
            "echo_count": echo_count,
        },
        "negative_unit_samples": samples,
    }
    fallback_used: list[str] = []

    if llm_client is not None:
        system_prompt = (
            "你是游戏产品负面舆情决策分析师。根据结构化摘要输出 Markdown 报告。"
            "报告必须从问题清单升级为决策地图，结构固定为："
            "一. 危机仪表盘；二. 问题优先级矩阵；三. 趋势与异常；四. 情绪压力指标；五. 处置建议表。"
            "优先级规则必须硬执行：P0=烈度含危机级别或规模占负面>=15%；"
            "P1=规模占负面10%-15%或烈度以愤怒为主；P2=规模<10%且无危机烈度。"
            "核心问题只写占负面>10%的 topic；名为“其他观察”的 topic 只可作为附注，不得进入核心问题矩阵。"
            "问题标题必须具体，禁止使用产品体验问题、游戏设计问题、社区运营问题等宽泛标题。"
            "根因必须指向具体产品设计决策、技术实现或运营动作，禁止套话。"
            "建议必须包含具体动作、负责团队、截止时间。代表声音必须直接引用原文，不改写。"
        )
        user_prompt = (
            "请严格输出 Markdown，不要输出解释文字。标题为 # 《{产品名}负面舆情决策地图》。\n"
            "第一部分必须用表格：| 指标 | 数值 | 信号 |，并在表格后给一句话结论。\n"
            "第二部分每个问题格式：### 🔴 P0 / 🟠 P1 / 🟡 P2 [具体问题名]，"
            "字段包含规模、烈度、趋势、玩家原话、根因、建议。\n"
            "第三部分包含负面加速信号和高传播风险帖；无数据时明确写暂无。\n"
            "第四部分包含纯情绪宣泄、代肝/求组队、附和共鸣总数及解读。\n"
            "第五部分输出处置建议表：| 优先级 | 具体动作 | 负责团队 | 截止时间 |。\n\n"
            f"结构化摘要：{json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            text = _safe_str(_invoke_llm(llm_client, system_prompt=system_prompt, user_prompt=user_prompt))
            if text:
                return {"report_text": text, "payload": payload, "fallback_used": fallback_used}
        except Exception as exc:
            fallback_used.append(f"negative_report_llm_error:{type(exc).__name__}")
    else:
        fallback_used.append("negative_report_llm_not_configured")

    return {
        "report_text": _fallback_report(payload),
        "payload": payload,
        "fallback_used": fallback_used,
    }


__all__ = ["run_negative_report_node"]
