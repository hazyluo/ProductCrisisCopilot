from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import re
from typing import Any, Mapping, Sequence

from crisis_insight_engine.prompts.insight_prompts import (
    ISSUE_TYPE_MAPPING,
    V1_METRICS_OUTPUT_SCHEMA_TEMPLATE,
    V1_METRICS_SYSTEM_PROMPT,
    render_v1_metrics_user_prompt,
)

HIGH_RISK_TERMS: tuple[str, ...] = (
    "退款",
    "诈骗",
    "跑路",
    "维权",
    "举报",
    "卸载",
    "差评",
    "抵制",
    "315",
    "律师",
    "骗钱",
    "骗氪",
    "崩了",
    "无法登录",
    "客服不处理",
)

NEGATIVE_HINT_TERMS: tuple[str, ...] = (
    "闪退",
    "卡顿",
    "崩溃",
    "黑屏",
    "掉线",
    "封号",
    "误封",
    "充值",
    "退款",
    "扣费",
    "诈骗",
    "骗人",
    "骗钱",
    "恶心",
    "无语",
    "垃圾",
    "坑",
    "投诉",
    "维权",
    "卸载",
    "差评",
    "不处理",
)

EMOTION_TERMS: tuple[str, ...] = (
    "失望",
    "生气",
    "恶心",
    "无语",
    "后悔",
    "被坑",
    "离谱",
    "崩溃",
)

ISSUE_KEYWORDS_BOARD: dict[str, tuple[str, ...]] = {
    "产品功能问题": (
        "难用",
        "不好用",
        "流程复杂",
        "功能缩水",
        "体验差",
        "交互差",
        "任务太多",
        "太肝",
        "自动寻路",
        "寻路",
        "手动跑图",
        "跑图",
    ),
    "技术稳定性问题": ("崩溃", "闪退", "卡顿", "黑屏", "打不开", "掉线", "加载慢", "无法登录", "服务器"),
    "价格 / 付费问题": ("充值", "扣费", "退款", "会员", "收费", "太贵", "骗氪", "价格"),
    "客服 / 售后问题": ("客服", "不处理", "不回复", "售后", "工单", "申诉"),
    "内容 / 质量问题": (
        "内容少",
        "重复",
        "虚假",
        "推荐不准",
        "画质",
        "剧情",
        "建模",
        "原神",
        "洛克王国",
        "竞品",
        "不如",
    ),
    "规则 / 机制争议": ("封号", "误封", "概率", "抽卡", "机制", "公平", "外挂", "作弊", "规则"),
    "品牌信任问题": ("诈骗", "跑路", "欺骗", "割韭菜", "不诚信", "隐私", "权限", "数据安全"),
    "其他问题": (),
}

ISSUE_ROOT_CAUSE: dict[str, str] = {
    "产品功能问题": "核心流程或功能设计与用户预期不匹配，使用成本偏高。",
    "技术稳定性问题": "版本稳定性和高峰负载能力不足，导致关键链路可用性下降。",
    "价格 / 付费问题": "权益说明不清晰或计费体验不一致，引发利益损失感知。",
    "客服 / 售后问题": "服务SLA与用户诉求不匹配，问题闭环周期过长。",
    "内容 / 质量问题": "内容供给质量或差异化不足，难以支撑持续满意度。",
    "规则 / 机制争议": "规则透明度不足或一致性不足，用户对公平性产生质疑。",
    "品牌信任问题": "用户对平台诚信与安全预期下降，信任成本显著上升。",
    "其他问题": "当前文本信号不足，建议补充样本并人工复核。",
}

ROOT_CAUSE_SIGNAL_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("自动寻路", "寻路", "手动跑图", "跑图"),
        "手游玩家已习惯自动寻路和低摩擦任务推进，开放世界流程强制手动跑图后，移动成本被放大为核心体验阻力。",
    ),
    (
        ("原神", "洛克王国", "竞品", "不如", "复制"),
        "用户把产品直接放到原神、洛克王国等同类开放世界/社交游戏中比较，当前在内容完成度、差异化卖点或上线节奏上没有形成明显优势，因而产生对比劣势。",
    ),
    (
        ("新手", "引导", "教学", "第一关", "前期"),
        "前期引导和难度曲线没有按手游用户的低门槛预期拆解，导致新玩家在理解成本和早期挫败感上过早流失。",
    ),
    (
        ("直售", "398", "太贵", "氪金", "抽卡", "付费", "月卡"),
        "商业化结构与玩家熟悉的抽卡/小额付费心智不一致，直购价格感知偏高，削弱了尝试付费的冲动。",
    ),
    (
        ("剧情", "文案", "对话", "重复", "无聊"),
        "剧情和对话信息密度控制不足，主线推进被冗余文本打断，降低了玩家对内容节奏的耐受度。",
    ),
)

ISSUE_BUSINESS_IMPACT: dict[str, str] = {
    "产品功能问题": "影响留存和功能使用深度，可能拉低活跃与转化。",
    "技术稳定性问题": "直接影响可用性与复访意愿，可能触发集中差评。",
    "价格 / 付费问题": "影响付费转化与退款率，放大利益损失型舆情。",
    "客服 / 售后问题": "延长负面反馈生命周期，提升二次传播概率。",
    "内容 / 质量问题": "降低口碑与推荐意愿，影响自然增长。",
    "规则 / 机制争议": "引发公平争议与社群对立，提升扩散风险。",
    "品牌信任问题": "影响品牌资产与潜在用户决策，风险外溢周期更长。",
    "其他问题": "业务影响暂不明确，需结合更多上下文确认。",
}

ISSUE_SEVERITY_MAP: dict[str, float] = {
    "产品功能问题": 0.4,
    "技术稳定性问题": 0.7,
    "价格 / 付费问题": 1.0,
    "客服 / 售后问题": 0.6,
    "内容 / 质量问题": 0.3,
    "规则 / 机制争议": 0.6,
    "品牌信任问题": 0.8,
    "其他问题": 0.2,
}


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


def _parse_datetime_any(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = _safe_str(value)
        if not text:
            return None
        if re.fullmatch(r"-?\d+(\.\d+)?", text):
            number = float(text)
            seconds = number / 1000.0 if abs(number) >= 1e12 else number
            try:
                return datetime.fromtimestamp(seconds, tz=timezone.utc)
            except (ValueError, OSError, OverflowError):
                return None
        normalized = text.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError:
            return None

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_sentiment(value: Any) -> str:
    label = _safe_str(value).lower()
    if label in {"negative", "neg", "label_0", "0"}:
        return "negative"
    if label in {"positive", "pos", "label_1", "1"}:
        return "positive"
    if label in {"neutral", "neu"}:
        return "neutral"
    return label or "unknown"


def _contains_any(text: str, words: Sequence[str]) -> bool:
    return any(word in text for word in words)


def _split_keywords(value: str) -> list[str]:
    if not value:
        return []
    parts = re.split(r"[|,，、;；\s]+", value)
    return [p.strip() for p in parts if p.strip()]


def _engagement_score(comment: Mapping[str, Any]) -> int:
    likes = max(_safe_int(comment.get("like_count", comment.get("likes"))), 0)
    replies = max(
        _safe_int(
            comment.get("reply_count", comment.get("comment_count", comment.get("comments")))
        ),
        0,
    )
    shares = max(_safe_int(comment.get("share_count", comment.get("shares", comment.get("share")))), 0)
    return likes + replies * 2 + shares * 3


def _guess_issue_from_text(text: str) -> str:
    normalized = _safe_str(text).replace(" ", "")
    if not normalized:
        return "其他问题"

    best_issue = "其他问题"
    best_hits = 0
    for issue, keywords in ISSUE_KEYWORDS_BOARD.items():
        hit_count = sum(1 for kw in keywords if kw and kw in normalized)
        if hit_count > best_hits:
            best_issue = issue
            best_hits = hit_count
    return best_issue


def _infer_root_cause(issue: str, rows: Sequence[Mapping[str, Any]], keywords: Sequence[str]) -> str:
    evidence_text = " ".join(
        [_safe_str(issue), *[_safe_str(x) for x in keywords], *[_safe_str(row.get("content")) for row in rows]]
    )
    matched_causes: list[str] = []
    for triggers, cause in ROOT_CAUSE_SIGNAL_RULES:
        if any(trigger in evidence_text for trigger in triggers):
            matched_causes.append(cause)

    if matched_causes:
        return "；".join(dict.fromkeys(matched_causes))
    return ISSUE_ROOT_CAUSE.get(issue, ISSUE_ROOT_CAUSE["其他问题"])


def _map_issue_type(raw_issue: str, content: str) -> tuple[str, str]:
    normalized = _safe_str(raw_issue)
    if normalized:
        mapped = ISSUE_TYPE_MAPPING.get(normalized, normalized)
        if mapped in ISSUE_SEVERITY_MAP:
            return mapped, "基于输入 issue_type 映射"

        guessed = _guess_issue_from_text(normalized + " " + content)
        if guessed != "其他问题":
            return guessed, "基于 issue_type 语义映射，建议人工复核"

    return _guess_issue_from_text(content), "基于文本语义判断，建议人工复核"


def _estimate_negative(comment: Mapping[str, Any]) -> bool:
    sentiment = _normalize_sentiment(comment.get("sentiment_label", comment.get("sentiment")))
    if sentiment in {"negative", "positive", "neutral"}:
        return sentiment == "negative"

    keyword_hit = _safe_str(comment.get("keyword_hit", comment.get("matched_keywords")))
    content = _safe_str(comment.get("content"))
    normalized = content.replace(" ", "")
    if _contains_any(keyword_hit, HIGH_RISK_TERMS):
        return True
    return _contains_any(normalized, NEGATIVE_HINT_TERMS)


def _is_high_risk(comment: Mapping[str, Any]) -> bool:
    keyword_hit = _safe_str(comment.get("keyword_hit", comment.get("matched_keywords")))
    content = _safe_str(comment.get("content"))
    probe = f"{keyword_hit}|{content}".replace(" ", "")
    return _contains_any(probe, HIGH_RISK_TERMS)


def _determine_negative_ratio_basis(records: Sequence[Mapping[str, Any]]) -> str:
    total = len(records)
    if total == 0:
        return "暂无数据"
    with_sentiment = 0
    for record in records:
        if _safe_str(record.get("sentiment_label", record.get("sentiment"))):
            with_sentiment += 1

    if with_sentiment == total:
        return "基于 sentiment_label 统计"
    if with_sentiment > 0:
        return "基于 sentiment_label，缺失部分按关键词命中估算"
    return "基于关键词命中估算"


def _default_metrics_template() -> dict[str, Any]:
    payload = deepcopy(V1_METRICS_OUTPUT_SCHEMA_TEMPLATE)
    payload["platforms"] = []
    payload["issues"] = []
    payload["keywords"] = []
    payload["representative_comments"] = []
    payload["trend"]["series"] = []
    payload["actions"]["short_term_1_3_days"] = []
    payload["actions"]["mid_term_1_2_weeks"] = []
    payload["actions"]["long_term_over_1_month"] = []
    payload["v2_gaps"] = []
    return payload


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = _safe_str(raw)
    if not text:
        return None
    match = re.search(r"\{[\s\S]*\}", text)
    candidate = match.group(0) if match else text
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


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


def _merge_dict(base: dict[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in incoming.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge_dict(base[key], value)  # type: ignore[index]
        else:
            base[key] = value
    return base


def _normalize_comment_record(record: Mapping[str, Any], index: int) -> dict[str, Any]:
    comment_id = _safe_str(record.get("comment_id", record.get("id", record.get("platform_content_id")))) or str(index)
    platform = _safe_str(record.get("platform")).lower() or "unknown"
    content = _safe_str(record.get("content", record.get("text", record.get("text_clean"))))
    time_value = record.get("time", record.get("publish_time", record.get("crawl_time")))
    time_text = _safe_str(time_value)
    keyword_hit = _safe_str(record.get("keyword_hit", record.get("matched_keywords")))
    issue_type = _safe_str(record.get("issue_type", record.get("primary_issue")))
    sentiment_label = _safe_str(record.get("sentiment_label", record.get("sentiment")))

    return {
        "comment_id": comment_id,
        "platform": platform,
        "time": time_text,
        "content": content,
        "like_count": _safe_int(record.get("like_count", record.get("likes"))),
        "reply_count": _safe_int(record.get("reply_count", record.get("comment_count", record.get("comments")))),
        "share_count": _safe_int(record.get("share_count", record.get("shares", record.get("share")))),
        "keyword_hit": keyword_hit,
        "issue_type": issue_type,
        "sentiment_label": sentiment_label,
    }


def _normalize_payload(
    payload: Mapping[str, Any] | None,
    *,
    product_name: str | None,
    report_period: Mapping[str, Any] | None,
    source_platforms: Sequence[str] | None,
    comments: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        merged.update(dict(payload))

    if product_name is not None:
        merged["product_name"] = product_name
    if report_period is not None:
        merged["report_period"] = dict(report_period)
    if source_platforms is not None:
        merged["source_platforms"] = list(source_platforms)
    if comments is not None:
        merged["comments"] = list(comments)

    raw_comments = merged.get("comments") if isinstance(merged.get("comments"), Sequence) else []
    normalized_comments: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_comments, start=1):
        if isinstance(item, Mapping):
            normalized_comments.append(_normalize_comment_record(item, idx))
    merged["comments"] = normalized_comments

    product = _safe_str(merged.get("product_name"))
    if not product:
        product = "未命名产品"
    merged["product_name"] = product

    if not isinstance(merged.get("source_platforms"), Sequence):
        merged["source_platforms"] = []
    if not merged["source_platforms"]:
        platforms = sorted({c["platform"] for c in normalized_comments if c["platform"]})
        merged["source_platforms"] = platforms

    period = merged.get("report_period")
    if not isinstance(period, Mapping):
        period = {}
    start = _safe_str(period.get("start"))
    end = _safe_str(period.get("end"))
    if not start or not end:
        parsed_times = [_parse_datetime_any(c.get("time")) for c in normalized_comments]
        parsed_times = [x for x in parsed_times if x is not None]
        if parsed_times:
            start = start or min(parsed_times).date().isoformat()
            end = end or max(parsed_times).date().isoformat()
    merged["report_period"] = {"start": start, "end": end}

    return merged


def _calc_kpis(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    negative_flags: list[bool] = [_estimate_negative(r) for r in records]
    negative_count = sum(1 for x in negative_flags if x)
    negative_ratio = round(negative_count / total, 4) if total > 0 else 0.0

    high_risk_count = 0
    for record, is_neg in zip(records, negative_flags):
        if is_neg and _is_high_risk(record):
            high_risk_count += 1

    issue_counter: Counter[str] = Counter()
    for record, is_neg in zip(records, negative_flags):
        if not is_neg:
            continue
        issue, _ = _map_issue_type(_safe_str(record.get("issue_type")), _safe_str(record.get("content")))
        issue_counter[issue] += 1

    if negative_count > 0:
        top3_sum = sum(count for _, count in issue_counter.most_common(3))
        top3_ratio = round(top3_sum / negative_count, 4)
    else:
        top3_ratio = 0.0

    return {
        "total_comments": total,
        "negative_comments": negative_count,
        "negative_ratio": negative_ratio,
        "negative_ratio_basis": _determine_negative_ratio_basis(records),
        "high_risk_comments": high_risk_count,
        "top3_issue_concentration": top3_ratio,
    }


def _calc_trend(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    parsed_rows: list[tuple[datetime, bool, str]] = []
    for row in records:
        dt = _parse_datetime_any(row.get("time"))
        if dt is None:
            continue
        is_negative = _estimate_negative(row)
        parsed_rows.append((dt, is_negative, _safe_str(row.get("issue_type"))))

    if not parsed_rows:
        return {
            "has_time_field": False,
            "granularity": "day",
            "series": [],
            "trend_type": "暂无数据",
            "peak_time": None,
            "peak_reason_hypothesis": "当前数据缺少时间字段，无法判断舆情趋势。建议后续采集评论发布时间，以支持峰值识别和危机预警。",
            "interpretation_120_180": (
                "当前样本未提供可解析的发布时间字段，无法判断负面声量是突然爆发还是持续累积，"
                "也无法定位触发点与发酵节奏。建议补充标准化时间戳并按小时/天做连续监控，"
                "再结合问题类别变化评估是否需要即时升级响应。"
            ),
        }

    bucket_neg: dict[str, int] = defaultdict(int)
    bucket_issue: dict[str, Counter[str]] = defaultdict(Counter)
    for dt, is_negative, issue_raw in parsed_rows:
        bucket = dt.date().isoformat()
        if is_negative:
            bucket_neg[bucket] += 1
            issue, _ = _map_issue_type(issue_raw, issue_raw)
            bucket_issue[bucket][issue] += 1

    series = [{"time_bucket": k, "negative_count": bucket_neg[k]} for k in sorted(bucket_neg.keys())]
    counts = [row["negative_count"] for row in series]

    trend_type = "平稳型"
    if len(counts) >= 2:
        max_count = max(counts)
        mean_count = sum(counts) / len(counts)
        first = counts[0]
        last = counts[-1]

        if max_count >= max(3, mean_count * 2.0):
            trend_type = "单点爆发型"
        elif first > 0 and last >= first * 1.5:
            trend_type = "阶梯上升型"
        elif len(counts) >= 3 and counts[-1] > counts[0] and max_count < mean_count * 2.0:
            trend_type = "慢性累积型"

    peak_time = None
    peak_reason = "暂无数据"
    if series:
        peak_row = max(series, key=lambda x: x["negative_count"])
        peak_time = peak_row["time_bucket"]
        top_issue = bucket_issue[peak_time].most_common(1)
        if top_issue:
            peak_reason = f"{peak_time} 的负面峰值主要由 {top_issue[0][0]} 相关反馈驱动。"
        else:
            peak_reason = f"{peak_time} 出现负面峰值，但问题类型信号不足。"

    needs_immediate = "建议立即介入" if (counts and max(counts) >= 5) else "建议保持监控并按SLA响应"
    interpretation = (
        f"本周期负面声量趋势判定为{trend_type}。从按日统计看，"
        f"峰值出现在 {peak_time or '暂无数据'}，{peak_reason}。"
        f"当前更像{'突发舆情' if trend_type == '单点爆发型' else '持续累积'}路径，"
        f"{needs_immediate}；同时建议结合版本发布、公告节点和客服工单时间做触发点复核。"
    )

    return {
        "has_time_field": True,
        "granularity": "day",
        "series": series,
        "trend_type": trend_type,
        "peak_time": peak_time,
        "peak_reason_hypothesis": peak_reason,
        "interpretation_120_180": interpretation,
    }


def _platform_role_default(platform: str) -> str:
    p = platform.lower()
    if p in {"weibo", "douyin", "kuaishou", "bilibili"}:
        return "扩散平台"
    if p in {"xhs", "xiaohongshu", "zhihu", "tieba", "forum"}:
        return "避坑平台"
    if p in {"appstore", "应用商店", "ios", "android"}:
        return "评分平台"
    if p in {"qq", "qq群", "discord", "telegram"}:
        return "维权平台"
    return "发酵平台"


def _calc_platforms(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    per_platform: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "negative": 0, "high_risk": 0})
    negative_events: list[tuple[datetime | None, int, str]] = []

    for idx, row in enumerate(records):
        platform = _safe_str(row.get("platform")).lower() or "unknown"
        per_platform[platform]["total"] += 1

        is_negative = _estimate_negative(row)
        if is_negative:
            per_platform[platform]["negative"] += 1
            dt = _parse_datetime_any(row.get("time"))
            negative_events.append((dt, idx, platform))
            if _is_high_risk(row):
                per_platform[platform]["high_risk"] += 1

    first_platform = None
    if negative_events:
        negative_events.sort(key=lambda x: (x[0] if x[0] else datetime.max.replace(tzinfo=timezone.utc), x[1]))
        first_platform = negative_events[0][2]

    ferment_platform = None
    if per_platform:
        ferment_platform = max(per_platform.keys(), key=lambda p: per_platform[p]["negative"])

    rows: list[dict[str, Any]] = []
    for platform in sorted(per_platform.keys()):
        total = per_platform[platform]["total"]
        negative = per_platform[platform]["negative"]
        high_risk = per_platform[platform]["high_risk"]
        ratio = round(negative / total, 4) if total > 0 else 0.0

        if platform == first_platform:
            role = "首发平台"
        elif platform == ferment_platform and negative > 0:
            role = "发酵平台"
        else:
            role = _platform_role_default(platform)

        risk_note = (
            f"负面占比 {ratio:.1%}，高风险评论 {high_risk} 条。"
            if total > 0
            else "暂无数据"
        )
        rows.append(
            {
                "platform": platform,
                "total_comments": total,
                "negative_comments": negative,
                "negative_ratio": ratio,
                "high_risk_comments": high_risk,
                "role": role,
                "risk_note": risk_note,
            }
        )
    return rows


def _calc_issues(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    negative_rows = [r for r in records if _estimate_negative(r)]
    total = len(negative_rows)
    if total == 0:
        return []

    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    basis_used: dict[str, Counter[str]] = defaultdict(Counter)
    for row in negative_rows:
        mapped_issue, basis = _map_issue_type(_safe_str(row.get("issue_type")), _safe_str(row.get("content")))
        buckets[mapped_issue].append(row)
        basis_used[mapped_issue][basis] += 1

    issue_rows: list[dict[str, Any]] = []
    for issue, rows in sorted(buckets.items(), key=lambda x: len(x[1]), reverse=True):
        count = len(rows)
        ratio = round(count / total, 4)

        kw_counter: Counter[str] = Counter()
        for row in rows:
            kw_list = _split_keywords(_safe_str(row.get("keyword_hit")))
            if not kw_list:
                for kw in ISSUE_KEYWORDS_BOARD.get(issue, ()):
                    if kw and kw in _safe_str(row.get("content")):
                        kw_counter[kw] += 1
            else:
                for kw in kw_list:
                    kw_counter[kw] += 1

        ranked_rows = sorted(
            rows,
            key=lambda r: (
                1 if _is_high_risk(r) else 0,
                _engagement_score(r),
                len(_safe_str(r.get("content"))),
            ),
            reverse=True,
        )
        representative_comment_ids = [str(r.get("comment_id")) for r in ranked_rows[:2]]
        basis = basis_used[issue].most_common(1)[0][0]

        issue_rows.append(
            {
                "issue_type": issue,
                "count": count,
                "ratio": ratio,
                "keywords": [kw for kw, _ in kw_counter.most_common(5)],
                "representative_comment_ids": representative_comment_ids,
                "root_cause_hypothesis": _infer_root_cause(
                    issue,
                    rows,
                    [kw for kw, _ in kw_counter.most_common(5)],
                ),
                "business_impact": ISSUE_BUSINESS_IMPACT.get(issue, ISSUE_BUSINESS_IMPACT["其他问题"]),
                "classification_basis": basis,
            }
        )

    return issue_rows


def _infer_keyword_category(keyword: str) -> str:
    if keyword in HIGH_RISK_TERMS:
        return "高风险词"
    if keyword in EMOTION_TERMS:
        return "情绪词"
    return "问题词"


def _keyword_related_issue(keyword: str) -> str:
    for issue, words in ISSUE_KEYWORDS_BOARD.items():
        if keyword in words:
            return issue
    if keyword in HIGH_RISK_TERMS:
        return "品牌信任问题"
    return "其他问题"


def _calc_keywords(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    for row in records:
        if not _estimate_negative(row):
            continue
        keyword_hit = _safe_str(row.get("keyword_hit"))
        from_hit = _split_keywords(keyword_hit)
        if from_hit:
            for kw in from_hit:
                counter[kw] += 1

        content = _safe_str(row.get("content"))
        for kw in set(HIGH_RISK_TERMS + EMOTION_TERMS + NEGATIVE_HINT_TERMS):
            if kw and kw in content:
                counter[kw] += 1

    rows: list[dict[str, Any]] = []
    for kw, count in counter.most_common(30):
        category = _infer_keyword_category(kw)
        if category == "高风险词":
            risk = "涉及利益或信任损失，建议优先处理。"
        elif category == "情绪词":
            risk = "情绪表达易扩散，可能放大传播影响。"
        else:
            risk = "对应可排查问题信号，可用于定位修复。"

        rows.append(
            {
                "keyword": kw,
                "count": count,
                "category": category,
                "related_issue": _keyword_related_issue(kw),
                "risk_explanation": risk,
            }
        )
    return rows


def _calc_representative_comments(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    negatives = [r for r in records if _estimate_negative(r)]
    ranked = sorted(
        negatives,
        key=lambda r: (
            1 if _is_high_risk(r) else 0,
            _engagement_score(r),
            len(_safe_str(r.get("content"))),
        ),
        reverse=True,
    )

    rows: list[dict[str, Any]] = []
    for row in ranked[:8]:
        issue, _ = _map_issue_type(_safe_str(row.get("issue_type")), _safe_str(row.get("content")))
        risk_note = "可能触发维权/信任外溢" if _is_high_risk(row) else "可能造成口碑扩散"
        rows.append(
            {
                "comment_id": _safe_str(row.get("comment_id")),
                "platform": _safe_str(row.get("platform")),
                "time": _safe_str(row.get("time")),
                "content": _safe_str(row.get("content")),
                "analysis": f"这条评论反映的问题是{issue}，风险在于{risk_note}。",
            }
        )
    return rows


def _severity_for_issue(issue: str) -> float:
    normalized = _safe_str(issue)
    if not normalized:
        return 0.2

    if "账号" in normalized or "封禁" in normalized:
        return 1.0
    if "充值" in normalized or "退款" in normalized:
        return 1.0
    if "隐私" in normalized or "权限" in normalized:
        return 0.8
    if "bug" in normalized.lower() or any(x in normalized for x in ("崩溃", "闪退", "卡顿", "性能", "无法登录", "服务器")):
        return 0.7
    if "客服" in normalized or "回应" in normalized:
        return 0.6
    if "外挂" in normalized or "公平" in normalized:
        return 0.6
    if "概率" in normalized or "抽卡" in normalized:
        return 0.5
    if "广告" in normalized or "商业化" in normalized:
        return 0.45
    if "活动" in normalized or "太肝" in normalized:
        return 0.4
    if "内容" in normalized or "质量" in normalized:
        return 0.3

    if normalized in ISSUE_SEVERITY_MAP:
        return ISSUE_SEVERITY_MAP[normalized]
    mapped = ISSUE_TYPE_MAPPING.get(normalized)
    if mapped and mapped in ISSUE_SEVERITY_MAP:
        return ISSUE_SEVERITY_MAP[mapped]
    return 0.2


def _calc_risk_scoring(
    records: Sequence[Mapping[str, Any]],
    issue_rows: Sequence[Mapping[str, Any]],
    kpis: Mapping[str, Any],
) -> dict[str, Any]:
    total_comments = _safe_int(kpis.get("total_comments"))
    negative_comments = _safe_int(kpis.get("negative_comments"))
    negative_ratio = _safe_float(kpis.get("negative_ratio"))

    emotion_score = min(45.0, negative_ratio * 45.0)

    severity_score = 0.0
    if negative_comments > 0 and issue_rows:
        for row in issue_rows:
            ratio = _safe_float(row.get("ratio"))
            issue_name = _safe_str(row.get("issue_type"))
            severity_score += ratio * _severity_for_issue(issue_name) * 35.0
    severity_score = min(35.0, severity_score)

    top_share = 0.0
    if issue_rows:
        top_share = max(_safe_float(x.get("ratio")) for x in issue_rows)
    if top_share >= 0.6:
        concentration_score = 10.0
    elif top_share >= 0.4:
        concentration_score = 7.0
    elif top_share >= 0.25:
        concentration_score = 4.0
    else:
        concentration_score = 2.0 if issue_rows else 0.0

    volume_score = min(10.0, (math.log10(total_comments + 1) / 3.0 * 10.0) if total_comments > 0 else 0.0)

    total_score = round(min(100.0, emotion_score + severity_score + concentration_score + volume_score), 1)
    if total_score >= 80:
        level = "紧急"
    elif total_score >= 60:
        level = "高危"
    elif total_score >= 40:
        level = "中危"
    else:
        level = "低危"

    drivers: list[str] = []
    if emotion_score >= 20:
        drivers.append(f"情感维度得分 {emotion_score:.1f}，负面占比达到 {negative_ratio:.1%}。")
    if severity_score >= 18:
        drivers.append(f"问题严重度得分 {severity_score:.1f}，高严重问题占比较高。")
    if concentration_score >= 7:
        drivers.append(f"问题集中度得分 {concentration_score:.1f}，存在单点问题聚集风险。")
    if volume_score >= 6:
        drivers.append(f"评论量得分 {volume_score:.1f}，声量基础已具备扩散条件。")

    controllable: list[str] = []
    high_risk = _safe_int(kpis.get("high_risk_comments"))
    if total_comments > 0 and high_risk / total_comments <= 0.2:
        controllable.append("高风险词评论占比仍可控，可通过快速回应压缩扩散窗口。")
    if issue_rows and _safe_float(issue_rows[0].get("ratio")) >= 0.4:
        controllable.append("问题较集中，修复路径相对明确，适合优先级聚焦处理。")
    if not controllable:
        controllable.append("当前缺少充分可控信号，建议提升监测粒度并缩短响应时延。")

    confidence_note = "样本充分，评分可信度中等。"
    if total_comments < 20:
        confidence_note = "样本量较小，评分波动可能较大。"

    return {
        "emotion_score_45": round(emotion_score, 2),
        "issue_severity_score_35": round(severity_score, 2),
        "concentration_score_10": round(concentration_score, 2),
        "volume_score_10": round(volume_score, 2),
        "total_score_100": total_score,
        "risk_level": level,
        "drivers": drivers,
        "controllable_factors": controllable,
        "confidence_note": confidence_note,
    }


def _calc_data_quality(records: Sequence[Mapping[str, Any]], fallback_used: list[str]) -> dict[str, Any]:
    total = len(records)
    fields_to_check = (
        "time",
        "like_count",
        "reply_count",
        "share_count",
        "keyword_hit",
        "issue_type",
        "sentiment_label",
    )
    missing_fields: list[str] = []
    notes: list[str] = []
    for field in fields_to_check:
        missing = 0
        for row in records:
            value = row.get(field)
            if value is None or _safe_str(value) == "":
                missing += 1
        if total > 0 and missing == total:
            missing_fields.append(field)
        elif total > 0 and missing / total >= 0.5:
            notes.append(f"{field} 缺失比例较高（{missing}/{total}）。")

    if "time" in missing_fields:
        notes.append("当前数据缺少时间字段，无法稳定判断趋势峰值。")
    if "sentiment_label" in missing_fields:
        notes.append("缺少情感标签，负面占比基于关键词命中估算。")

    low_confidence = total < 20 or ("time" in missing_fields and "sentiment_label" in missing_fields)
    return {
        "missing_fields": missing_fields,
        "insufficient_data_notes": notes,
        "low_confidence": low_confidence,
        "fallback_used": fallback_used,
    }


def _build_actions(kpis: Mapping[str, Any], issue_rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, str]]]:
    top_issue = _safe_str(issue_rows[0].get("issue_type")) if issue_rows else "暂无数据"
    high_risk = _safe_int(kpis.get("high_risk_comments"))

    short_term = [
        {
            "action": f"围绕 {top_issue} 发布统一回应口径，并在高互动评论下置顶说明。",
            "owner": "运营 + 客服",
            "priority": "P0",
            "expected_impact": "缩短负面扩散窗口，降低重复投诉。",
            "required_data": "近24小时高互动评论列表、客服工单主题分布。",
        },
        {
            "action": "对包含退款/维权/举报等高风险词评论建立人工优先处理队列。",
            "owner": "客服",
            "priority": "P0",
            "expected_impact": "减少利益损失型舆情升级。",
            "required_data": f"高风险评论明细（当前识别 {high_risk} 条）。",
        },
    ]

    mid_term = [
        {
            "action": f"将 {top_issue} 相关反馈拆解为可执行修复项并进入双周排期。",
            "owner": "产品 + 技术",
            "priority": "P1",
            "expected_impact": "降低同类问题复发率，改善负面占比。",
            "required_data": "问题场景复现日志、版本变更记录、平台分布统计。",
        },
        {
            "action": "补充FAQ与客服标准话术，明确退款/补偿/处理时限。",
            "owner": "客服 + 运营",
            "priority": "P1",
            "expected_impact": "提升一次响应解决率。",
            "required_data": "历史工单闭环时长、用户常见问题Top10。",
        },
    ]

    long_term = [
        {
            "action": "建立关键词预警与平台分级响应机制（首发/发酵/扩散）。",
            "owner": "数据 + 运营",
            "priority": "P1",
            "expected_impact": "提前识别舆情峰值并标准化响应。",
            "required_data": "连续时间序列、平台互动指标、告警阈值历史。",
        },
        {
            "action": "形成固定周报机制，沉淀问题类型与修复闭环追踪。",
            "owner": "产品运营",
            "priority": "P2",
            "expected_impact": "持续优化产品决策与跨团队协作效率。",
            "required_data": "每周问题归因、修复状态、口碑变化趋势。",
        },
    ]

    return {
        "short_term_1_3_days": short_term,
        "mid_term_1_2_weeks": mid_term,
        "long_term_over_1_month": long_term,
    }


def _build_v2_gaps(data_quality: Mapping[str, Any]) -> list[str]:
    gaps = [
        "情绪强度识别",
        "用户分层（新用户/老用户/付费用户）",
        "时间序列预警",
        "自动聚类与主题漂移检测",
        "评论去重与跨平台合并",
        "KOL识别与传播链路分析",
        "竞品对比看板",
    ]
    missing_fields = data_quality.get("missing_fields", [])
    if "time" in missing_fields:
        gaps.append("补充标准化发布时间采集")
    if "sentiment_label" in missing_fields:
        gaps.append("补充情感标签模型或人工抽样标注")
    return list(dict.fromkeys(gaps))


def _apply_analysis_scope_overrides(
    metrics: dict[str, Any],
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    scope_raw = payload.get("analysis_scope")
    if not isinstance(scope_raw, Mapping):
        return metrics

    scope = dict(scope_raw)
    kpis = metrics.get("kpis")
    if not isinstance(kpis, dict):
        return metrics

    total = _safe_int(scope.get("clean_comments", scope.get("source_comments", 0)))
    negative = _safe_int(scope.get("negative_comments", scope.get("negative_comments_for_issue", 0)))
    if total <= 0 and negative > 0:
        total = negative
    if total <= 0:
        return metrics

    negative = max(0, min(negative, total))
    kpis["total_comments"] = total
    kpis["negative_comments"] = negative
    kpis["negative_ratio"] = round(negative / total, 4)
    kpis["negative_ratio_basis"] = "基于topic预摘要前源样本统计"

    top3 = scope.get("top3_issue_concentration")
    if top3 is not None:
        kpis["top3_issue_concentration"] = max(0.0, min(1.0, _safe_float(top3)))

    meta = metrics.get("meta")
    if isinstance(meta, dict):
        meta["sample_size"] = total
        meta["analysis_scope"] = scope

    dq = metrics.get("data_quality")
    if isinstance(dq, dict):
        dq["analysis_sample_size"] = total
        notes = dq.get("insufficient_data_notes")
        if not isinstance(notes, list):
            notes = []
            dq["insufficient_data_notes"] = notes
        note = "KPI已使用topic预摘要前的源样本统计覆盖。"
        if note not in notes:
            notes.append(note)

    issue_rows = metrics.get("issues")
    parsed_issue_rows = [x for x in issue_rows if isinstance(x, Mapping)] if isinstance(issue_rows, Sequence) else []
    metrics["risk_scoring"] = _calc_risk_scoring([], parsed_issue_rows, kpis)
    return metrics


def _build_fallback_metrics(payload: Mapping[str, Any], *, reason: str | None = None) -> dict[str, Any]:
    records = payload.get("comments")
    if not isinstance(records, Sequence):
        records = []
    records = [x for x in records if isinstance(x, Mapping)]

    fallback_used: list[str] = []
    fallback_used.append("metrics_llm_fallback" if reason else "metrics_llm_not_configured")
    if reason:
        fallback_used.append(f"metrics_llm_error:{reason}")

    kpis = _calc_kpis(records)
    trend = _calc_trend(records)
    platforms = _calc_platforms(records)
    issues = _calc_issues(records)
    keywords = _calc_keywords(records)
    representative_comments = _calc_representative_comments(records)
    risk_scoring = _calc_risk_scoring(records, issues, kpis)

    output = _default_metrics_template()
    output["meta"] = {
        "product_name": _safe_str(payload.get("product_name")) or "未命名产品",
        "report_period": dict(payload.get("report_period", {})),
        "sample_size": len(records),
        "note": "本结果由本地规则引擎生成。",
    }
    output["kpis"] = kpis
    output["trend"] = trend
    output["platforms"] = platforms
    output["issues"] = issues
    output["keywords"] = keywords
    output["representative_comments"] = representative_comments
    output["risk_scoring"] = risk_scoring
    output["actions"] = _build_actions(kpis, issues)
    output["data_quality"] = _calc_data_quality(records, fallback_used=fallback_used)
    output["v2_gaps"] = _build_v2_gaps(output["data_quality"])
    return output


def run_report_summary_node(
    payload: Mapping[str, Any] | None = None,
    *,
    product_name: str | None = None,
    report_period: Mapping[str, Any] | None = None,
    source_platforms: Sequence[str] | None = None,
    comments: Sequence[Mapping[str, Any]] | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """
    Build V1 report metrics JSON.

    If llm_client is provided, tries LLM first; otherwise falls back to local deterministic logic.
    """
    normalized_payload = _normalize_payload(
        payload,
        product_name=product_name,
        report_period=report_period,
        source_platforms=source_platforms,
        comments=comments,
    )

    if llm_client is None:
        return _apply_analysis_scope_overrides(
            _build_fallback_metrics(normalized_payload, reason=None),
            normalized_payload,
        )

    try:
        user_prompt = render_v1_metrics_user_prompt(normalized_payload)
        raw = _invoke_llm(llm_client, system_prompt=V1_METRICS_SYSTEM_PROMPT, user_prompt=user_prompt)
        parsed = _extract_json_object(raw)
        if not parsed:
            raise ValueError("llm response is not valid json")

        merged = _merge_dict(_default_metrics_template(), parsed)
        fallback_used = merged.get("data_quality", {}).get("fallback_used")
        if not isinstance(fallback_used, list):
            fallback_used = []
        merged["data_quality"]["fallback_used"] = fallback_used
        return _apply_analysis_scope_overrides(merged, normalized_payload)
    except Exception as exc:
        return _apply_analysis_scope_overrides(
            _build_fallback_metrics(normalized_payload, reason=type(exc).__name__),
            normalized_payload,
        )
