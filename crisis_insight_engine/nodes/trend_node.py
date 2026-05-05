from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from data_processor.time_window import parse_datetime_any

NEGATIVE_HINTS: tuple[str, ...] = (
    "崩溃",
    "闪退",
    "卡顿",
    "黑屏",
    "掉线",
    "封号",
    "退款",
    "投诉",
    "维权",
    "诈骗",
    "骗钱",
    "无语",
    "卸载",
)


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_sentiment(value: Any) -> str:
    text = _safe_str(value).lower()
    if text in {"negative", "neg", "label_0", "0"}:
        return "negative"
    if text in {"positive", "pos", "label_1", "1"}:
        return "positive"
    if text in {"neutral", "neu"}:
        return "neutral"
    return text or "unknown"


def _is_negative(record: Mapping[str, Any]) -> bool:
    sentiment = _normalize_sentiment(record.get("sentiment", record.get("sentiment_label")))
    if sentiment in {"negative", "positive", "neutral"}:
        return sentiment == "negative"

    content = _safe_str(record.get("content", record.get("text", record.get("text_clean")))).replace(" ", "")
    return any(kw in content for kw in NEGATIVE_HINTS)


def _extract_time(record: Mapping[str, Any]) -> datetime | None:
    for key in ("time", "publish_time", "crawl_time", "created_at", "create_time"):
        dt = parse_datetime_any(record.get(key))
        if dt is not None:
            return dt
    return None


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _detect_trend_type(negative_counts: list[int]) -> str:
    if not negative_counts:
        return "暂无数据"
    if len(negative_counts) < 2:
        return "平稳型"

    max_count = max(negative_counts)
    mean_count = sum(negative_counts) / len(negative_counts)
    first = negative_counts[0]
    last = negative_counts[-1]

    if max_count >= max(3, mean_count * 2.0):
        return "单点爆发型"
    if first > 0 and last >= first * 1.5:
        return "阶梯上升型"
    if len(negative_counts) >= 3 and last > first and max_count < mean_count * 2.0:
        return "慢性累积型"
    return "平稳型"


def run_trend_node(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """
    Build day-level trend summary for sentiment records.
    """
    fallback_used: list[str] = []
    daily_total: dict[str, int] = defaultdict(int)
    daily_negative: dict[str, int] = defaultdict(int)
    with_time = 0

    for row in records:
        dt = _extract_time(row)
        if dt is None:
            continue
        with_time += 1
        day_key = _to_utc(dt).date().isoformat()
        daily_total[day_key] += 1
        if _is_negative(row):
            daily_negative[day_key] += 1

    if with_time == 0:
        fallback_used.append("trend_missing_time")
        return {
            "has_time_field": False,
            "granularity": "day",
            "series": [],
            "trend_type": "暂无数据",
            "peak_time": None,
            "peak_negative_count": 0,
            "trigger_hint": "当前数据缺少时间字段，建议补充发布时间以支持趋势判断。",
            "interpretation": "无法判断负面声量是爆发还是累积，建议补采时间字段后重跑趋势分析。",
            "stats": {
                "input_total": len(records),
                "with_time": 0,
                "negative_total": 0,
            },
            "fallback_used": fallback_used,
        }

    series: list[dict[str, Any]] = []
    for day in sorted(daily_total.keys()):
        total = daily_total[day]
        neg = daily_negative.get(day, 0)
        ratio = round(neg / total, 4) if total > 0 else 0.0
        series.append(
            {
                "time_bucket": day,
                "total_count": total,
                "negative_count": neg,
                "negative_ratio": ratio,
            }
        )

    negative_counts = [row["negative_count"] for row in series]
    trend_type = _detect_trend_type(negative_counts)

    peak_time = None
    peak_negative_count = 0
    if series:
        peak = max(series, key=lambda x: x["negative_count"])
        peak_time = peak["time_bucket"]
        peak_negative_count = peak["negative_count"]

    total_negative = sum(negative_counts)
    day_count = len(series)
    avg_negative = round(total_negative / day_count, 2) if day_count > 0 else 0.0
    trigger_hint = (
        f"{peak_time} 负面峰值 {peak_negative_count} 条，需结合版本发布/公告节点排查触发事件。"
        if peak_time
        else "暂无明显峰值。"
    )
    interpretation = (
        f"本周期趋势类型为{trend_type}，共覆盖 {day_count} 天数据，"
        f"累计负面 {total_negative} 条，日均 {avg_negative} 条。"
    )

    return {
        "has_time_field": True,
        "granularity": "day",
        "series": series,
        "trend_type": trend_type,
        "peak_time": peak_time,
        "peak_negative_count": peak_negative_count,
        "trigger_hint": trigger_hint,
        "interpretation": interpretation,
        "stats": {
            "input_total": len(records),
            "with_time": with_time,
            "negative_total": total_negative,
        },
        "fallback_used": fallback_used,
    }


__all__ = [
    "run_trend_node",
]
