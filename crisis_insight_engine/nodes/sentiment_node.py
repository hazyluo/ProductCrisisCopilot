from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from crisis_insight_engine.tools.sentiment_analyzer import (
    SentimentAnalyzer,
    get_default_analyzer,
)

NEGATIVE_HINTS: tuple[str, ...] = (
    "崩溃",
    "闪退",
    "卡顿",
    "黑屏",
    "掉线",
    "封号",
    "误封",
    "退款",
    "扣费",
    "投诉",
    "维权",
    "诈骗",
    "骗钱",
    "垃圾",
    "恶心",
    "无语",
    "卸载",
    "差评",
)

POSITIVE_HINTS: tuple[str, ...] = (
    "好用",
    "稳定",
    "流畅",
    "满意",
    "推荐",
    "修好了",
    "体验不错",
)


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _extract_text(record: Mapping[str, Any], text_key: str) -> str:
    if text_key in record and record.get(text_key) is not None:
        return _safe_str(record.get(text_key))
    for key in ("content", "text", "text_clean"):
        text = _safe_str(record.get(key))
        if text:
            return text
    return ""


def _normalize_sentiment(value: Any) -> str:
    text = _safe_str(value).lower()
    if text in {"negative", "neg", "label_0", "0"}:
        return "negative"
    if text in {"positive", "pos", "label_1", "1"}:
        return "positive"
    if text in {"neutral", "neu"}:
        return "neutral"
    return text or "unknown"


def _keyword_sentiment(text: str) -> tuple[str, float, str]:
    normalized = _safe_str(text).replace(" ", "")
    if not normalized:
        return ("neutral", 0.5, "keyword_empty")

    neg_hits = sum(1 for kw in NEGATIVE_HINTS if kw in normalized)
    pos_hits = sum(1 for kw in POSITIVE_HINTS if kw in normalized)
    if neg_hits == 0 and pos_hits == 0:
        return ("neutral", 0.55, "keyword_no_hit")
    if neg_hits >= pos_hits:
        confidence = min(0.99, 0.6 + neg_hits * 0.08)
        return ("negative", round(confidence, 4), "keyword_negative")
    confidence = min(0.99, 0.6 + pos_hits * 0.08)
    return ("positive", round(confidence, 4), "keyword_positive")


def run_sentiment_node(
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str = "content",
    analyzer: SentimentAnalyzer | None = None,
    use_model: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Attach sentiment fields to records.

    Returns:
        {
          "records": [...],
          "stats": {
             "input_total": ...,
             "distribution": {...},
             "model_used": bool,
          },
          "fallback_used": [...]
        }
    """
    fallback_used: list[str] = []
    output_records: list[dict[str, Any]] = [dict(x) for x in records]

    pending_indexes: list[int] = []
    pending_texts: list[str] = []

    for idx, row in enumerate(output_records):
        if not overwrite:
            existing = _normalize_sentiment(row.get("sentiment", row.get("sentiment_label")))
            if existing in {"negative", "positive", "neutral"}:
                row["sentiment"] = existing
                row["sentiment_label"] = existing
                if row.get("sentiment_score") is None:
                    row["sentiment_score"] = 1.0
                continue
        text = _extract_text(row, text_key=text_key)
        pending_indexes.append(idx)
        pending_texts.append(text)

    model_used = False
    model_failed = False

    if pending_texts and use_model:
        try:
            local_analyzer = analyzer or get_default_analyzer()
            results = local_analyzer.analyze_batch(pending_texts)
            model_used = True
            for idx, result in zip(pending_indexes, results):
                output_records[idx]["sentiment"] = _normalize_sentiment(result.polarity)
                output_records[idx]["sentiment_label"] = _safe_str(result.label) or result.polarity
                output_records[idx]["sentiment_score"] = float(result.score)
        except Exception as exc:
            model_failed = True
            fallback_used.append(f"sentiment_model_failed:{type(exc).__name__}")

    if pending_texts and (not use_model or model_failed):
        if not use_model:
            fallback_used.append("sentiment_model_disabled")
        fallback_used.append("sentiment_keyword_fallback")
        for idx, text in zip(pending_indexes, pending_texts):
            sentiment, score, label = _keyword_sentiment(text)
            output_records[idx]["sentiment"] = sentiment
            output_records[idx]["sentiment_label"] = label
            output_records[idx]["sentiment_score"] = score

    dist: Counter[str] = Counter()
    for row in output_records:
        dist[_normalize_sentiment(row.get("sentiment", row.get("sentiment_label")))] += 1

    stats = {
        "input_total": len(records),
        "distribution": dict(dist),
        "model_used": model_used,
    }
    return {
        "records": output_records,
        "stats": stats,
        "fallback_used": fallback_used,
    }


def sentiment_records_only(
    records: Sequence[Mapping[str, Any]],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    result = run_sentiment_node(records, **kwargs)
    return list(result["records"])


__all__ = [
    "run_sentiment_node",
    "sentiment_records_only",
]
