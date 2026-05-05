from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _counter_to_ranked(counter: Counter[str], total: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, count in counter.most_common():
        ratio = round(count / total, 4) if total > 0 else 0.0
        rows.append({"name": name, "count": count, "ratio": ratio})
    return rows


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _engagement_score(row: Mapping[str, Any]) -> int:
    # Lightweight weighted engagement for tie-breaking representative comments.
    likes = max(_safe_int(row.get("likes")), 0)
    comments = max(_safe_int(row.get("comment_count", row.get("comments"))), 0)
    shares = max(_safe_int(row.get("shares", row.get("share"))), 0)
    views = max(_safe_int(row.get("views", row.get("view"))), 0)
    return likes + comments * 2 + shares * 3 + int(views * 0.01)


def run_aggregate_node(
    records: Sequence[Mapping[str, Any]],
    *,
    top_k_keywords: int = 20,
    high_risk_threshold: float = 0.85,
    representative_per_issue: int = 3,
) -> dict[str, Any]:
    """
    汇总 issue 分类后的结构化记录。

    期望输入字段（至少部分）：
    - comment_id
    - sentiment
    - primary_issue
    - secondary_issues  (逗号分隔)
    - matched_keywords  (竖线分隔)
    - issue_confidence
    - platform (可选)
    """
    total = len(records)
    sentiment_counter: Counter[str] = Counter()
    primary_issue_counter: Counter[str] = Counter()
    secondary_issue_counter: Counter[str] = Counter()
    platform_counter: Counter[str] = Counter()
    keyword_counter: Counter[str] = Counter()

    issue_conf_sum: dict[str, float] = defaultdict(float)
    issue_conf_count: dict[str, int] = defaultdict(int)
    issue_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)

    high_risk_comment_ids: list[str] = []

    for idx, row in enumerate(records, start=1):
        comment_id = _safe_str(row.get("comment_id")) or _safe_str(row.get("id")) or str(idx)

        sentiment = _safe_str(row.get("sentiment")).lower() or "unknown"
        sentiment_counter[sentiment] += 1

        primary_issue = _safe_str(row.get("primary_issue")) or "未识别问题类型"
        primary_issue_counter[primary_issue] += 1

        confidence = _safe_float(row.get("issue_confidence"), 0.0)
        issue_conf_sum[primary_issue] += confidence
        issue_conf_count[primary_issue] += 1

        text_clean = _safe_str(row.get("text_clean")) or _safe_str(row.get("content")) or _safe_str(
            row.get("text")
        )
        matched_keywords = _safe_str(row.get("matched_keywords"))
        platform_raw = _safe_str(row.get("platform")).lower()
        issue_candidates[primary_issue].append(
            {
                "comment_id": comment_id,
                "text_clean": text_clean,
                "sentiment": sentiment,
                "issue_confidence": round(confidence, 4),
                "matched_keywords": matched_keywords,
                "platform": platform_raw,
                "_engagement_score": _engagement_score(row),
            }
        )

        secondary_raw = _safe_str(row.get("secondary_issues"))
        if secondary_raw:
            for issue in [x.strip() for x in secondary_raw.split(",") if x.strip()]:
                secondary_issue_counter[issue] += 1

        matched_raw = _safe_str(row.get("matched_keywords"))
        if matched_raw:
            for kw in [x.strip() for x in matched_raw.split("|") if x.strip()]:
                keyword_counter[kw] += 1

        if platform_raw:
            platform_counter[platform_raw] += 1

        if sentiment == "negative" and confidence >= high_risk_threshold:
            high_risk_comment_ids.append(comment_id)

    primary_issue_stats = _counter_to_ranked(primary_issue_counter, total)
    for row in primary_issue_stats:
        issue = row["name"]
        cnt = issue_conf_count.get(issue, 0)
        row["avg_confidence"] = round(issue_conf_sum.get(issue, 0.0) / cnt, 4) if cnt else 0.0

    representative_comments: dict[str, list[dict[str, Any]]] = {}
    for issue, candidates in issue_candidates.items():
        ranked = sorted(
            candidates,
            key=lambda x: (
                1 if x["sentiment"] == "negative" else 0,
                x["issue_confidence"],
                x["_engagement_score"],
                len(x["text_clean"]),
            ),
            reverse=True,
        )
        picked: list[dict[str, Any]] = []
        for row in ranked[: max(1, representative_per_issue)]:
            picked.append(
                {
                    "comment_id": row["comment_id"],
                    "text_clean": row["text_clean"],
                    "sentiment": row["sentiment"],
                    "issue_confidence": row["issue_confidence"],
                    "matched_keywords": row["matched_keywords"],
                    "platform": row["platform"],
                }
            )
        representative_comments[issue] = picked

    result = {
        "total_comments": total,
        "sentiment_distribution": _counter_to_ranked(sentiment_counter, total),
        "primary_issue_distribution": primary_issue_stats,
        "secondary_issue_distribution": _counter_to_ranked(secondary_issue_counter, total),
        "platform_distribution": _counter_to_ranked(platform_counter, total),
        "top_matched_keywords": [
            {"keyword": k, "count": c} for k, c in keyword_counter.most_common(max(1, top_k_keywords))
        ],
        "high_risk": {
            "threshold": high_risk_threshold,
            "count": len(high_risk_comment_ids),
            "comment_ids": high_risk_comment_ids,
        },
        "representative_comments": representative_comments,
    }
    return result
