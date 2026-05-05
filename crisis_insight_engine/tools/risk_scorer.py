from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from crisis_insight_engine.nodes.aggregate_node import run_aggregate_node
from crisis_insight_engine.tools.topic_cluster import TOPIC_SEVERITY_SCORE_100

HIGH_RISK_THRESHOLD = 80.0


@dataclass(slots=True)
class RiskScore:
    score: float
    level: str
    negative_ratio: float
    total_comments: int
    top_issues: list[str]
    drivers: list[str]
    component_scores: dict[str, float]
    topic_ranking: list[dict[str, Any]]
    fallback_used: bool = False


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _risk_level(score: float) -> str:
    if score >= 80:
        return "高风险"
    if score >= 60:
        return "中高风险"
    if score >= 40:
        return "中风险"
    return "低风险"


def _to_topic(record: Mapping[str, Any]) -> str:
    return _safe_str(record.get("feedback_topic") or record.get("primary_issue")) or "其他"


def _to_sentiment(record: Mapping[str, Any]) -> str:
    text = _safe_str(record.get("sentiment", record.get("sentiment_label"))).lower()
    if text in {"negative", "neg", "label_0", "0"}:
        return "negative"
    if text in {"positive", "pos", "label_1", "1"}:
        return "positive"
    if text in {"neutral", "neu"}:
        return "neutral"
    return "unknown"


def _to_content_risk(record: Mapping[str, Any]) -> float:
    # Preferred: already computed in topic_cluster.
    direct = _safe_float(record.get("risk_score"), -1.0)
    if direct >= 0:
        return max(0.0, min(100.0, direct))

    topic = _to_topic(record)
    severity_score_100 = TOPIC_SEVERITY_SCORE_100.get(topic, 35.0)
    # Fallback from raw 0-20 style fields if present.
    emotion_raw = _safe_float(record.get("emotion_score"), 8.0)
    spread_raw = _safe_float(record.get("spread_score"), 10.0)
    emotion_100 = max(0.0, min(100.0, emotion_raw * 5.0))
    spread_100 = max(0.0, min(100.0, spread_raw * 5.0))

    likes = max(_safe_int(record.get("like_count", record.get("likes"))), 0)
    replies = max(
        _safe_int(record.get("reply_count", record.get("comment_count", record.get("comments")))),
        0,
    )
    shares = max(_safe_int(record.get("share_count", record.get("shares"))), 0)
    support_bonus = 8.0 if bool(record.get("support_signal")) else 0.0
    engagement_100 = max(0.0, min(100.0, ((likes + replies * 2 + shares * 3 + support_bonus) / 50.0) * 100.0))

    score = (
        severity_score_100 * 0.30
        + emotion_100 * 0.25
        + spread_100 * 0.25
        + engagement_100 * 0.20
    )
    return max(0.0, min(100.0, round(score, 2)))


class RiskScorer:
    """
    Dual-layer risk scoring:
    1) content risk (single post/comment)
    2) topic risk (priority by topic)
    plus overall product risk.
    """

    def score(
        self,
        aggregate_or_records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        negative_ratio: float | None = None,
    ) -> RiskScore:
        records, used_fallback = self._normalize_records(aggregate_or_records)
        total = len(records)
        if total <= 0:
            return RiskScore(
                score=0.0,
                level="低风险",
                negative_ratio=0.0,
                total_comments=0,
                top_issues=[],
                drivers=["无有效评论数据，风险评分使用兜底值"],
                component_scores={
                    "overall_topic_avg": 0.0,
                    "overall_high_risk_ratio": 0.0,
                    "overall_volume": 0.0,
                    "overall_concentration": 0.0,
                },
                topic_ranking=[],
                fallback_used=True,
            )

        sentiments = [_to_sentiment(r) for r in records]
        computed_neg_ratio = sum(1 for x in sentiments if x == "negative") / max(total, 1)
        neg_ratio = max(0.0, min(1.0, float(negative_ratio if negative_ratio is not None else computed_neg_ratio)))

        topic_ranking = self._score_topics(records)
        overall = self._score_overall(topic_ranking=topic_ranking, total=total)

        top_issues = [x["topic"] for x in topic_ranking[:3]]
        drivers = self._build_drivers(
            neg_ratio=neg_ratio,
            total=total,
            topic_ranking=topic_ranking,
            used_fallback=used_fallback,
        )

        return RiskScore(
            score=overall["score"],
            level=overall["level"],
            negative_ratio=round(neg_ratio, 4),
            total_comments=total,
            top_issues=top_issues,
            drivers=drivers,
            component_scores=overall["component_scores"],
            topic_ranking=topic_ranking,
            fallback_used=used_fallback,
        )

    def _normalize_records(
        self,
        aggregate_or_records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool]:
        if isinstance(aggregate_or_records, Sequence):
            rows = [dict(x) for x in aggregate_or_records if isinstance(x, Mapping)]
            return rows, False

        if isinstance(aggregate_or_records, Mapping):
            if isinstance(aggregate_or_records.get("records"), Sequence):
                rows = [dict(x) for x in aggregate_or_records.get("records", []) if isinstance(x, Mapping)]
                return rows, False

            # Backward compatibility: reconstruct pseudo records from aggregate distribution.
            total = _safe_int(aggregate_or_records.get("total_comments"), 0)
            primary_dist = aggregate_or_records.get("primary_issue_distribution", [])
            if total > 0 and isinstance(primary_dist, Sequence):
                pseudo: list[dict[str, Any]] = []
                for row in primary_dist:
                    if not isinstance(row, Mapping):
                        continue
                    topic = _safe_str(row.get("name")) or "其他"
                    count = max(_safe_int(row.get("count"), 0), 0)
                    avg_conf = _safe_float(row.get("avg_confidence"), 0.5)
                    for _ in range(count):
                        pseudo.append(
                            {
                                "primary_issue": topic,
                                "sentiment": "negative",
                                "risk_score": max(
                                    0.0,
                                    min(100.0, TOPIC_SEVERITY_SCORE_100.get(topic, 35.0) * (0.7 + avg_conf * 0.3)),
                                ),
                            }
                        )
                return pseudo, True

        # Unknown shape -> fallback empty.
        return [], True

    def _score_topics(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        topic_groups: dict[str, list[float]] = {}
        for row in records:
            topic = _to_topic(row)
            topic_groups.setdefault(topic, []).append(_to_content_risk(row))

        total = len(records)
        ranking: list[dict[str, Any]] = []
        for topic, scores in topic_groups.items():
            count = len(scores)
            avg_content_risk = sum(scores) / max(count, 1)
            high_risk_ratio = sum(1 for x in scores if x >= HIGH_RISK_THRESHOLD) / max(count, 1)
            # Topic-local volume score, normalized by whole negative sample size.
            volume_score = min(100.0, (math.log10(count + 1) / max(math.log10(total + 1), 1e-6)) * 100.0)
            concentration_score = (count / max(total, 1)) * 100.0
            topic_risk = (
                avg_content_risk * 0.35
                + (high_risk_ratio * 100.0) * 0.25
                + volume_score * 0.20
                + concentration_score * 0.20
            )
            topic_risk = round(max(0.0, min(100.0, topic_risk)), 2)
            ranking.append(
                {
                    "topic": topic,
                    "count": count,
                    "avg_content_risk": round(avg_content_risk, 2),
                    "high_risk_ratio": round(high_risk_ratio, 4),
                    "volume_score": round(volume_score, 2),
                    "concentration_score": round(concentration_score, 2),
                    "topic_risk_score": topic_risk,
                    "risk_level": _risk_level(topic_risk),
                }
            )

        ranking.sort(key=lambda x: x["topic_risk_score"], reverse=True)
        return ranking

    def _score_overall(self, *, topic_ranking: Sequence[Mapping[str, Any]], total: int) -> dict[str, Any]:
        if not topic_ranking or total <= 0:
            return {
                "score": 0.0,
                "level": "低风险",
                "component_scores": {
                    "overall_topic_avg": 0.0,
                    "overall_high_risk_ratio": 0.0,
                    "overall_volume": 0.0,
                    "overall_concentration": 0.0,
                },
            }

        weighted_topic_avg = 0.0
        weighted_high_risk_ratio = 0.0
        weighted_volume = 0.0
        weighted_concentration = 0.0
        for row in topic_ranking:
            count = _safe_int(row.get("count"), 0)
            w = count / max(total, 1)
            weighted_topic_avg += _safe_float(row.get("avg_content_risk")) * w
            weighted_high_risk_ratio += (_safe_float(row.get("high_risk_ratio")) * 100.0) * w
            weighted_volume += _safe_float(row.get("volume_score")) * w
            weighted_concentration += _safe_float(row.get("concentration_score")) * w

        score = (
            weighted_topic_avg * 0.35
            + weighted_high_risk_ratio * 0.25
            + weighted_volume * 0.20
            + weighted_concentration * 0.20
        )
        score = round(max(0.0, min(100.0, score)), 2)
        return {
            "score": score,
            "level": _risk_level(score),
            "component_scores": {
                "overall_topic_avg": round(weighted_topic_avg, 2),
                "overall_high_risk_ratio": round(weighted_high_risk_ratio, 2),
                "overall_volume": round(weighted_volume, 2),
                "overall_concentration": round(weighted_concentration, 2),
            },
        }

    def _build_drivers(
        self,
        *,
        neg_ratio: float,
        total: int,
        topic_ranking: Sequence[Mapping[str, Any]],
        used_fallback: bool,
    ) -> list[str]:
        drivers: list[str] = []
        if used_fallback:
            drivers.append("输入缺少明细记录，部分评分由聚合分布回推")
        if neg_ratio >= 0.6:
            drivers.append(f"负面占比达到 {neg_ratio:.0%}")
        if topic_ranking:
            top = topic_ranking[0]
            drivers.append(
                f"TOP问题 {top.get('topic')} 风险分 {float(top.get('topic_risk_score', 0)):.1f}"
            )
            if float(top.get("high_risk_ratio", 0.0) or 0.0) >= 0.3:
                drivers.append("高风险内容占比偏高，存在扩散概率")
        if total < 20:
            drivers.append("样本量较小，评分波动可能较大")
        if not drivers:
            drivers.append("当前风险可控，建议持续监测")
        return drivers


risk_scorer = RiskScorer()

__all__ = ["RiskScore", "RiskScorer", "risk_scorer", "HIGH_RISK_THRESHOLD"]
