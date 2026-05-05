from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from typing import Mapping, Sequence
from collections import Counter

from config import CollectionConfig
from crisis_insight_engine.nodes.aggregate_node import run_aggregate_node
from crisis_insight_engine.nodes.clean_data_node import run_clean_data_node
from crisis_insight_engine.nodes.content_unit_node import run_content_unit_node
from crisis_insight_engine.nodes.free_topic_node import run_free_topic_node, run_topic_merge_node
from crisis_insight_engine.nodes.issue_cluster_node import run_issue_cluster_node
from crisis_insight_engine.nodes.load_data_node import run_load_data_node
from crisis_insight_engine.nodes.negative_report_node import run_negative_report_node
from crisis_insight_engine.nodes.report_summary_node import run_report_summary_node
from crisis_insight_engine.nodes.risk_score_node import run_risk_score_node
from crisis_insight_engine.nodes.sentiment_node import run_sentiment_node
from crisis_insight_engine.nodes.trend_node import run_trend_node


def run_collection_agent(config: CollectionConfig) -> dict[str, Any]:
    return run_load_data_node(config)


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _is_negative_sentiment(value: Any) -> bool:
    label = _safe_str(value).lower()
    return label in {"negative", "neg", "label_0", "0"}


def _filter_negative_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in records:
        sentiment = row.get("sentiment", row.get("sentiment_label"))
        if _is_negative_sentiment(sentiment):
            rows.append(dict(row))
    return rows


def _filter_negative_units(
    records: Sequence[Mapping[str, Any]],
    *,
    confidence_threshold: float = 0.75,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in records:
        sentiment = row.get("sentiment", row.get("sentiment_label"))
        score = row.get("sentiment_score", 0.0)
        try:
            confidence = float(score)
        except (TypeError, ValueError):
            confidence = 0.0
        if _is_negative_sentiment(sentiment) and confidence >= confidence_threshold:
            item = dict(row)
            item["is_negative"] = True
            item["post_sentiment"] = _safe_str(sentiment)
            rows.append(item)
    return rows


def _parent_id(record: Mapping[str, Any]) -> str:
    for key in ("parent_post_id", "post_id", "note_id", "video_id", "aweme_id", "content_id"):
        value = _safe_str(record.get(key))
        if value:
            return value
    return ""


def _negative_unitization_records(
    *,
    negative_records: Sequence[Mapping[str, Any]],
    clean_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    negative_ids = {_record_identity(row, idx) for idx, row in enumerate(negative_records, start=1)}
    output = [dict(row) for row in negative_records]
    for idx, row in enumerate(clean_records, start=1):
        action = _safe_str(row.get("clean_action")).lower()
        clean_class = _safe_str(row.get("clean_class"))
        if clean_class != "B" or action != "aggregate_only":
            continue
        parent_id = _parent_id(row)
        if parent_id and parent_id in negative_ids:
            output.append(dict(row))
    return output


def _mark_unit_sentiment(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in records:
        item = dict(row)
        sentiment = item.get("sentiment", item.get("sentiment_label"))
        item["post_sentiment"] = _safe_str(sentiment)
        item["is_negative"] = _is_negative_sentiment(sentiment)
        output.append(item)
    return output


def _filter_low_frequency_topics(
    records: Sequence[Mapping[str, Any]],
    *,
    min_count: int = 2,
    observation_topic: str = "其他观察",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    counter: Counter[str] = Counter()
    for row in records:
        topics = row.get("free_topics", [])
        if isinstance(topics, str):
            topic_list = [topics]
        elif isinstance(topics, Sequence):
            topic_list = [_safe_str(x) for x in topics if _safe_str(x)]
        else:
            topic_list = []
        counter.update(dict.fromkeys(topic_list).keys())

    low_topics = {topic for topic, count in counter.items() if count < min_count}
    output: list[dict[str, Any]] = []
    for row in records:
        item = dict(row)
        topics = item.get("free_topics", [])
        if isinstance(topics, str):
            topic_list = [topics]
        elif isinstance(topics, Sequence):
            topic_list = [_safe_str(x) for x in topics if _safe_str(x)]
        else:
            topic_list = []
        kept = [topic for topic in topic_list if topic not in low_topics]
        if len(kept) != len(topic_list):
            kept.append(observation_topic)
        item["free_topics"] = list(dict.fromkeys(kept or [observation_topic]))
        output.append(item)

    return output, {
        "min_count": min_count,
        "observation_topic": observation_topic,
        "topic_counts_before": dict(counter),
        "low_frequency_topics": sorted(low_topics),
    }


def _topic_units_to_issue_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    issue_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(records, start=1):
        topics = row.get("free_topics", [])
        if isinstance(topics, str):
            topic_list = [topics]
        elif isinstance(topics, Sequence):
            topic_list = [_safe_str(x) for x in topics if _safe_str(x)]
        else:
            topic_list = []
        primary = topic_list[0] if topic_list else "产品体验问题"
        issue_rows.append(
            {
                **dict(row),
                "comment_id": _record_identity(row, idx),
                "text_clean": _safe_str(row.get("post_content", row.get("content"))),
                "sentiment": _safe_str(row.get("sentiment", row.get("sentiment_label"))),
                "sentiment_label": _safe_str(row.get("sentiment_label", row.get("sentiment"))),
                "primary_issue": primary,
                "issue_type": primary,
                "feedback_topic": primary,
                "secondary_issues": ",".join(topic_list[1:]),
                "matched_keywords": "",
                "issue_confidence": 1.0,
                "topic_confidence": 1.0,
            }
        )
    return issue_rows


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    rows: list[dict[str, Any]] = []
    if not file_path.exists():
        return rows

    with file_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            raw = line.strip()
            if not raw:
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
    return rows


def _record_identity(record: Mapping[str, Any], fallback_index: int) -> str:
    for key in ("comment_id", "post_id", "id", "platform_content_id"):
        value = _safe_str(record.get(key))
        if value:
            return value
    return str(fallback_index)


def _merge_issue_with_source(
    issue_records: Sequence[Mapping[str, Any]],
    source_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    source_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, row in enumerate(source_records, start=1):
        source_by_id[_record_identity(row, idx)] = row

    merged: list[dict[str, Any]] = []
    for idx, issue_row in enumerate(issue_records, start=1):
        comment_id = _record_identity(issue_row, idx)
        source = source_by_id.get(comment_id, {})
        item = dict(source)
        item.update(dict(issue_row))
        item["comment_id"] = comment_id
        merged.append(item)
    return merged


def _to_report_comment(record: Mapping[str, Any], fallback_index: int) -> dict[str, Any]:
    comment_id = _record_identity(record, fallback_index)
    return {
        "comment_id": comment_id,
        "platform": _safe_str(record.get("platform")).lower(),
        "time": record.get("time", record.get("publish_time", record.get("crawl_time"))),
        "content": _safe_str(record.get("content", record.get("text", record.get("text_clean")))),
        "like_count": record.get("like_count", record.get("likes", 0)),
        "reply_count": record.get("reply_count", record.get("comment_count", record.get("comments", 0))),
        "share_count": record.get("share_count", record.get("shares", record.get("share", 0))),
        "keyword_hit": record.get("keyword_hit", record.get("matched_keywords", record.get("source_keyword", ""))),
        "issue_type": record.get("issue_type", record.get("primary_issue", "")),
        "sentiment_label": record.get("sentiment_label", record.get("sentiment", "")),
    }


def run_analysis_pipeline(
    records: Sequence[Mapping[str, Any]],
    *,
    product_name: str | None = None,
    report_period: Mapping[str, Any] | None = None,
    use_model_sentiment: bool = False,
    include_report_summary: bool = True,
    report_llm_client: Any | None = None,
    issue_llm_client: Any | None = None,
    cleaning_mode: str = "basic",
    clean_llm_client: Any | None = None,
    clean_llm_max_calls: int = 300,
) -> dict[str, Any]:
    """
    Run analysis pipeline for already-collected records.

    Stages:
    collect -> hierarchical clean -> sentiment -> negative-only content units
    -> free topic extraction -> low-frequency filter -> topic merge -> report
    """
    product_keywords = [product_name] if _safe_str(product_name) else []
    mode = _safe_str(cleaning_mode).lower() or "basic"
    clean = run_clean_data_node(
        records,
        cleaning_mode=cleaning_mode,
        product_keywords=product_keywords,
        llm_client=clean_llm_client if cleaning_mode == "hierarchical" else None,
        llm_max_calls=clean_llm_max_calls,
        keep_invalid=True if mode == "hierarchical" else False,
    )

    if mode == "hierarchical":
        sentiment = run_sentiment_node(
            clean["records"],
            use_model=use_model_sentiment,
            text_key="content",
            overwrite=False,
        )
        negative_records = _filter_negative_units(sentiment["records"], confidence_threshold=0.75)
        unitization_records = _negative_unitization_records(
            negative_records=negative_records,
            clean_records=clean["records"],
        )
        content_units = run_content_unit_node(unitization_records)
        negative_units = _mark_unit_sentiment(content_units["records"])

        free_topics = run_free_topic_node(
            negative_units,
            llm_client=issue_llm_client,
            batch_size=6,
        )
        filtered_topic_records, low_frequency_filter = _filter_low_frequency_topics(
            free_topics["records"],
            min_count=2,
            observation_topic="其他观察",
        )
        topic_merge = run_topic_merge_node(
            filtered_topic_records,
            llm_client=issue_llm_client,
        )
        issue_records = _topic_units_to_issue_records(filtered_topic_records)

        aggregate = run_aggregate_node(issue_records)
        trend = run_trend_node(sentiment["records"])
        risk = run_risk_score_node(aggregate)

        fallback_used: list[str] = []
        fallback_used.extend(clean.get("fallback_used", []))
        fallback_used.extend(content_units.get("fallback_used", []))
        fallback_used.extend(sentiment.get("fallback_used", []))
        fallback_used.extend(free_topics.get("fallback_used", []))
        fallback_used.extend(topic_merge.get("fallback_used", []))
        fallback_used.extend(trend.get("fallback_used", []))

        report_summary: dict[str, Any] | None = None
        if include_report_summary:
            report_summary = run_negative_report_node(
                product_name=product_name,
                report_period=report_period,
                all_units=sentiment["records"],
                negative_units=filtered_topic_records,
                merged_topics=topic_merge["topics"],
                clean_records=clean["records"],
                llm_client=report_llm_client,
            )
            fallback_used.extend(report_summary.get("fallback_used", []))

        dedup_fallback = list(dict.fromkeys(x for x in fallback_used if _safe_str(x)))
        return {
            "clean": clean,
            "content_units": content_units,
            "sentiment": sentiment,
            "negative_records": negative_records,
            "unitization_records": unitization_records,
            "negative_units": filtered_topic_records,
            "free_topics": free_topics,
            "low_frequency_filter": low_frequency_filter,
            "topic_merge": topic_merge,
            "issue_records": issue_records,
            "aggregate": aggregate,
            "trend": trend,
            "risk": risk,
            "report_summary": report_summary,
            "fallback_used": dedup_fallback,
        }

    sentiment = run_sentiment_node(
        clean["records"],
        use_model=use_model_sentiment,
    )
    negative_records = _filter_negative_records(sentiment["records"])
    issue_records_base = run_issue_cluster_node(
        negative_records,
        llm_client=issue_llm_client,
    )
    issue_records = _merge_issue_with_source(issue_records_base, negative_records)

    aggregate = run_aggregate_node(issue_records)
    trend = run_trend_node(sentiment["records"])
    risk = run_risk_score_node(aggregate)

    fallback_used: list[str] = []
    fallback_used.extend(clean.get("fallback_used", []))
    fallback_used.extend(sentiment.get("fallback_used", []))
    fallback_used.extend(trend.get("fallback_used", []))

    report_summary: dict[str, Any] | None = None
    if include_report_summary:
        platforms = sorted(
            {
                _safe_str(row.get("platform")).lower()
                for row in sentiment["records"]
                if _safe_str(row.get("platform"))
            }
        )
        payload = {
            "product_name": product_name or "未命名产品",
            "report_period": dict(report_period or {}),
            "source_platforms": platforms,
            "comments": [_to_report_comment(row, idx) for idx, row in enumerate(sentiment["records"], start=1)],
        }
        report_summary = run_report_summary_node(payload, llm_client=report_llm_client)
        dq = report_summary.get("data_quality", {}) if isinstance(report_summary, Mapping) else {}
        if isinstance(dq, Mapping):
            fallback_used.extend([str(x) for x in dq.get("fallback_used", []) if x is not None])

    dedup_fallback = list(dict.fromkeys(x for x in fallback_used if _safe_str(x)))
    return {
        "clean": clean,
        "sentiment": sentiment,
        "issue_records": issue_records,
        "aggregate": aggregate,
        "trend": trend,
        "risk": risk,
        "report_summary": report_summary,
        "fallback_used": dedup_fallback,
    }


def run_collection_and_analysis_agent(
    config: CollectionConfig,
    *,
    use_model_sentiment: bool = False,
    include_report_summary: bool = True,
    report_llm_client: Any | None = None,
    issue_llm_client: Any | None = None,
    cleaning_mode: str = "basic",
    clean_llm_client: Any | None = None,
    clean_llm_max_calls: int = 300,
) -> dict[str, Any]:
    """
    Collect from mediacrawler tables, then run local analysis pipeline.
    """
    collection = run_collection_agent(config)
    records = _load_jsonl(collection["output_path"])
    analysis = run_analysis_pipeline(
        records,
        product_name=config.product,
        report_period={"start": config.start_date or "", "end": config.end_date or ""},
        use_model_sentiment=use_model_sentiment,
        include_report_summary=include_report_summary,
        report_llm_client=report_llm_client,
        issue_llm_client=issue_llm_client,
        cleaning_mode=cleaning_mode,
        clean_llm_client=clean_llm_client,
        clean_llm_max_calls=clean_llm_max_calls,
    )
    return {
        "collection": collection,
        "analysis": analysis,
    }


__all__ = [
    "run_collection_agent",
    "run_analysis_pipeline",
    "run_collection_and_analysis_agent",
]
