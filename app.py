from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from config import CollectionConfig
from crisis_insight_engine.nodes.clean_data_node import run_clean_data_node
from crisis_insight_engine.nodes.issue_cluster_node import run_issue_cluster_node
from crisis_insight_engine.nodes.sentiment_node import run_sentiment_node
from crisis_insight_engine.agent import run_analysis_pipeline, run_collection_agent
from crisis_insight_engine.dual_source_pipeline import run_dual_source_pipeline
from llm_client import get_report_llm_clients, llm_config_snapshot
from report_engine.report_generator import generate_direct_raw_report, generate_v1_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ProductCrisisCopilot data collection entry")
    parser.add_argument(
        "--stage",
        type=str,
        choices=("collect", "report", "all"),
        default=None,
        help="run only data collection, only data processing/reporting, or both",
    )
    parser.add_argument("--product", type=str, default=None, help="keyword for product filtering")
    parser.add_argument("--app-id", type=str, default=None, help="TapTap app id, used for https://www.taptap.cn/app/{app_id}/review")
    parser.add_argument("--review-detail-id", type=str, default=None, help="TapTap review id; collect the review detail itself")
    parser.add_argument("--review-id", type=str, default=None, help="TapTap review id; when set, collect comments under this review")
    parser.add_argument("--review-ids-file", type=str, default=None, help="text file of TapTap review ids or review URLs for batch detail collection")
    parser.add_argument("--include-review-replies", action=argparse.BooleanOptionalAction, default=False, help="also collect replies under each id from --review-ids-file")
    parser.add_argument("--platform", type=str, default="taptap", help="collection platform; current crawler supports taptap only")
    parser.add_argument("--start-date", type=str, default=None, help="YYYY-MM-DD or ISO datetime")
    parser.add_argument("--end-date", type=str, default=None, help="YYYY-MM-DD or ISO datetime")
    parser.add_argument("--limit-per-table", type=int, default=200, help="max rows fetched per table")
    parser.add_argument("--output", type=str, default="data/collected_comments.jsonl", help="jsonl output path")
    parser.add_argument("--input", type=str, default=None, help="existing collected jsonl path for --stage report")
    parser.add_argument("--weibo-input", type=str, default=None, help="existing Weibo jsonl path for dual-source report")
    parser.add_argument("--taptap-input", type=str, default=None, help="existing TapTap jsonl path for dual-source report")
    parser.add_argument(
        "--only-valid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep only valid comments",
    )
    parser.add_argument(
        "--include-content-tables",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="query content tables",
    )
    parser.add_argument(
        "--include-comment-tables",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="query comment tables",
    )
    parser.add_argument(
        "--generate-report",
        action="store_true",
        help="generate V1 report after collection",
    )
    parser.add_argument(
        "--report-format",
        type=str,
        choices=("markdown", "html"),
        default="markdown",
        help="report output format",
    )
    parser.add_argument(
        "--report-output",
        type=str,
        default=None,
        help="optional report output path",
    )
    parser.add_argument(
        "--report-product-name",
        type=str,
        default=None,
        help="override product name in report title",
    )
    parser.add_argument(
        "--use-llm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable LLM API if configured in env",
    )
    parser.add_argument(
        "--direct-raw-report",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="deprecated; current report generation always uses the fixed pipeline",
    )
    parser.add_argument(
        "--topic-presummarize",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="deprecated; current report generation does not use topic pre-summary",
    )
    parser.add_argument(
        "--topic-topk",
        type=int,
        default=10,
        help="max source records per topic used by topic pre-summary, capped at 10",
    )
    parser.add_argument(
        "--dump-negative-selected",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="dump negative records selected for issue/topic analysis",
    )
    parser.add_argument(
        "--negative-selected-output",
        type=str,
        default="data/selected_negative_comments.jsonl",
        help="jsonl output path for negative selected records",
    )
    parser.add_argument(
        "--dump-clean-sentiment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="dump clean records with sentiment labels to csv",
    )
    parser.add_argument(
        "--clean-sentiment-output",
        type=str,
        default="data/clean_sentiment_records.csv",
        help="csv output path for clean sentiment records",
    )
    parser.add_argument(
        "--dump-dg-service",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="dump separated dg-service records to jsonl",
    )
    parser.add_argument(
        "--dg-service-output",
        type=str,
        default="data/dg_service_records.jsonl",
        help="jsonl output path for dg-service records",
    )
    parser.add_argument(
        "--dump-topic-assignments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="dump negative content-unit topic assignment details for the new pipeline",
    )
    parser.add_argument(
        "--topic-assignments-output",
        type=str,
        default="data/topic_assignments.csv",
        help="csv output path for TapTap review topic assignments",
    )
    parser.add_argument(
        "--emotion-signal-output",
        type=str,
        default="data/emotion_signal.json",
        help="json output path for emotion pressure metrics",
    )
    parser.add_argument(
        "--merged-sources-output",
        type=str,
        default="data/merged_sources.json",
        help="json output path for merged Weibo/TapTap issue alignment",
    )
    parser.add_argument(
        "--cleaning-mode",
        type=str,
        choices=("basic", "hierarchical"),
        default="hierarchical",
        help="cleaning mode used before analysis and topic pre-summary",
    )
    parser.add_argument(
        "--clean-llm-max-calls",
        type=int,
        default=300,
        help="max LLM calls allowed in hierarchical cleaning stage",
    )
    parser.add_argument(
        "--allow-report-fallback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="allow automatic fallback to another report route when the selected route fails",
    )
    parser.add_argument(
        "--print-pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="print the selected report pipeline and fallback policy before generation",
    )
    return parser


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
    return rows


def _to_report_comment(record: Mapping[str, Any], fallback_id: int) -> dict[str, Any]:
    comment_id = record.get("id") or record.get("platform_content_id") or str(fallback_id)
    return {
        "comment_id": str(comment_id),
        "platform": str(record.get("platform", "") or "").strip().lower(),
        "time": record.get("publish_time") or record.get("crawl_time"),
        "content": str(record.get("content", "") or ""),
        "like_count": record.get("likes", 0),
        "reply_count": record.get("comment_count", record.get("comments", 0)),
        "share_count": record.get("shares", record.get("share", 0)),
        "keyword_hit": record.get("keyword_hit", record.get("source_keyword", "")),
        "issue_type": record.get("issue_type", record.get("primary_issue", "")),
        "sentiment_label": record.get("sentiment_label", record.get("sentiment", "")),
        "emotion_intensity": record.get("emotion_intensity", ""),
        "risk_level": record.get("risk_level", ""),
        "risk_score": record.get("risk_score", 0),
    }


def _record_id(record: Mapping[str, Any], fallback_id: int) -> str:
    return _safe_str(record.get("comment_id") or record.get("id") or record.get("platform_content_id") or fallback_id)


def _extract_keywords(value: Any) -> list[str]:
    text = _safe_str(value)
    if not text:
        return []
    normalized = text.replace("，", "|").replace(",", "|").replace(";", "|").replace("；", "|")
    return [x.strip() for x in normalized.split("|") if x.strip()]


def _build_product_keywords(product_name: str | None) -> list[str]:
    name = _safe_str(product_name)
    if not name:
        return []
    tokens = [name]
    tokens.extend(x for x in re.split(r"[\s,，|/]+", name) if x)
    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token not in seen:
            deduped.append(token)
            seen.add(token)
    return deduped


def _row_risk_score(row: Mapping[str, Any]) -> float:
    sentiment = _safe_str(row.get("sentiment", row.get("sentiment_label"))).lower()
    issue_conf = float(row.get("issue_confidence", 0.0) or 0.0)
    likes = float(row.get("like_count", row.get("likes", 0)) or 0)
    replies = float(row.get("reply_count", row.get("comment_count", row.get("comments", 0))) or 0)
    shares = float(row.get("share_count", row.get("shares", row.get("share", 0))) or 0)

    sentiment_bonus = 1.0 if sentiment == "negative" else 0.3 if sentiment == "neutral" else 0.0
    engagement = likes * 0.05 + replies * 0.1 + shares * 0.2
    return round(issue_conf * 2.0 + sentiment_bonus + engagement, 4)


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


def _dump_negative_selected_comments(rows: Sequence[Mapping[str, Any]], output_path: str | None) -> str | None:
    if not output_path:
        return None
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as fp:
        for idx, row in enumerate(rows, start=1):
            item = {
                "comment_id": _record_id(row, idx),
                "platform": _safe_str(row.get("platform")),
                "time": _safe_str(row.get("publish_time") or row.get("crawl_time")),
                "content": _safe_str(row.get("content", row.get("text_clean"))),
                "sentiment": _safe_str(row.get("sentiment", row.get("sentiment_label"))).lower(),
                "primary_issue": _safe_str(row.get("primary_issue", row.get("issue_type"))),
                "matched_keywords": _safe_str(row.get("matched_keywords", row.get("keyword_hit"))),
                "like_count": row.get("like_count", row.get("likes", 0)),
                "reply_count": row.get("reply_count", row.get("comment_count", row.get("comments", 0))),
                "share_count": row.get("share_count", row.get("shares", row.get("share", 0))),
            }
            fp.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
    return str(path)


def _dump_jsonl_rows(rows: Sequence[Mapping[str, Any]], output_path: str | None) -> str | None:
    if not output_path:
        return None
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(dict(row), ensure_ascii=False, default=str) + "\n")
    return str(path)


def _dump_clean_sentiment_records(rows: Sequence[Mapping[str, Any]], output_path: str | None) -> str | None:
    if not output_path:
        return None
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "idx",
        "comment_id",
        "platform",
        "time",
        "content",
        "sentiment",
        "sentiment_label",
        "sentiment_score",
        "is_valid",
        "invalid_reason",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "idx": idx,
                    "comment_id": _record_id(row, idx),
                    "platform": _safe_str(row.get("platform")),
                    "time": _safe_str(row.get("publish_time") or row.get("crawl_time") or row.get("time")),
                    "content": _safe_str(row.get("content", row.get("text_clean"))),
                    "sentiment": _safe_str(row.get("sentiment")).lower(),
                    "sentiment_label": _safe_str(row.get("sentiment_label")),
                    "sentiment_score": row.get("sentiment_score", ""),
                    "is_valid": row.get("is_valid", True),
                    "invalid_reason": _safe_str(row.get("invalid_reason")),
                }
            )
    return str(path)


def _merge_issue_rows_with_source(
    source_rows: Sequence[Mapping[str, Any]],
    issue_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    source_map: dict[str, Mapping[str, Any]] = {}
    for i, row in enumerate(source_rows, start=1):
        source_map[_record_id(row, i)] = row

    merged: list[dict[str, Any]] = []
    for i, issue_row in enumerate(issue_rows, start=1):
        cid = _record_id(issue_row, i)
        base = dict(source_map.get(cid, {}))
        base.update(dict(issue_row))
        base["comment_id"] = cid
        if "content" not in base:
            base["content"] = _safe_str(base.get("text_clean", base.get("text", "")))
        merged.append(base)
    return merged


def _allocate_topic_summary_counts(
    topic_groups: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    max_total: int = 30,
    min_per_topic: int = 2,
    max_per_topic: int = 10,
) -> dict[str, int]:
    """Allocate representative summary records by topic volume.

    Constraints:
    - total summary records <= max_total
    - each included topic gets at least min_per_topic when it has enough source rows
    - each topic is capped at max_per_topic and its actual source row count
    """
    if max_total <= 0 or max_per_topic <= 0:
        return {}

    sorted_topics = sorted(
        (topic for topic, rows in topic_groups.items() if len(rows) > 0),
        key=lambda x: len(topic_groups[x]),
        reverse=True,
    )
    if not sorted_topics:
        return {}

    min_quota = max(1, min(min_per_topic, max_per_topic))
    allocations: dict[str, int] = {}
    remaining = max_total

    # Reserve the minimum quota for the largest topics first. If there are more
    # than 15 topics, the 30-record budget cannot satisfy "min 2" for all topics.
    for topic in sorted_topics:
        cap = min(len(topic_groups[topic]), max_per_topic)
        base = min(cap, min_quota)
        if base <= 0:
            continue
        if remaining >= base:
            allocations[topic] = base
            remaining -= base
        elif not allocations and remaining > 0:
            allocations[topic] = min(cap, remaining)
            remaining = 0
        else:
            break

    # Distribute the remaining budget proportionally using a diminishing-return
    # score so high-volume topics receive more records without monopolizing all.
    while remaining > 0:
        candidates = [
            topic
            for topic, allocated in allocations.items()
            if allocated < min(len(topic_groups[topic]), max_per_topic)
        ]
        if not candidates:
            break
        best_topic = max(candidates, key=lambda x: len(topic_groups[x]) / (allocations[x] + 1))
        allocations[best_topic] += 1
        remaining -= 1

    return allocations


def _summarize_topic_with_llm(
    *,
    topic: str,
    payload: list[dict[str, Any]],
    llm_client: Any | None,
) -> tuple[str, bool]:
    fallback_text = f"{topic}: 样本量 {len(payload)}，建议人工复核。"
    if llm_client is None:
        return fallback_text, False

    system = (
        "你是产品舆情分析助手。"
        "请根据输入的结构化样本，为该 topic 输出 80-120 字摘要，"
        "包含主要问题、情绪强度和风险提示。不要输出 JSON。"
    )
    user = (
        f"topic: {topic}\n"
        f"samples: {json.dumps(payload, ensure_ascii=False)}\n"
        "请只输出一段简洁中文摘要。"
    )
    try:
        if hasattr(llm_client, "chat"):
            text = llm_client.chat(system=system, user=user)
        elif callable(llm_client):
            text = llm_client(system_prompt=system, user_prompt=user)
        else:
            return fallback_text, False
        summary = _safe_str(text)
        if not summary:
            return fallback_text, False
        return summary, True
    except Exception:
        return fallback_text, False


def _build_topic_presummarized_payload(
    *,
    raw_comments: list[dict[str, Any]],
    base_payload: dict[str, Any],
    llm_client: Any | None,
    topic_topk: int = 20,
    cleaning_mode: str = "basic",
    product_keywords: Sequence[str] | None = None,
    clean_llm_max_calls: int = 300,
    dump_negative_selected: bool = False,
    negative_selected_output: str | None = None,
    dump_clean_sentiment: bool = False,
    clean_sentiment_output: str | None = None,
    dump_dg_service: bool = False,
    dg_service_output: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # Step 1: clean -> sentiment -> issue cluster
    clean = run_clean_data_node(
        raw_comments,
        cleaning_mode=cleaning_mode,
        product_keywords=product_keywords,
        llm_client=llm_client if cleaning_mode == "hierarchical" else None,
        llm_max_calls=clean_llm_max_calls,
    )
    dg_rows = [dict(x) for x in clean.get("dg_records", []) if isinstance(x, Mapping)]
    dg_dump_path = None
    if dump_dg_service and dg_rows:
        dg_dump_path = _dump_jsonl_rows(dg_rows, dg_service_output)
    sentiment = run_sentiment_node(clean["records"], use_model=True, overwrite=False)
    clean_sentiment_dump_path = None
    if dump_clean_sentiment:
        clean_sentiment_dump_path = _dump_clean_sentiment_records(
            sentiment["records"],
            clean_sentiment_output,
        )
    negative_rows = _filter_negative_records(sentiment["records"])
    negative_dump_path = None
    if dump_negative_selected:
        negative_dump_path = _dump_negative_selected_comments(
            negative_rows,
            negative_selected_output,
        )
    issue_rows = run_issue_cluster_node(
        negative_rows,
        llm_client=llm_client,
    )
    merged_rows = _merge_issue_rows_with_source(negative_rows, issue_rows)

    # Step 2: group by topic
    topic_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in merged_rows:
        topic = _safe_str(row.get("primary_issue") or row.get("issue_type") or "未识别问题类型")
        topic_groups[topic].append(row)

    topic_summaries: dict[str, str] = {}
    summarized_comments: list[dict[str, Any]] = []
    risk_scores: dict[str, float] = {}
    keyword_stats: dict[str, list[dict[str, Any]]] = {}
    llm_summary_success = 0
    llm_summary_total = 0
    negative_count = len(negative_rows)

    sorted_topics = sorted(topic_groups.keys(), key=lambda x: len(topic_groups[x]), reverse=True)
    per_topic_cap = max(1, min(int(topic_topk or 10), 10))
    topic_summary_allocations = _allocate_topic_summary_counts(
        topic_groups,
        max_total=30,
        min_per_topic=2,
        max_per_topic=per_topic_cap,
    )
    omitted_topics = [topic for topic in sorted_topics if topic not in topic_summary_allocations]
    for idx, topic in enumerate(sorted_topics, start=1):
        summary_count = topic_summary_allocations.get(topic, 0)
        if summary_count <= 0:
            continue
        comments = topic_groups[topic]
        ranked = sorted(comments, key=_row_risk_score, reverse=True)
        top_comments = ranked[:summary_count]

        llm_summary_total += 1
        summary_payload = []
        keyword_counter: Counter[str] = Counter()
        sentiment_counter: Counter[str] = Counter()
        risk_values: list[float] = []
        platform_counter: Counter[str] = Counter()

        for row in top_comments:
            sentiment_label = _safe_str(row.get("sentiment", row.get("sentiment_label"))).lower() or "unknown"
            score = _row_risk_score(row)
            risk_values.append(score)
            sentiment_counter[sentiment_label] += 1
            platform_counter[_safe_str(row.get("platform")).lower() or "unknown"] += 1

            for kw in _extract_keywords(row.get("matched_keywords", row.get("keyword_hit"))):
                keyword_counter[kw] += 1

            summary_payload.append(
                {
                    "sentiment": sentiment_label,
                    "risk_score": score,
                    "content": _safe_str(row.get("content", row.get("text_clean")))[:30],
                }
            )

        topic_summary, ok = _summarize_topic_with_llm(topic=topic, payload=summary_payload, llm_client=llm_client)
        if ok:
            llm_summary_success += 1
        topic_summaries[topic] = topic_summary

        avg_risk = round(sum(risk_values) / len(risk_values), 4) if risk_values else 0.0
        risk_scores[topic] = avg_risk
        keyword_stats[topic] = [{"keyword": k, "count": c} for k, c in keyword_counter.most_common(10)]

        dominant_sentiment = sentiment_counter.most_common(1)[0][0] if sentiment_counter else "unknown"
        dominant_platform = platform_counter.most_common(1)[0][0] if platform_counter else "unknown"
        top_kw_joined = "|".join(k for k, _ in keyword_counter.most_common(8))

        for sample_idx, row in enumerate(top_comments, start=1):
            summarized_comments.append(
                {
                    "comment_id": f"topic_{idx}_{sample_idx}",
                    "source_comment_id": _record_id(row, sample_idx),
                    "platform": _safe_str(row.get("platform")).lower() or dominant_platform,
                    "time": _safe_str(row.get("publish_time") or row.get("crawl_time") or row.get("time")),
                    "content": _safe_str(row.get("content", row.get("text_clean")))[:80],
                    "topic_summary": topic_summary,
                    "like_count": row.get("like_count", row.get("likes", 0)),
                    "reply_count": row.get("reply_count", row.get("comment_count", row.get("comments", 0))),
                    "share_count": row.get("share_count", row.get("shares", row.get("share", 0))),
                    "keyword_hit": _safe_str(row.get("matched_keywords", row.get("keyword_hit"))) or top_kw_joined,
                    "issue_type": topic,
                    "primary_issue": topic,
                    "feedback_topic": topic,
                    "sentiment_label": _safe_str(row.get("sentiment", row.get("sentiment_label"))).lower()
                    or dominant_sentiment,
                    "risk_score": _row_risk_score(row),
                    "topic_avg_risk_score": avg_risk,
                    "topic_sample_size": len(comments),
                    "topic_summary_records": summary_count,
                }
            )

    summarized_payload = {
        "product_name": base_payload.get("product_name", "未命名产品"),
        "report_period": dict(base_payload.get("report_period", {})),
        "source_platforms": list(base_payload.get("source_platforms", [])),
        "comments": summarized_comments,
        "topic_summaries": topic_summaries,
        "risk_scores": risk_scores,
        "keyword_stats": keyword_stats,
        "source_comment_count": len(raw_comments),
        "topic_count": len(topic_groups),
        "analysis_scope": {
            "source_comments": len(raw_comments),
            "clean_comments": len(clean["records"]),
            "negative_comments": negative_count,
            "negative_ratio_clean": round(negative_count / len(clean["records"]), 4) if clean["records"] else 0.0,
            "topic_count": len(topic_groups),
            "summary_records": len(summarized_comments),
            "topic_summary_allocations": dict(topic_summary_allocations),
            "top3_issue_concentration": (
                round(
                    sum(sorted((len(rows) for rows in topic_groups.values()), reverse=True)[:3]) / negative_count,
                    4,
                )
                if negative_count > 0
                else 0.0
            ),
        },
    }
    stats = {
        "source_comments": len(raw_comments),
        "clean_comments": len(clean["records"]),
        "negative_comments_for_issue": len(negative_rows),
        "clean_sentiment_dump_count": len(sentiment["records"]),
        "clean_sentiment_output_path": clean_sentiment_dump_path,
        "dg_service_dump_count": len(dg_rows),
        "dg_service_output_path": dg_dump_path,
        "dg_service_ratio_in_normal_scope": float(
            clean.get("stats", {}).get("dg_ratio_in_normal_scope", 0.0) or 0.0
        ),
        "negative_selected_dump_count": len(negative_rows),
        "negative_selected_output_path": negative_dump_path,
        "cleaning_mode": cleaning_mode,
        "cleaning_fallback_used": list(clean.get("fallback_used", [])),
        "cleaning_stats": dict(clean.get("stats", {})),
        "topic_count": len(topic_groups),
        "summarized_comments": len(summarized_comments),
        "topic_summary_limit": 30,
        "topic_summary_per_topic_cap": per_topic_cap,
        "topic_summary_min_per_topic": 2,
        "topic_summary_allocations": dict(topic_summary_allocations),
        "topic_summary_omitted_topics": omitted_topics,
        "llm_topic_summary_success": llm_summary_success,
        "llm_topic_summary_total": llm_summary_total,
    }
    return summarized_payload, stats


def _build_report_payload(
    comments: list[dict[str, Any]],
    *,
    product_name: str | None,
    start_date: str | None,
    end_date: str | None,
) -> dict[str, Any]:
    report_comments: list[dict[str, Any]] = []
    platforms: set[str] = set()

    for idx, row in enumerate(comments, start=1):
        mapped = _to_report_comment(row, idx)
        report_comments.append(mapped)
        if mapped["platform"]:
            platforms.add(mapped["platform"])

    return {
        "product_name": product_name or "未命名产品",
        "report_period": {"start": start_date or "", "end": end_date or ""},
        "source_platforms": sorted(platforms),
        "comments": report_comments,
    }


def _default_pipeline_report_path(product_name: str | None, output_format: str) -> Path:
    outputs_dir = Path("report_engine/outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    safe_product = re.sub(r"[^\w\-]+", "_", _safe_str(product_name) or "report").strip("_") or "report"
    suffix = ".html" if _safe_str(output_format).lower() == "html" else ".md"
    return outputs_dir / f"{safe_product}_pipeline_report{suffix}"


def _write_pipeline_report_text(
    report_text: str,
    *,
    output_path: str | None,
    product_name: str | None,
    output_format: str,
) -> str:
    target = Path(output_path) if output_path else _default_pipeline_report_path(product_name, output_format)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report_text, encoding="utf-8-sig")
    return str(target)


def _dump_pipeline_topic_assignments(
    analysis: Mapping[str, Any],
    output_path: str | None,
) -> str | None:
    if not output_path:
        return None

    topic_merge = analysis.get("topic_merge", {})
    merged_topics = topic_merge.get("topics", {}) if isinstance(topic_merge, Mapping) else {}
    unit_to_merged: dict[str, list[str]] = defaultdict(list)
    if isinstance(merged_topics, Mapping):
        for topic_name, payload in merged_topics.items():
            if not isinstance(payload, Mapping):
                continue
            unit_ids = payload.get("unit_ids", [])
            if isinstance(unit_ids, Sequence) and not isinstance(unit_ids, (str, bytes)):
                for unit_id in unit_ids:
                    if _safe_str(unit_id):
                        unit_to_merged[_safe_str(unit_id)].append(_safe_str(topic_name))

    negative_units = analysis.get("negative_units", [])
    rows = [x for x in negative_units if isinstance(x, Mapping)] if isinstance(negative_units, Sequence) else []

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "idx",
        "unit_id",
        "platform",
        "time",
        "post_type",
        "sentiment",
        "sentiment_score",
        "emotion_intensity",
        "free_topics",
        "merged_topics",
        "topic_source",
        "topic_reason",
        "echo_count",
        "total_reach",
        "post_content",
        "a_comments",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for idx, unit in enumerate(rows, start=1):
            unit_id = _safe_str(unit.get("post_id") or unit.get("comment_id") or idx)
            free_topics = unit.get("free_topics", [])
            if isinstance(free_topics, Sequence) and not isinstance(free_topics, (str, bytes)):
                free_topic_text = " | ".join(_safe_str(x) for x in free_topics if _safe_str(x))
            else:
                free_topic_text = _safe_str(free_topics)

            merged = unit_to_merged.get(unit_id, [])
            merged_topic_text = " | ".join(merged)
            comments = unit.get("a_comments", [])
            if isinstance(comments, Sequence) and not isinstance(comments, (str, bytes)):
                comments_text = " || ".join(_safe_str(x) for x in comments if _safe_str(x))
            else:
                comments_text = _safe_str(comments)

            writer.writerow(
                {
                    "idx": idx,
                    "unit_id": unit_id,
                    "platform": _safe_str(unit.get("platform")),
                    "time": _safe_str(unit.get("time")),
                    "post_type": _safe_str(unit.get("post_type")),
                    "sentiment": _safe_str(unit.get("sentiment", unit.get("sentiment_label"))),
                    "sentiment_score": unit.get("sentiment_score", ""),
                    "emotion_intensity": _safe_str(unit.get("emotion_intensity")),
                    "free_topics": free_topic_text,
                    "merged_topics": merged_topic_text,
                    "topic_source": _safe_str(unit.get("topic_source")),
                    "topic_reason": _safe_str(unit.get("topic_reason")),
                    "echo_count": unit.get("echo_count", 0),
                    "total_reach": unit.get("total_reach", 1),
                    "post_content": _safe_str(unit.get("post_content", unit.get("content"))),
                    "a_comments": comments_text,
                }
            )
    return str(path)


def _write_emotion_signal(analysis: Mapping[str, Any], output_path: str | None) -> str | None:
    if not output_path:
        return None
    report_summary = analysis.get("report_summary", {})
    payload = report_summary.get("payload", {}) if isinstance(report_summary, Mapping) else {}
    pressure = payload.get("emotion_pressure", {}) if isinstance(payload, Mapping) else {}
    clean = analysis.get("clean", {})
    clean_stats = clean.get("stats", {}) if isinstance(clean, Mapping) else {}
    signal = {
        "emotion_vent_count": int(pressure.get("emotion_vent_count", 0) or 0) if isinstance(pressure, Mapping) else 0,
        "social_request_count": int(pressure.get("social_request_count", 0) or 0) if isinstance(pressure, Mapping) else 0,
        "echo_count": int(pressure.get("echo_count", 0) or 0) if isinstance(pressure, Mapping) else 0,
        "negative_units": len(analysis.get("negative_units", [])),
        "total_clean_records": int(clean_stats.get("kept_total", 0) or 0) if isinstance(clean_stats, Mapping) else 0,
        "low_frequency_filter": analysis.get("low_frequency_filter", {}),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(signal, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def _selected_report_pipeline(args: argparse.Namespace) -> list[str]:
    stage = args.stage or ("all" if args.generate_report else "collect")
    if stage == "collect":
        return [
            "采集: 按参数采集TapTap数据；微博数据从本地jsonl输入",
            "停止: 不做双源清洗、topic对齐和报告生成",
        ]
    prefix = [] if stage == "report" else ["采集: 生成TapTap本地jsonl；微博jsonl另行输入"]
    return [
        *prefix,
        "输入: 微博短评论 + TapTap评测本体",
        "微博 Step 1: 清洗（LLM判断category；规则兜底）",
        "微博 Step 2: 本地情感识别，只保留negative进入topic",
        "微博 Step 3: LLM自由分类，每批15条，输出topic的count/intensity/trend",
        "TapTap Step 1: 针对评测逐条LLM提取结构化JSON positives/negatives/player_type/churn_risk",
        "TapTap Step 2: 代码合并issue，输出count/quotes/root_cause/player_solution",
        "对齐 Step: 代码fuzzy_match合并，微博提供量和趋势，TapTap补根因和原声",
        "输出: pipeline_report.md + topic_assignments.csv + merged_sources.json",
    ]


def _print_report_pipeline(args: argparse.Namespace) -> None:
    print("PIPELINE:")
    for idx, step in enumerate(_selected_report_pipeline(args), start=1):
        print(f"  {idx}. {step}")
    print("Fallback policy: LLM失败只在当前步骤规则兜底；不启用旧TapTap-only或direct raw报告路线")


def _run_pipeline_report(
    *,
    args: argparse.Namespace,
    raw_comments: list[dict[str, Any]],
    metrics_llm_client: Any | None,
    render_llm_client: Any | None,
) -> int:
    if args.direct_raw_report or args.topic_presummarize:
        print("Unsupported report option for the dual-source pipeline.")
        return 1

    try:
        llm_client = metrics_llm_client if metrics_llm_client is not None else render_llm_client
        result = run_dual_source_pipeline(
            raw_comments,
            product_name=args.report_product_name or args.product or args.app_id,
            llm_client=llm_client,
            report_output=args.report_output or "report_engine/outputs/pipeline_report.md",
            assignments_output=args.topic_assignments_output,
            merged_output=args.merged_sources_output,
        )
        print(f"Dual-source report generated: {result['report_output']}")
        print(f"Topic assignments generated: {result['assignments_output']}")
        print(f"Merged sources generated: {result['merged_output']}")
        print("Pipeline mode: weibo_clean_sentiment_topic + taptap_structured_issues -> code_merge -> report")
        print(
            "Pipeline stats: "
            f"weibo_input={result['stats']['weibo_input']} "
            f"weibo_negative={result['stats']['weibo_negative']} "
            f"taptap_reviews={result['stats']['taptap_reviews']} "
            f"merged_topics={len(result['merged'])}"
        )
        print(f"Report fallback_used: {result.get('fallback_used', [])}")
        return 0
    except Exception as exc:
        print(f"Pipeline report generation failed: {exc}")
        return 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    stage = args.stage or ("all" if args.generate_report else "collect")

    collection_output = Path(args.input or args.output)
    if stage in {"collect", "all"}:
        config = CollectionConfig(
            product=args.product,
            app_id=args.app_id,
            review_detail_id=args.review_detail_id,
            review_id=args.review_id,
            review_ids_file=Path(args.review_ids_file) if args.review_ids_file else None,
            include_review_replies=args.include_review_replies,
            platform=args.platform,
            start_date=args.start_date,
            end_date=args.end_date,
            limit_per_table=args.limit_per_table,
            include_content_tables=args.include_content_tables,
            include_comment_tables=args.include_comment_tables,
            only_valid=args.only_valid,
            output_path=Path(args.output),
        )

        try:
            result = run_collection_agent(config)
        except Exception as exc:
            print(f"Collection failed: {exc}")
            print("Hint: pass --app-id for TapTap collection and check network access.")
            return 1

        collection_output = Path(result["output_path"])
        print(f"Collected: {result['collected']}")
        print(f"Output: {result['output_path']}")
        print(f"Stats: {result['stats']}")

    if stage == "collect":
        return 0

    if stage in {"report", "all"}:
        if args.print_pipeline:
            _print_report_pipeline(args)

        raw_comments: list[dict[str, Any]] = []
        explicit_inputs = [p for p in (args.weibo_input, args.taptap_input) if p]
        if explicit_inputs:
            for input_path in explicit_inputs:
                path = Path(input_path)
                if not path.exists():
                    print(f"Input jsonl not found: {path}")
                    return 1
                raw_comments.extend(_load_jsonl(path))
            collection_label = " + ".join(explicit_inputs)
        else:
            if not collection_output.exists():
                print(f"Input jsonl not found: {collection_output}")
                return 1
            raw_comments = _load_jsonl(collection_output)
            collection_label = str(collection_output)
        if not raw_comments:
            print(f"Input jsonl is empty or unreadable: {collection_label}")
            return 1
        print(f"Report input: {collection_label} (records={len(raw_comments)})")

        metrics_llm_client = None
        render_llm_client = None
        if args.use_llm:
            try:
                metrics_llm_client, render_llm_client = get_report_llm_clients()
                snapshot = llm_config_snapshot()
                if snapshot.get("enabled"):
                    print(
                        "LLM enabled: "
                        f"model={snapshot.get('report_model')} "
                        f"base_url={snapshot.get('base_url') or 'default'}"
                    )
                else:
                    print("LLM not configured, report will use local fallback.")
            except Exception as exc:
                print(f"LLM init failed: {exc}")
                if not args.allow_report_fallback and args.direct_raw_report:
                    print("Report generation stopped because direct raw report requires a report LLM.")
                    return 1

        return _run_pipeline_report(
            args=args,
            raw_comments=raw_comments,
            metrics_llm_client=metrics_llm_client,
            render_llm_client=render_llm_client,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
