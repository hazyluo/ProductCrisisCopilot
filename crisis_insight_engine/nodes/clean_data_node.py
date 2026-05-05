from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from crisis_insight_engine.tools.topic_cluster import ISSUE_KEYWORDS
from data_processor.cleaner import (
    chinese_char_ratio,
    is_empty_like_text,
    is_dg_service_text,
    is_spam_text,
)
from data_processor.deduplicator import normalize_for_dedup
from data_processor.hierarchical_cleaner import (
    clean_comments_hierarchical,
    clean_posts_hierarchical,
)
from data_processor.platform_normalizer import normalize_platform_name


class _LLMBudgetClient:
    def __init__(self, client: Any, max_calls: int) -> None:
        self._client = client
        self._max_calls = max(0, int(max_calls))
        self.calls = 0
        self.exhausted = False

    def chat(self, **kwargs: Any) -> str:
        if self._max_calls <= 0 or self.calls >= self._max_calls:
            self.exhausted = True
            raise RuntimeError("llm_budget_exhausted")
        self.calls += 1
        chat = getattr(self._client, "chat", None)
        if not callable(chat):
            raise TypeError("wrapped llm client must provide chat()")
        return str(chat(**kwargs))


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


def _drop_reason(
    text: str,
    *,
    min_length: int,
    min_chinese_ratio: float,
    dg_keywords: Sequence[str] | None,
    dg_patterns: Sequence[str] | None,
    spam_keywords: Sequence[str] | None,
    spam_patterns: Sequence[str] | None,
) -> str | None:
    if is_empty_like_text(text):
        return "empty"
    if len(text) < min_length:
        return "too_short"
    if is_dg_service_text(text, dg_keywords=dg_keywords, dg_patterns=dg_patterns):
        return "dg_service"
    if is_spam_text(text, spam_keywords=spam_keywords, spam_patterns=spam_patterns):
        return "spam_link"
    if chinese_char_ratio(text) < min_chinese_ratio:
        return "no_chinese"
    return None


def _flatten_issue_keywords() -> list[str]:
    words: list[str] = []
    for kws in ISSUE_KEYWORDS.values():
        for kw in kws:
            text = _safe_str(kw)
            if text:
                words.append(text)
    deduped: list[str] = []
    seen: set[str] = set()
    for kw in words:
        if kw not in seen:
            deduped.append(kw)
            seen.add(kw)
    return deduped


def _normalize_keywords(values: Sequence[str] | None) -> list[str]:
    if not values:
        return []
    deduped: list[str] = []
    seen: set[str] = set()
    for v in values:
        text = _safe_str(v)
        if text and text not in seen:
            deduped.append(text)
            seen.add(text)
    return deduped


def _split_posts_comments(records: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    posts: list[dict[str, Any]] = []
    comments: list[dict[str, Any]] = []
    for row in records:
        item = dict(row)
        ctype = _safe_str(item.get("content_type")).lower()
        if ctype and "comment" in ctype:
            comments.append(item)
            continue
        comments_flag = bool(item.get("is_comment")) or bool(item.get("parent_post_id"))
        if comments_flag:
            comments.append(item)
            continue
        posts.append(item)
    return posts, comments


def _mark_validity(record: dict[str, Any]) -> dict[str, Any]:
    action = _safe_str(record.get("clean_action")).lower()
    if action == "keep":
        record["is_valid"] = True
        record["invalid_reason"] = None
    else:
        record["is_valid"] = False
        record["invalid_reason"] = _safe_str(record.get("clean_reason")) or "clean_filtered"
    return record


def _deduplicate_keep_records(
    records: list[dict[str, Any]],
    *,
    text_key: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seen: set[str] = set()
    keep_unique: list[dict[str, Any]] = []
    dup_records: list[dict[str, Any]] = []
    for row in records:
        text = _extract_text(row, text_key=text_key)
        norm = normalize_for_dedup(text)
        if not norm:
            keep_unique.append(row)
            continue
        if norm in seen:
            dup = dict(row)
            dup["clean_action"] = "drop"
            dup["clean_reason"] = "duplicate"
            dup["clean_class"] = _safe_str(dup.get("clean_class")) or "C"
            _mark_validity(dup)
            dup_records.append(dup)
            continue
        seen.add(norm)
        keep_unique.append(row)
    return keep_unique, dup_records


def _run_basic_clean_data_node(
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str,
    platform_key: str,
    normalize_platform: bool,
    min_length: int,
    min_chinese_ratio: float,
    dg_keywords: Sequence[str] | None,
    dg_patterns: Sequence[str] | None,
    spam_keywords: Sequence[str] | None,
    spam_patterns: Sequence[str] | None,
    deduplicate: bool,
    keep_invalid: bool,
) -> dict[str, Any]:
    kept_records: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    seen_norm: set[str] = set()
    kept_platform_counter: Counter[str] = Counter()
    dg_records: list[dict[str, Any]] = []

    for row in records:
        record = dict(row)
        if normalize_platform:
            raw_platform = record.get(platform_key)
            normalized_platform = normalize_platform_name(
                raw_platform,
                url=record.get("url"),
                default="unknown",
            )
            record[platform_key] = normalized_platform
            if raw_platform is not None:
                record.setdefault("platform_raw", _safe_str(raw_platform))

        text = _extract_text(record, text_key=text_key)
        reason = _drop_reason(
            text,
            min_length=min_length,
            min_chinese_ratio=min_chinese_ratio,
            dg_keywords=dg_keywords,
            dg_patterns=dg_patterns,
            spam_keywords=spam_keywords,
            spam_patterns=spam_patterns,
        )

        if reason is not None:
            reasons[reason] += 1
            if reason == "dg_service":
                dg_item = dict(record)
                dg_item["is_valid"] = False
                dg_item["invalid_reason"] = "dg_service"
                dg_records.append(dg_item)
            if keep_invalid:
                record["is_valid"] = False
                record["invalid_reason"] = reason
                invalid_records.append(record)
            continue

        if deduplicate:
            norm = normalize_for_dedup(text)
            if norm in seen_norm:
                reasons["duplicate"] += 1
                if keep_invalid:
                    record["is_valid"] = False
                    record["invalid_reason"] = "duplicate"
                    invalid_records.append(record)
                continue
            seen_norm.add(norm)

        record["is_valid"] = True
        record["invalid_reason"] = None
        kept_platform_counter[_safe_str(record.get(platform_key)) or "unknown"] += 1
        kept_records.append(record)

    output_records = kept_records + invalid_records if keep_invalid else kept_records
    dg_count = len(dg_records)
    normal_scope = len(kept_records) + dg_count
    stats = {
        "input_total": len(records),
        "kept_total": len(kept_records),
        "dropped_total": len(records) - len(kept_records),
        "invalid_kept_total": len(invalid_records) if keep_invalid else 0,
        "reason_breakdown": dict(reasons),
        "kept_platform_distribution": dict(kept_platform_counter),
        "dg_service_filtered": dg_count,
        "dg_ratio_in_normal_scope": round(dg_count / normal_scope, 4) if normal_scope > 0 else 0.0,
    }
    return {
        "records": output_records,
        "dg_records": dg_records,
        "stats": stats,
        "fallback_used": [],
    }


def _run_hierarchical_clean_data_node(
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str,
    platform_key: str,
    normalize_platform: bool,
    min_length: int,
    deduplicate: bool,
    keep_invalid: bool,
    product_keywords: Sequence[str] | None,
    issue_keywords: Sequence[str] | None,
    llm_client: Any | None,
    llm_max_calls: int,
) -> dict[str, Any]:
    normalized_records: list[dict[str, Any]] = []
    for row in records:
        record = dict(row)
        if normalize_platform:
            raw_platform = record.get(platform_key)
            record[platform_key] = normalize_platform_name(
                raw_platform,
                url=record.get("url"),
                default="unknown",
            )
            if raw_platform is not None:
                record.setdefault("platform_raw", _safe_str(raw_platform))
        normalized_records.append(record)

    posts, comments = _split_posts_comments(normalized_records)
    resolved_product_keywords = _normalize_keywords(product_keywords)
    resolved_issue_keywords = _normalize_keywords(issue_keywords) or _flatten_issue_keywords()

    budget_client: Any | None = None
    if llm_client is not None:
        budget_client = _LLMBudgetClient(llm_client, llm_max_calls)

    post_result = clean_posts_hierarchical(
        posts,
        product_keywords=resolved_product_keywords,
        issue_keywords=resolved_issue_keywords,
        llm_client=budget_client,
        min_len=min_length,
    )
    comment_result = clean_comments_hierarchical(
        comments,
        parent_posts=posts,
        product_keywords=resolved_product_keywords,
        issue_keywords=resolved_issue_keywords,
        llm_client=budget_client,
        min_len=min_length,
    )

    merged_records = [dict(r) for r in post_result["records"]] + [dict(r) for r in comment_result["records"]]
    for row in merged_records:
        _mark_validity(row)

    keep_candidates = [r for r in merged_records if _safe_str(r.get("clean_action")).lower() == "keep"]
    non_keep = [r for r in merged_records if _safe_str(r.get("clean_action")).lower() != "keep"]

    duplicate_records: list[dict[str, Any]] = []
    unique_keep = keep_candidates
    if deduplicate:
        unique_keep, duplicate_records = _deduplicate_keep_records(keep_candidates, text_key=text_key)

    if keep_invalid:
        output_records = unique_keep + non_keep + duplicate_records
    else:
        output_records = unique_keep

    reason_counter: Counter[str] = Counter()
    class_counter: Counter[str] = Counter()
    platform_counter: Counter[str] = Counter()
    for row in merged_records + duplicate_records:
        clean_class = _safe_str(row.get("clean_class")) or "unknown"
        class_counter[clean_class] += 1
        action = _safe_str(row.get("clean_action")).lower()
        if action != "keep":
            reason = _safe_str(row.get("clean_reason")) or "unknown"
            reason_counter[reason] += 1
    for row in unique_keep:
        platform_counter[_safe_str(row.get(platform_key)) or "unknown"] += 1
    dg_records = [
        dict(row)
        for row in merged_records
        if _safe_str(row.get("clean_reason")).lower() == "dg_service"
    ]

    post_stats = dict(post_result.get("stats", {}))
    comment_stats = dict(comment_result.get("stats", {}))
    llm_calls = int(post_stats.get("llm_calls", 0) or 0) + int(comment_stats.get("llm_calls", 0) or 0)
    llm_fallback = int(post_stats.get("llm_fallback", 0) or 0) + int(comment_stats.get("llm_fallback", 0) or 0)

    fallback_used: list[str] = []
    if llm_client is None:
        fallback_used.append("hierarchical_cleaner_llm_not_configured")
    if llm_fallback > 0:
        fallback_used.append("hierarchical_cleaner_llm_fallback")
    if isinstance(budget_client, _LLMBudgetClient) and budget_client.exhausted:
        fallback_used.append("hierarchical_cleaner_llm_budget_exhausted")

    dg_count = len(dg_records)
    normal_scope = len(unique_keep) + dg_count
    stats = {
        "mode": "hierarchical",
        "input_total": len(records),
        "kept_total": len(unique_keep),
        "dropped_total": len(records) - len(unique_keep),
        "invalid_kept_total": len(non_keep) + len(duplicate_records) if keep_invalid else 0,
        "reason_breakdown": dict(reason_counter),
        "clean_class_breakdown": dict(class_counter),
        "kept_platform_distribution": dict(platform_counter),
        "llm_calls": llm_calls,
        "llm_fallback": llm_fallback,
        "llm_budget_max_calls": max(0, int(llm_max_calls)),
        "post_stats": post_stats,
        "comment_stats": comment_stats,
        "dg_service_filtered": dg_count,
        "dg_ratio_in_normal_scope": round(dg_count / normal_scope, 4) if normal_scope > 0 else 0.0,
    }
    return {
        "records": output_records,
        "dg_records": dg_records,
        "stats": stats,
        "fallback_used": fallback_used,
    }


def run_clean_data_node(
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str = "content",
    platform_key: str = "platform",
    normalize_platform: bool = True,
    min_length: int = 8,
    min_chinese_ratio: float = 0.15,
    dg_keywords: Sequence[str] | None = None,
    dg_patterns: Sequence[str] | None = None,
    spam_keywords: Sequence[str] | None = None,
    spam_patterns: Sequence[str] | None = None,
    deduplicate: bool = True,
    keep_invalid: bool = False,
    cleaning_mode: str = "basic",
    product_keywords: Sequence[str] | None = None,
    issue_keywords: Sequence[str] | None = None,
    llm_client: Any | None = None,
    llm_max_calls: int = 300,
) -> dict[str, Any]:
    """
    Clean and deduplicate raw records.

    cleaning_mode:
      - basic: original deterministic filter
      - hierarchical: post/comment layered cleaning with optional LLM judgment
    """
    mode = _safe_str(cleaning_mode).lower() or "basic"
    if mode == "hierarchical":
        return _run_hierarchical_clean_data_node(
            records,
            text_key=text_key,
            platform_key=platform_key,
            normalize_platform=normalize_platform,
            min_length=min_length,
            deduplicate=deduplicate,
            keep_invalid=keep_invalid,
            product_keywords=product_keywords,
            issue_keywords=issue_keywords,
            llm_client=llm_client,
            llm_max_calls=llm_max_calls,
        )

    return _run_basic_clean_data_node(
        records,
        text_key=text_key,
        platform_key=platform_key,
        normalize_platform=normalize_platform,
        min_length=min_length,
        min_chinese_ratio=min_chinese_ratio,
        dg_keywords=dg_keywords,
        dg_patterns=dg_patterns,
        spam_keywords=spam_keywords,
        spam_patterns=spam_patterns,
        deduplicate=deduplicate,
        keep_invalid=keep_invalid,
    )


def clean_records_only(
    records: Sequence[Mapping[str, Any]],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    result = run_clean_data_node(records, **kwargs)
    return list(result["records"])


__all__ = [
    "run_clean_data_node",
    "clean_records_only",
]
