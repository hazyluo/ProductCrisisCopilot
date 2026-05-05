from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import re
from typing import Any

from schema.comment_schema import Comment

from .deduplicator import deduplicate_records

DEFAULT_SPAM_KEYWORDS: tuple[str, ...] = (
    "\u52a0\u6211\u5fae\u4fe1",
    "\u70b9\u51fb\u94fe\u63a5",
    "\u79c1\u4fe1\u9886\u53d6",
    "\u626b\u7801\u5173\u6ce8",
    "\u8f6c\u53d1\u62bd\u5956",
    "\u70b9\u8d5e\u8bc4\u8bba\u62bd",
)
DEFAULT_SPAM_PATTERNS: tuple[str, ...] = DEFAULT_SPAM_KEYWORDS
DEFAULT_DG_KEYWORDS: tuple[str, ...] = (
    "代肝",
    "代练",
    "陪玩",
    "接单",
    "接代",
    "可接",
    "包月",
    "上号",
    "托管",
    "纯手搓",
    "纯手打",
    "工作室",
    "带价",
    "报价",
    "私聊",
    "私信",
    "联系我",
    "加v",
    "加微",
    "wx",
    "vx",
    "q群",
)
DEFAULT_DG_PATTERNS: tuple[str, ...] = (
    r"(代肝|代练|陪玩|有偿代)",
    r"(接单|接代|可接|排单|上号|托管|包月)",
    r"(纯手搓|纯手打|工作室|脚本代)",
    r"(带价|报价|私聊|私信|联系我|加[微v]|wx|vx|q群)",
    r"(?:^|[\s\W])r[\s\W]{0,2}(?:单|代|接|来|滴滴|dd|可接|私)(?:$|[\s\W])",
    r"(?:单|接|收)[\s\W]{0,2}r(?:$|[\s\W])",
    r"(?:🐟|鱼).{0,3}(接|单|代|肝|来)",
    r"(接|收).{0,3}(?:🐟|鱼)",
)
NULL_TEXT_VALUES: set[str] = {"", "null", "none"}


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def is_empty_like_text(value: Any) -> bool:
    text = normalize_text(value)
    if not text:
        return True
    return text.casefold() in NULL_TEXT_VALUES


def chinese_char_ratio(value: Any) -> float:
    text = normalize_text(value)
    meaningful_chars = [ch for ch in text if not ch.isspace()]
    if not meaningful_chars:
        return 0.0

    chinese_count = sum(1 for ch in meaningful_chars if "\u4e00" <= ch <= "\u9fff")
    return chinese_count / len(meaningful_chars)


def contains_spam_keyword(
    value: Any,
    spam_keywords: Sequence[str] | None = None,
) -> bool:
    text = normalize_text(value)
    keywords = tuple(spam_keywords) if spam_keywords is not None else DEFAULT_SPAM_KEYWORDS
    return any(keyword in text for keyword in keywords)


def contains_spam_pattern(
    value: Any,
    spam_patterns: Sequence[str] | None = None,
) -> bool:
    text = normalize_text(value)
    patterns = tuple(spam_patterns) if spam_patterns is not None else DEFAULT_SPAM_PATTERNS
    return any(re.search(pattern, text) is not None for pattern in patterns)


def is_spam_text(
    value: Any,
    spam_keywords: Sequence[str] | None = None,
    spam_patterns: Sequence[str] | None = None,
) -> bool:
    # Prefer regex only when patterns are explicitly provided.
    # Otherwise use keyword contains checks to avoid duplicate matching work.
    if spam_patterns is not None:
        return contains_spam_pattern(value, spam_patterns=spam_patterns)
    return contains_spam_keyword(value, spam_keywords=spam_keywords)


def is_dg_service_text(
    value: Any,
    dg_keywords: Sequence[str] | None = None,
    dg_patterns: Sequence[str] | None = None,
) -> bool:
    text = normalize_text(value)
    if not text:
        return False

    keywords = tuple(dg_keywords) if dg_keywords is not None else DEFAULT_DG_KEYWORDS
    if any(keyword in text for keyword in keywords):
        return True

    patterns = tuple(dg_patterns) if dg_patterns is not None else DEFAULT_DG_PATTERNS
    return any(re.search(pattern, text, flags=re.IGNORECASE) is not None for pattern in patterns)


def should_drop_text(
    value: Any,
    min_length: int = 8,
    spam_keywords: Sequence[str] | None = None,
    spam_patterns: Sequence[str] | None = None,
    dg_keywords: Sequence[str] | None = None,
    dg_patterns: Sequence[str] | None = None,
    min_chinese_ratio: float = 0.15,
) -> bool:
    text = normalize_text(value)

    if is_empty_like_text(text):
        return True
    if len(text) < min_length:
        return True
    if is_dg_service_text(text, dg_keywords=dg_keywords, dg_patterns=dg_patterns):
        return True
    if is_spam_text(text, spam_keywords=spam_keywords, spam_patterns=spam_patterns):
        return True
    if chinese_char_ratio(text) < min_chinese_ratio:
        return True

    return False


def ensure_timezone_aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def clean_comment(
    comment: Comment,
    min_length: int = 8,
    spam_keywords: Sequence[str] | None = None,
    spam_patterns: Sequence[str] | None = None,
    dg_keywords: Sequence[str] | None = None,
    dg_patterns: Sequence[str] | None = None,
    min_chinese_ratio: float = 0.15,
) -> Comment:
    text = comment.content

    if is_empty_like_text(text):
        comment.is_valid = False
        comment.invalid_reason = "empty"
        return comment

    if len(normalize_text(text)) < min_length:
        comment.is_valid = False
        comment.invalid_reason = "too_short"
        return comment

    if is_dg_service_text(text, dg_keywords=dg_keywords, dg_patterns=dg_patterns):
        comment.is_valid = False
        comment.invalid_reason = "dg_service"
        return comment

    if is_spam_text(text, spam_keywords=spam_keywords, spam_patterns=spam_patterns):
        comment.is_valid = False
        comment.invalid_reason = "spam_link"
        return comment

    if chinese_char_ratio(text) < min_chinese_ratio:
        comment.is_valid = False
        comment.invalid_reason = "no_chinese"
        return comment

    comment.is_valid = True
    comment.invalid_reason = None
    comment.publish_time = ensure_timezone_aware(comment.publish_time)
    comment.crawl_time = ensure_timezone_aware(comment.crawl_time)
    return comment


def clean_batch(
    comments: Sequence[Comment],
    min_length: int = 8,
    spam_keywords: Sequence[str] | None = None,
    spam_patterns: Sequence[str] | None = None,
    dg_keywords: Sequence[str] | None = None,
    dg_patterns: Sequence[str] | None = None,
    min_chinese_ratio: float = 0.15,
) -> list[Comment]:
    return [
        clean_comment(
            comment,
            min_length=min_length,
            spam_keywords=spam_keywords,
            spam_patterns=spam_patterns,
            dg_keywords=dg_keywords,
            dg_patterns=dg_patterns,
            min_chinese_ratio=min_chinese_ratio,
        )
        for comment in comments
    ]


def filter_valid(comments: Sequence[Comment]) -> list[Comment]:
    return [comment for comment in comments if comment.is_valid]


def clean_text_records(
    records: Sequence[Mapping[str, Any]],
    text_key: str = "content",
    min_length: int = 8,
    spam_keywords: Sequence[str] | None = None,
    spam_patterns: Sequence[str] | None = None,
    dg_keywords: Sequence[str] | None = None,
    dg_patterns: Sequence[str] | None = None,
    min_chinese_ratio: float = 0.15,
    deduplicate: bool = True,
) -> list[Mapping[str, Any]]:
    cleaned: list[Mapping[str, Any]] = []

    for record in records:
        text = record.get(text_key)
        if text is None:
            text = record.get("content")
        if text is None:
            text = record.get("text")

        if should_drop_text(
            text,
            min_length=min_length,
            spam_keywords=spam_keywords,
            spam_patterns=spam_patterns,
            dg_keywords=dg_keywords,
            dg_patterns=dg_patterns,
            min_chinese_ratio=min_chinese_ratio,
        ):
            continue
        cleaned.append(record)

    if deduplicate:
        return deduplicate_records(cleaned, text_key=text_key)
    return cleaned
