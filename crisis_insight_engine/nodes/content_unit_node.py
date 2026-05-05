from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence


POST_ID_KEYS: tuple[str, ...] = (
    "post_id",
    "note_id",
    "video_id",
    "aweme_id",
    "content_id",
    "platform_content_id",
    "id",
)

COMMENT_ID_KEYS: tuple[str, ...] = ("comment_id", "id", "platform_content_id")

PARENT_ID_KEYS: tuple[str, ...] = (
    "parent_post_id",
    "post_id",
    "note_id",
    "video_id",
    "aweme_id",
    "content_id",
)


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _record_id(record: Mapping[str, Any], keys: Sequence[str], fallback: str) -> str:
    for key in keys:
        value = _safe_str(record.get(key))
        if value:
            return value
    return fallback


def _content(record: Mapping[str, Any]) -> str:
    for key in ("content", "text", "text_clean"):
        value = _safe_str(record.get(key))
        if value:
            return value
    return ""


def _is_comment(record: Mapping[str, Any]) -> bool:
    ctype = _safe_str(record.get("content_type")).lower()
    if ctype and "comment" in ctype:
        return True
    return bool(record.get("is_comment")) or bool(record.get("parent_post_id"))


def _comment_parent_id(record: Mapping[str, Any]) -> str:
    for key in PARENT_ID_KEYS:
        value = _safe_str(record.get(key))
        if value:
            return value
    return ""


def _post_type(post_content: str, post: Mapping[str, Any]) -> str:
    if len(post_content) > 200:
        return "deep_analysis"
    feedback_type = _safe_str(post.get("llm_feedback_type")).lower()
    clean_reason = _safe_str(post.get("clean_reason")).lower()
    if feedback_type in {"complaint", "bug", "payment", "account"} or "issue" in clean_reason:
        return "complaint"
    return "standalone"


def _time_value(record: Mapping[str, Any]) -> Any:
    return record.get("time", record.get("publish_time", record.get("crawl_time")))


def run_content_unit_node(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """
    Build analysis units from cleaned hierarchical records.

    A comments are attached as raw text. B comments are counted only and their
    text is intentionally not included in the unit payload sent to LLM stages.
    """
    posts: list[dict[str, Any]] = []
    comments: list[dict[str, Any]] = []
    for idx, row in enumerate(records, start=1):
        item = dict(row)
        if _is_comment(item):
            item["_fallback_id"] = f"comment_{idx}"
            comments.append(item)
        else:
            item["_fallback_id"] = f"post_{idx}"
            posts.append(item)

    clean_posts = [
        p
        for p in posts
        if _safe_str(p.get("clean_action")).lower() == "keep" and _safe_str(p.get("clean_class")) == "A"
    ]
    post_by_id: dict[str, dict[str, Any]] = {}
    for post in clean_posts:
        post_id = _record_id(post, POST_ID_KEYS, _safe_str(post.get("_fallback_id")) or "post")
        post_by_id[post_id] = post

    a_comments_by_post: dict[str, list[dict[str, Any]]] = defaultdict(list)
    echo_count_by_post: Counter[str] = Counter()
    aggregate_reason_counter: Counter[str] = Counter()
    standalone_comments: list[dict[str, Any]] = []

    for comment in comments:
        clean_class = _safe_str(comment.get("clean_class"))
        action = _safe_str(comment.get("clean_action")).lower()
        parent_id = _comment_parent_id(comment)
        if clean_class == "B" and action == "aggregate_only":
            reason = _safe_str(comment.get("clean_reason")) or "aggregate_only"
            aggregate_reason_counter[reason] += 1
            if parent_id and reason in {"aggregate_only", "weak_or_echo", "short_or_weak", "llm_echo"}:
                echo_count_by_post[parent_id] += 1
            continue
        if clean_class == "A" and action == "keep":
            if parent_id and parent_id in post_by_id:
                a_comments_by_post[parent_id].append(comment)
            else:
                standalone_comments.append(comment)

    units: list[dict[str, Any]] = []
    for idx, post in enumerate(clean_posts, start=1):
        post_id = _record_id(post, POST_ID_KEYS, f"post_{idx}")
        post_content = _content(post)
        a_comments = [_content(c) for c in a_comments_by_post.get(post_id, []) if _content(c)]
        echo_count = int(echo_count_by_post.get(post_id, 0))
        units.append(
            {
                "post_id": post_id,
                "comment_id": post_id,
                "platform": _safe_str(post.get("platform")),
                "time": _time_value(post),
                "content": post_content,
                "post_content": post_content,
                "sentiment": _safe_str(post.get("sentiment")),
                "sentiment_label": _safe_str(post.get("sentiment_label", post.get("sentiment"))),
                "sentiment_score": post.get("sentiment_score"),
                "post_sentiment": _safe_str(post.get("sentiment", post.get("llm_sentiment"))),
                "post_type": _post_type(post_content, post),
                "a_comments": a_comments,
                "echo_count": echo_count,
                "total_reach": 1 + len(a_comments) + echo_count,
                "is_negative": False,
                "source_record_type": "post_unit",
                "source_post": post,
                "source_comment_ids": [
                    _record_id(c, COMMENT_ID_KEYS, _safe_str(c.get("_fallback_id")) or "")
                    for c in a_comments_by_post.get(post_id, [])
                ],
            }
        )

    for idx, comment in enumerate(standalone_comments, start=1):
        comment_id = _record_id(comment, COMMENT_ID_KEYS, f"standalone_comment_{idx}")
        content = _content(comment)
        units.append(
            {
                "post_id": comment_id,
                "comment_id": comment_id,
                "platform": _safe_str(comment.get("platform")),
                "time": _time_value(comment),
                "content": content,
                "post_content": content,
                "sentiment": _safe_str(comment.get("sentiment")),
                "sentiment_label": _safe_str(comment.get("sentiment_label", comment.get("sentiment"))),
                "sentiment_score": comment.get("sentiment_score"),
                "post_sentiment": _safe_str(comment.get("sentiment", comment.get("llm_sentiment"))),
                "post_type": "standalone",
                "a_comments": [],
                "echo_count": 0,
                "total_reach": 1,
                "is_negative": False,
                "source_record_type": "standalone_comment_unit",
                "source_post": comment,
                "source_comment_ids": [comment_id],
            }
        )

    stats = {
        "post_units": len(clean_posts),
        "standalone_comment_units": len(standalone_comments),
        "a_comments": sum(len(v) for v in a_comments_by_post.values()) + len(standalone_comments),
        "echo_count": sum(echo_count_by_post.values()),
        "aggregate_reason_breakdown": dict(aggregate_reason_counter),
        "total_units": len(units),
    }
    return {"records": units, "stats": stats, "fallback_used": []}


__all__ = ["run_content_unit_node"]
