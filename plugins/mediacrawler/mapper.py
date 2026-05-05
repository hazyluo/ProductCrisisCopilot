from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

from schema.comment_schema import Comment, ContentType

_PLATFORM_BILIBILI = "bilibili"
_EMPTY_CONTENT_PLACEHOLDER = "[empty_content]"


def _first_non_empty(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text and text.casefold() not in {"null", "none"}:
            return text
    return ""


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    try:
        if isinstance(value, str):
            cleaned = value.strip().replace(",", "")
            if not cleaned:
                return default
            number = int(float(cleaned))
        else:
            number = int(float(value))
        return max(number, 0)
    except (TypeError, ValueError):
        return default


def _safe_abs_url(value: Any) -> str | None:
    text = _first_non_empty(value)
    if not text:
        return None
    if re.match(r"^https?://", text, flags=re.IGNORECASE):
        return text
    return None


def _ensure_timezone_aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_datetime_any(value: Any) -> datetime | None:
    if value is None:
        return None

    if isinstance(value, datetime):
        return _ensure_timezone_aware(value)

    text = str(value).strip()
    if not text:
        return None

    # Numeric timestamps: auto-detect seconds vs milliseconds.
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        number = float(text)
        seconds = number / 1000.0 if abs(number) >= 1e12 else number
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None

    # ISO-like string parsing, preserving explicit timezone info.
    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return _ensure_timezone_aware(dt)


def map_bilibili_video(row: dict[str, Any], source_keyword: str | None = None) -> Comment:
    content = _first_non_empty(
        row.get("title"),
        row.get("desc"),
        row.get("content"),
        row.get("text"),
    )

    is_valid = True
    invalid_reason = None
    if not content:
        content = _EMPTY_CONTENT_PLACEHOLDER
        is_valid = False
        invalid_reason = "empty_content"

    platform_content_id = _first_non_empty(
        row.get("video_id"),
        row.get("bvid"),
        row.get("aid"),
        row.get("id"),
    )

    url = _safe_abs_url(row.get("url"))
    if url is None:
        bvid = _first_non_empty(row.get("bvid"))
        if bvid:
            url = f"https://www.bilibili.com/video/{bvid}"

    publish_time = parse_datetime_any(
        _first_non_empty(
            row.get("publish_time"),
            row.get("pub_time"),
            row.get("create_time"),
            row.get("ctime"),
        )
    )
    crawl_time = parse_datetime_any(
        _first_non_empty(
            row.get("crawl_time"),
            row.get("add_ts"),
            row.get("collected_at"),
        )
    )

    likes = _safe_int(row.get("like") if "like" in row else row.get("likes"))
    comment_count = _safe_int(
        row.get("comment") if "comment" in row else row.get("comments")
    )
    shares = _safe_int(row.get("share") if "share" in row else row.get("shares"))
    views = _safe_int(
        row.get("view")
        if "view" in row
        else row.get("views")
        if "views" in row
        else row.get("play")
        if "play" in row
        else row.get("play_count")
    )

    return Comment(
        content=content,
        platform=_PLATFORM_BILIBILI,
        content_type=ContentType.VIDEO,
        platform_content_id=platform_content_id or None,
        author_nickname=_first_non_empty(
            row.get("nickname"),
            row.get("author"),
            row.get("author_nickname"),
            row.get("uname"),
        )
        or None,
        publish_time=publish_time,
        crawl_time=crawl_time,
        likes=likes,
        comment_count=comment_count,
        shares=shares,
        views=views,
        url=url,
        source_keyword=source_keyword or _first_non_empty(row.get("source_keyword")) or None,
        is_valid=is_valid,
        invalid_reason=invalid_reason,
    )

def map_batch_bilibili_videos(
    rows: list[dict[str, Any]],
    source_keyword: str | None = None,
) -> tuple[list[Comment], dict[str, int]]:
    comments: list[Comment] = []
    invalid = 0
    mapper_error = 0

    for row in rows:
        comment = map_bilibili_video(row, source_keyword=source_keyword)
        comments.append(comment)
        if not comment.is_valid:
            invalid += 1
        if comment.invalid_reason == "mapper_invalid":
            mapper_error += 1

    stats = {
        "total": len(rows),
        "invalid": invalid,
        "mapper_error": mapper_error,
        "valid": len(rows) - invalid,
    }
    return comments, stats


def _infer_platform_from_table(table_name: str) -> str:
    name = table_name.strip().lower()
    if name.startswith("bilibili_"):
        return "bilibili"
    if name.startswith("douyin_"):
        return "douyin"
    if name.startswith("kuaishou_"):
        return "kuaishou"
    if name.startswith("weibo_"):
        return "weibo"
    if name.startswith("xhs_"):
        return "xhs"
    if name.startswith("tieba_"):
        return "tieba"
    if name.startswith("zhihu_"):
        return "zhihu"
    return "unknown"


def map_generic_row(
    row: dict[str, Any],
    *,
    platform: str,
    content_type: ContentType,
    source_keyword: str | None = None,
) -> Comment:
    content = _first_non_empty(
        row.get("content"),
        row.get("text"),
        row.get("desc"),
        row.get("title"),
        row.get("summary"),
    )

    is_valid = True
    invalid_reason = None
    if not content:
        content = _EMPTY_CONTENT_PLACEHOLDER
        is_valid = False
        invalid_reason = "empty_content"

    entity_id = _first_non_empty(
        row.get("id"),
        row.get("note_id"),
        row.get("video_id"),
        row.get("aweme_id"),
        row.get("post_id"),
    )

    publish_time = parse_datetime_any(
        _first_non_empty(
            row.get("publish_time"),
            row.get("create_time"),
            row.get("pub_time"),
            row.get("ctime"),
        )
    )
    crawl_time = parse_datetime_any(
        _first_non_empty(
            row.get("crawl_time"),
            row.get("add_ts"),
            row.get("collected_at"),
            row.get("updated_at"),
        )
    )

    return Comment(
        content=content,
        platform=platform,
        content_type=content_type,
        platform_content_id=entity_id or None,
        author_nickname=_first_non_empty(
            row.get("nickname"),
            row.get("author"),
            row.get("author_nickname"),
            row.get("user_name"),
            row.get("uname"),
        )
        or None,
        publish_time=publish_time,
        crawl_time=crawl_time,
        likes=_safe_int(row.get("like") if "like" in row else row.get("likes")),
        comment_count=_safe_int(
            row.get("comment") if "comment" in row else row.get("comments")
        ),
        shares=_safe_int(row.get("share") if "share" in row else row.get("shares")),
        views=_safe_int(
            row.get("view")
            if "view" in row
            else row.get("views")
            if "views" in row
            else row.get("play")
        ),
        url=_safe_abs_url(row.get("url")),
        source_keyword=source_keyword or _first_non_empty(row.get("source_keyword")) or None,
        is_valid=is_valid,
        invalid_reason=invalid_reason,
    )


TABLE_MAPPER: dict[str, Any] = {
    "bilibili_video": map_bilibili_video,
}


def map_row(
    table_name: str,
    row: dict[str, Any],
    source_keyword: str | None = None,
) -> Comment:
    table = table_name.strip().lower()
    mapper = TABLE_MAPPER.get(table)
    if mapper is not None:
        return mapper(row, source_keyword=source_keyword)

    content_type = ContentType.COMMENT if table.endswith("_comment") else ContentType.CONTENT
    platform = _infer_platform_from_table(table)
    return map_generic_row(
        row,
        platform=platform,
        content_type=content_type,
        source_keyword=source_keyword,
    )
