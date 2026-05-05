from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Any, Sequence

from schema.comment_schema import Comment

from .client import COMMENT_TABLES, CONTENT_TABLES, MediaCrawlerClient
from .mapper import parse_datetime_any

_PLATFORM_ALIASES: dict[str, str] = {
    "all": "all",
    "bili": "bilibili",
    "bilibili": "bilibili",
    "douyin": "douyin",
    "dy": "douyin",
    "kuaishou": "kuaishou",
    "ks": "kuaishou",
    "xhs": "xhs",
    "xiaohongshu": "xhs",
    "tieba": "tieba",
    "zhihu": "zhihu",
}


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_bound(value: str | datetime | None, *, end_of_day: bool) -> datetime | None:
    if value is None:
        return None

    parsed = parse_datetime_any(value)
    if parsed is None:
        raise ValueError(f"invalid datetime value: {value}")

    # If user passed YYYY-MM-DD, treat end bound as end of day.
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        parsed = _to_utc(parsed)
        if end_of_day:
            return parsed + timedelta(days=1) - timedelta(microseconds=1)
        return parsed

    return _to_utc(parsed)


class MediaCrawlerAdapter:
    def __init__(self, client: MediaCrawlerClient | None = None) -> None:
        self.client = client or MediaCrawlerClient()

    def _resolve_tables(
        self,
        platform: str | None,
        *,
        include_content_tables: bool,
        include_comment_tables: bool,
    ) -> list[str]:
        platform_key = _PLATFORM_ALIASES.get((platform or "all").strip().lower())
        if platform_key is None:
            if (platform or "").strip().lower() in {"weibo", "wb", "微博"}:
                raise ValueError("Weibo crawling is disabled")
            raise ValueError(f"unsupported platform: {platform}")

        if not include_content_tables and not include_comment_tables:
            raise ValueError("at least one of include_content_tables/include_comment_tables must be True")

        if platform_key == "all":
            tables: list[str] = []
            if include_content_tables:
                tables.extend(t for t in CONTENT_TABLES if not t.startswith("weibo_"))
            if include_comment_tables:
                tables.extend(t for t in COMMENT_TABLES if not t.startswith("weibo_"))
            return tables

        tables = []
        if include_content_tables:
            tables.extend([t for t in CONTENT_TABLES if t.startswith(f"{platform_key}_")])
        if include_comment_tables:
            tables.extend([t for t in COMMENT_TABLES if t.startswith(f"{platform_key}_")])
        return tables

    @staticmethod
    def _filter_time_window(
        comments: Sequence[Comment],
        start: datetime | None,
        end: datetime | None,
    ) -> list[Comment]:
        if start is None and end is None:
            return list(comments)

        result: list[Comment] = []
        for comment in comments:
            anchor = comment.publish_time or comment.crawl_time
            if anchor is None:
                continue
            anchor = _to_utc(anchor)
            if start is not None and anchor < start:
                continue
            if end is not None and anchor > end:
                continue
            result.append(comment)
        return result

    def fetch_comments(
        self,
        product: str | None = None,
        platform: str | None = None,
        start_date: str | datetime | None = None,
        end_date: str | datetime | None = None,
        *,
        limit_per_table: int = 200,
        include_content_tables: bool = True,
        include_comment_tables: bool = True,
        only_valid: bool = True,
    ) -> list[Comment]:
        comments, _ = self.fetch_comments_with_stats(
            product=product,
            platform=platform,
            start_date=start_date,
            end_date=end_date,
            limit_per_table=limit_per_table,
            include_content_tables=include_content_tables,
            include_comment_tables=include_comment_tables,
            only_valid=only_valid,
        )
        return comments

    def fetch_comments_with_stats(
        self,
        product: str | None = None,
        platform: str | None = None,
        start_date: str | datetime | None = None,
        end_date: str | datetime | None = None,
        *,
        limit_per_table: int = 200,
        include_content_tables: bool = True,
        include_comment_tables: bool = True,
        only_valid: bool = True,
    ) -> tuple[list[Comment], dict[str, Any]]:
        tables = self._resolve_tables(
            platform,
            include_content_tables=include_content_tables,
            include_comment_tables=include_comment_tables,
        )
        start = _parse_bound(start_date, end_of_day=False)
        end = _parse_bound(end_date, end_of_day=True)

        comments, upstream_stats = self.client.fetch_from_tables(
            tables,
            limit_per_table=limit_per_table,
            keyword=product,
            source_keyword=product,
            only_valid=False,
        )
        comments = self._filter_time_window(comments, start, end)
        if only_valid:
            comments = [c for c in comments if c.is_valid]

        invalid = sum(1 for c in comments if not c.is_valid)
        adapter_stats = {
            "returned": len(comments),
            "valid": len(comments) - invalid,
            "invalid": invalid,
        }
        return comments, {"upstream": upstream_stats, "adapter": adapter_stats}


def fetch_comments(
    product: str | None = None,
    platform: str | None = None,
    start_date: str | datetime | None = None,
    end_date: str | datetime | None = None,
    *,
    limit_per_table: int = 200,
    include_content_tables: bool = True,
    include_comment_tables: bool = True,
    only_valid: bool = True,
) -> list[Comment]:
    return MediaCrawlerAdapter().fetch_comments(
        product=product,
        platform=platform,
        start_date=start_date,
        end_date=end_date,
        limit_per_table=limit_per_table,
        include_content_tables=include_content_tables,
        include_comment_tables=include_comment_tables,
        only_valid=only_valid,
    )
