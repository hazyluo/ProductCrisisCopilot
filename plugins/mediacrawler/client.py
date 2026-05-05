from __future__ import annotations

import logging
import re
from typing import Any, Mapping, Sequence

try:
    from loguru import logger as _loguru_logger
except Exception:
    _loguru_logger = None

try:
    from sqlalchemy import bindparam, create_engine, text
    from sqlalchemy.exc import SQLAlchemyError
except Exception:
    bindparam = None
    create_engine = None
    text = None

    class SQLAlchemyError(Exception):
        pass

from schema.comment_schema import Comment

from .mapper import TABLE_MAPPER, map_row
from .settings import get_db_settings


CONTENT_TABLES: tuple[str, ...] = (
    "bilibili_video",
    "douyin_aweme",
    "kuaishou_video",
    "weibo_note",
    "xhs_note",
    "tieba_note",
    "zhihu_content",
)

COMMENT_TABLES: tuple[str, ...] = (
    "bilibili_video_comment",
    "douyin_aweme_comment",
    "kuaishou_video_comment",
    "weibo_note_comment",
    "xhs_note_comment",
    "tieba_note_comment",
    "zhihu_content_comment",
)

CONTENT_TO_COMMENT_TABLE: dict[str, str] = {
    "bilibili_video": "bilibili_video_comment",
    "douyin_aweme": "douyin_aweme_comment",
    "kuaishou_video": "kuaishou_video_comment",
    "weibo_note": "weibo_note_comment",
    "xhs_note": "xhs_note_comment",
    "tieba_note": "tieba_note_comment",
    "zhihu_content": "zhihu_content_comment",
}
COMMENT_TO_CONTENT_TABLE: dict[str, str] = {v: k for k, v in CONTENT_TO_COMMENT_TABLE.items()}

COMMENT_PARENT_ID_COLUMN: dict[str, str] = {
    "bilibili_video_comment": "video_id",
    "douyin_aweme_comment": "aweme_id",
    "kuaishou_video_comment": "video_id",
    "weibo_note_comment": "note_id",
    "xhs_note_comment": "note_id",
    "tieba_note_comment": "note_id",
    "zhihu_content_comment": "content_id",
}
CONTENT_PARENT_ID_CANDIDATES: dict[str, tuple[str, ...]] = {
    "bilibili_video": ("video_id", "id"),
    "douyin_aweme": ("aweme_id", "id"),
    "kuaishou_video": ("video_id", "id"),
    "weibo_note": ("note_id", "id"),
    "xhs_note": ("note_id", "id"),
    "tieba_note": ("note_id", "id"),
    "zhihu_content": ("content_id", "id"),
}

_ALLOWED_TABLES: set[str] = set(CONTENT_TABLES) | set(COMMENT_TABLES) | set(TABLE_MAPPER.keys())


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


class MediaCrawlerClient:
    def __init__(
        self,
        connection_url: str | None = None,
        *,
        echo: bool = False,
        app_logger: Any | None = None,
    ) -> None:
        self._settings = get_db_settings()
        self._connection_url = connection_url or self._settings.connection_url
        self._echo = echo
        self._engine = None
        self.logger = app_logger or _loguru_logger or logging.getLogger(__name__)

    def _require_sqlalchemy(self) -> None:
        if create_engine is None or text is None:
            raise RuntimeError(
                "sqlalchemy is required for MediaCrawlerClient. "
                "Install dependencies: pip install sqlalchemy pymysql"
            )

    def _get_engine(self):
        self._require_sqlalchemy()
        if self._engine is None:
            self._engine = create_engine(self._connection_url, echo=self._echo, future=True)
        return self._engine

    def test_connection(self) -> bool:
        try:
            engine = self._get_engine()
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            self.logger.error(f"MediaCrawler DB connection failed: {exc}")
            return False

    def _validate_table_name(self, table_name: str) -> str:
        normalized = table_name.strip().lower()
        if not normalized:
            raise ValueError("table_name is required")
        if normalized not in _ALLOWED_TABLES:
            raise ValueError(f"table not allowed: {normalized}")
        return normalized

    def _fetch_rows(self, table_name: str, limit: int = 200) -> list[dict[str, Any]]:
        table = self._validate_table_name(table_name)
        if limit <= 0:
            return []

        engine = self._get_engine()
        sql = text(f"SELECT * FROM `{table}` LIMIT :limit")
        try:
            with engine.connect() as conn:
                result = conn.execute(sql, {"limit": int(limit)})
                return [dict(row) for row in result.mappings().all()]
        except SQLAlchemyError as exc:
            self.logger.error(f"Query failed on table {table}: {exc}")
            return []

    def _fetch_rows_by_parent_ids(
        self,
        table_name: str,
        *,
        parent_id_column: str,
        parent_ids: Sequence[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        table = self._validate_table_name(table_name)
        ids = [_safe_str(x) for x in parent_ids if _safe_str(x)]
        if limit <= 0 or not ids:
            return []

        # If subclasses override _fetch_rows (common in tests), use in-memory path directly.
        if getattr(type(self), "_fetch_rows") is not MediaCrawlerClient._fetch_rows:
            scan_limit = max(int(limit), int(limit) * 10)
            rows = self._fetch_rows(table, limit=scan_limit)
            parent_set = set(ids)
            filtered = [r for r in rows if _safe_str(r.get(parent_id_column)) in parent_set]
            return filtered[: int(limit)]

        # Preferred path: SQL-level filter by parent IDs.
        if text is not None and bindparam is not None:
            try:
                engine = self._get_engine()
                sql = text(
                    f"SELECT * FROM `{table}` "
                    f"WHERE `{parent_id_column}` IN :parent_ids "
                    f"LIMIT :limit"
                ).bindparams(bindparam("parent_ids", expanding=True))
                with engine.connect() as conn:
                    result = conn.execute(
                        sql,
                        {"parent_ids": ids, "limit": int(limit)},
                    )
                    return [dict(row) for row in result.mappings().all()]
            except Exception as exc:
                self.logger.warning(
                    f"Parent-ID query failed on table {table}, fallback to in-memory filtering: {exc}"
                )

        # Fallback path for non-DB test doubles / SQL unsupported case.
        scan_limit = max(int(limit), int(limit) * 10)
        rows = self._fetch_rows(table, limit=scan_limit)
        parent_set = set(ids)
        filtered = [r for r in rows if _safe_str(r.get(parent_id_column)) in parent_set]
        return filtered[: int(limit)]

    @staticmethod
    def _row_contains_keyword(row: Mapping[str, Any], keyword: str) -> bool:
        kw = keyword.strip().casefold()
        if not kw:
            return True

        candidates = (
            row.get("title"),
            row.get("desc"),
            row.get("content"),
            row.get("text"),
            row.get("summary"),
            row.get("source_keyword"),
        )
        for value in candidates:
            if value is None:
                continue
            if kw in str(value).casefold():
                return True
        return False

    def _map_rows_to_comments(
        self,
        table_name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        source_keyword: str | None,
        keyword: str | None,
        only_valid: bool,
    ) -> tuple[list[Comment], int, int]:
        comments: list[Comment] = []
        mapper_error = 0
        for row in rows:
            try:
                comments.append(map_row(table_name, dict(row), source_keyword=source_keyword or keyword))
            except Exception:
                mapper_error += 1

        if only_valid:
            comments = [c for c in comments if c.is_valid]

        invalid = sum(1 for c in comments if not c.is_valid)
        return comments, mapper_error, invalid

    def _build_stats(
        self,
        *,
        rows_count: int,
        filtered_count: int,
        mapped_count: int,
        valid_count: int,
        invalid_count: int,
        mapper_error: int,
        filter_mode: str,
        parent_ids_count: int = 0,
    ) -> dict[str, Any]:
        return {
            "rows": int(rows_count),
            "rows_after_keyword_filter": int(filtered_count),
            "mapped": int(mapped_count),
            "valid": int(valid_count),
            "invalid": int(invalid_count),
            "mapper_error": int(mapper_error),
            "filter_mode": filter_mode,
            "parent_ids_count": int(parent_ids_count),
        }

    def _extract_parent_ids_from_content_rows(
        self,
        content_table: str,
        rows: Sequence[Mapping[str, Any]],
    ) -> list[str]:
        candidates = CONTENT_PARENT_ID_CANDIDATES.get(
            content_table,
            ("id", "note_id", "video_id", "aweme_id", "content_id"),
        )
        seen: set[str] = set()
        ids: list[str] = []
        for row in rows:
            value = ""
            for key in candidates:
                value = _safe_str(row.get(key))
                if value:
                    break
            if value and value not in seen:
                ids.append(value)
                seen.add(value)
        return ids

    def fetch_comments_from_table(
        self,
        table_name: str,
        *,
        limit: int = 200,
        keyword: str | None = None,
        source_keyword: str | None = None,
        only_valid: bool = False,
    ) -> tuple[list[Comment], dict[str, Any]]:
        rows = self._fetch_rows(table_name, limit=limit)
        filtered_rows = rows
        filter_mode = "none"
        if keyword:
            filtered_rows = [r for r in rows if self._row_contains_keyword(r, keyword)]
            filter_mode = "keyword"

        comments, mapper_error, invalid = self._map_rows_to_comments(
            table_name,
            filtered_rows,
            source_keyword=source_keyword,
            keyword=keyword,
            only_valid=only_valid,
        )
        stats = self._build_stats(
            rows_count=len(rows),
            filtered_count=len(filtered_rows),
            mapped_count=len(comments),
            valid_count=len(comments) - invalid,
            invalid_count=invalid,
            mapper_error=mapper_error,
            filter_mode=filter_mode,
            parent_ids_count=0,
        )
        return comments, stats

    def fetch_comments_from_table_by_parent_ids(
        self,
        table_name: str,
        *,
        parent_ids: Sequence[str],
        limit: int = 500,
        source_keyword: str | None = None,
        only_valid: bool = False,
    ) -> tuple[list[Comment], dict[str, Any]]:
        table = self._validate_table_name(table_name)
        parent_id_column = COMMENT_PARENT_ID_COLUMN.get(table)
        ids = [_safe_str(x) for x in parent_ids if _safe_str(x)]
        if not parent_id_column:
            # Defensive fallback if the table mapping is incomplete.
            return self.fetch_comments_from_table(
                table,
                limit=limit,
                keyword=None,
                source_keyword=source_keyword,
                only_valid=only_valid,
            )
        if not ids:
            stats = self._build_stats(
                rows_count=0,
                filtered_count=0,
                mapped_count=0,
                valid_count=0,
                invalid_count=0,
                mapper_error=0,
                filter_mode="parent_id_linked",
                parent_ids_count=0,
            )
            return [], stats

        rows = self._fetch_rows_by_parent_ids(
            table,
            parent_id_column=parent_id_column,
            parent_ids=ids,
            limit=limit,
        )
        comments, mapper_error, invalid = self._map_rows_to_comments(
            table,
            rows,
            source_keyword=source_keyword,
            keyword=None,
            only_valid=only_valid,
        )
        stats = self._build_stats(
            rows_count=len(rows),
            filtered_count=len(rows),
            mapped_count=len(comments),
            valid_count=len(comments) - invalid,
            invalid_count=invalid,
            mapper_error=mapper_error,
            filter_mode="parent_id_linked",
            parent_ids_count=len(ids),
        )
        return comments, stats

    def fetch_from_tables(
        self,
        tables: Sequence[str],
        *,
        limit_per_table: int = 200,
        keyword: str | None = None,
        source_keyword: str | None = None,
        only_valid: bool = False,
    ) -> tuple[list[Comment], dict[str, Any]]:
        normalized_tables = [self._validate_table_name(t) for t in tables]
        requested = set(normalized_tables)

        all_comments: list[Comment] = []
        table_stats: dict[str, dict[str, Any]] = {}
        parent_ids_by_comment_table: dict[str, list[str]] = {}

        for table in normalized_tables:
            if table in CONTENT_TABLES:
                rows = self._fetch_rows(table, limit=limit_per_table)
                filtered_rows = rows
                filter_mode = "none"
                if keyword:
                    filtered_rows = [r for r in rows if self._row_contains_keyword(r, keyword)]
                    filter_mode = "keyword"

                comments, mapper_error, invalid = self._map_rows_to_comments(
                    table,
                    filtered_rows,
                    source_keyword=source_keyword,
                    keyword=keyword,
                    only_valid=only_valid,
                )
                table_stats[table] = self._build_stats(
                    rows_count=len(rows),
                    filtered_count=len(filtered_rows),
                    mapped_count=len(comments),
                    valid_count=len(comments) - invalid,
                    invalid_count=invalid,
                    mapper_error=mapper_error,
                    filter_mode=filter_mode,
                    parent_ids_count=0,
                )
                all_comments.extend(comments)

                if keyword:
                    comment_table = CONTENT_TO_COMMENT_TABLE.get(table)
                    if comment_table and comment_table in requested:
                        parent_ids_by_comment_table[comment_table] = self._extract_parent_ids_from_content_rows(
                            table,
                            filtered_rows,
                        )
                continue

            if table in COMMENT_TABLES and keyword:
                linked_content_table = COMMENT_TO_CONTENT_TABLE.get(table)
                if linked_content_table and linked_content_table in requested:
                    parent_ids = parent_ids_by_comment_table.get(table, [])
                    comments, stats = self.fetch_comments_from_table_by_parent_ids(
                        table,
                        parent_ids=parent_ids,
                        limit=limit_per_table,
                        source_keyword=source_keyword or keyword,
                        only_valid=only_valid,
                    )
                    table_stats[table] = stats
                    all_comments.extend(comments)
                    continue

            # Legacy path: direct table query (keyword filter may apply for comment-only pulls).
            comments, stats = self.fetch_comments_from_table(
                table,
                limit=limit_per_table,
                keyword=keyword,
                source_keyword=source_keyword,
                only_valid=only_valid,
            )
            table_stats[table] = stats
            all_comments.extend(comments)

        invalid = sum(1 for c in all_comments if not c.is_valid)
        total_mapper_error = sum(int(v.get("mapper_error", 0) or 0) for v in table_stats.values())
        summary = {
            "tables": len(normalized_tables),
            "total_comments": len(all_comments),
            "valid": len(all_comments) - invalid,
            "invalid": invalid,
            "mapper_error": total_mapper_error,
        }
        return all_comments, {"summary": summary, "by_table": table_stats}

    def fetch_content_tables(
        self,
        *,
        limit_per_table: int = 200,
        keyword: str | None = None,
        source_keyword: str | None = None,
        only_valid: bool = False,
    ) -> tuple[list[Comment], dict[str, Any]]:
        return self.fetch_from_tables(
            CONTENT_TABLES,
            limit_per_table=limit_per_table,
            keyword=keyword,
            source_keyword=source_keyword,
            only_valid=only_valid,
        )

    def fetch_comment_tables(
        self,
        *,
        limit_per_table: int = 200,
        keyword: str | None = None,
        source_keyword: str | None = None,
        only_valid: bool = False,
    ) -> tuple[list[Comment], dict[str, Any]]:
        return self.fetch_from_tables(
            COMMENT_TABLES,
            limit_per_table=limit_per_table,
            keyword=keyword,
            source_keyword=source_keyword,
            only_valid=only_valid,
        )


def normalize_table_name(table_name: str) -> str:
    return re.sub(r"\s+", "", table_name.strip().lower())
