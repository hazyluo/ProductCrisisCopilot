from __future__ import annotations

from dataclasses import fields
from datetime import datetime
from enum import Enum
import json
from pathlib import Path
import re
from typing import Any

from config import CollectionConfig
from plugins.mediacrawler.adapter import MediaCrawlerAdapter
from plugins.taptap import TapTapReviewClient
from schema.comment_schema import Comment


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value


def serialize_comment(comment: Comment) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for field in fields(comment):
        payload[field.name] = _to_jsonable(getattr(comment, field.name))
    return payload


def _load_review_ids(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Review ids file not found: {path}")
    ids: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        matches = re.findall(r"(?:review/|review_id=|id=)?(\d{5,})", text)
        for review_id in matches:
            if review_id not in seen:
                ids.append(review_id)
                seen.add(review_id)
    if not ids:
        raise ValueError(f"No TapTap review ids found in: {path}")
    return ids


def _fetch_taptap_review_id_batch(
    client: TapTapReviewClient,
    review_ids: list[str],
    *,
    app_id: str | None,
    include_replies: bool,
    reply_limit: int,
) -> tuple[list[Comment], dict[str, Any]]:
    comments: list[Comment] = []
    detail_count = 0
    reply_count = 0
    errors: list[dict[str, str]] = []

    for review_id in review_ids:
        try:
            detail_comments, _detail_stats = client.fetch_review_detail(review_id, app_id=app_id)
            comments.extend(detail_comments)
            detail_count += len(detail_comments)
        except Exception as exc:
            errors.append({"review_id": review_id, "stage": "detail", "error": str(exc)})
            continue

        if not include_replies:
            continue
        try:
            reply_comments, _reply_stats = client.fetch_review_comments(review_id, app_id=app_id, limit=reply_limit)
            comments.extend(reply_comments)
            reply_count += len(reply_comments)
        except Exception as exc:
            errors.append({"review_id": review_id, "stage": "replies", "error": str(exc)})

    return comments, {
        "source": "taptap_review_id_batch",
        "review_ids": len(review_ids),
        "details": detail_count,
        "replies": reply_count,
        "include_review_replies": include_replies,
        "errors": errors,
        "returned": len(comments),
    }


def fetch_comments(
    config: CollectionConfig,
    adapter: MediaCrawlerAdapter | None = None,
    taptap_client: TapTapReviewClient | None = None,
) -> tuple[list[Comment], dict[str, Any]]:
    platform = (config.platform or "taptap").strip().lower()
    if platform in {"", "all", "taptap", "tap"} and adapter is None:
        review_detail_id = (config.review_detail_id or "").strip()
        review_id = (config.review_id or "").strip()
        app_id = (config.app_id or "").strip()
        if not app_id and (config.product or "").strip().isdigit():
            app_id = (config.product or "").strip()
        client = taptap_client or TapTapReviewClient()
        if config.review_ids_file:
            review_ids = _load_review_ids(Path(config.review_ids_file))
            return _fetch_taptap_review_id_batch(
                client,
                review_ids,
                app_id=app_id or None,
                include_replies=config.include_review_replies,
                reply_limit=config.limit_per_table,
            )
        if review_detail_id:
            return client.fetch_review_detail(review_detail_id, app_id=app_id or None)
        if review_id:
            return client.fetch_review_comments(review_id, app_id=app_id or None, limit=config.limit_per_table)
        if not app_id:
            raise ValueError("TapTap app_id is required. Pass --app-id, or use a numeric --product as app_id.")
        return client.fetch_reviews(app_id, limit=config.limit_per_table)

    if platform in {"weibo", "wb", "微博"}:
        raise ValueError("Weibo crawling is disabled. Use platform=taptap with --app-id.")

    adapter_instance = adapter or MediaCrawlerAdapter()
    return adapter_instance.fetch_comments_with_stats(
        product=config.product,
        platform=config.platform,
        start_date=config.start_date,
        end_date=config.end_date,
        limit_per_table=config.limit_per_table,
        include_content_tables=config.include_content_tables,
        include_comment_tables=config.include_comment_tables,
        only_valid=config.only_valid,
    )


def save_comments_jsonl(comments: list[Comment], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        for comment in comments:
            fp.write(json.dumps(serialize_comment(comment), ensure_ascii=False) + "\n")
    return output_path


def run_load_data_node(
    config: CollectionConfig,
    adapter: MediaCrawlerAdapter | None = None,
    taptap_client: TapTapReviewClient | None = None,
) -> dict[str, Any]:
    comments, stats = fetch_comments(config, adapter=adapter, taptap_client=taptap_client)
    output_path = save_comments_jsonl(comments, config.normalized_output_path())
    return {
        "output_path": str(output_path),
        "collected": len(comments),
        "stats": stats,
    }
