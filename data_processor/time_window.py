from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
import re
from typing import Any

from schema.comment_schema import Comment


def to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_datetime_any(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return to_utc(value)

    text = str(value).strip()
    if not text:
        return None

    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        number = float(text)
        seconds = number / 1000.0 if abs(number) >= 1e12 else number
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None

    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return to_utc(parsed)


def parse_time_bound(value: str | datetime | None, *, end_of_day: bool = False) -> datetime | None:
    if value is None:
        return None
    parsed = parse_datetime_any(value)
    if parsed is None:
        raise ValueError(f"invalid datetime value: {value}")

    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        if end_of_day:
            return parsed + timedelta(days=1) - timedelta(microseconds=1)
    return parsed


def extract_anchor_time(item: Comment | Mapping[str, Any]) -> datetime | None:
    if isinstance(item, Comment):
        anchor = item.publish_time or item.crawl_time
        if anchor is None:
            return None
        return to_utc(anchor)

    publish = parse_datetime_any(item.get("publish_time"))
    crawl = parse_datetime_any(item.get("crawl_time"))
    return publish or crawl


def in_time_window(
    dt: datetime | None,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> bool:
    if dt is None:
        return False
    value = to_utc(dt)
    if start is not None and value < to_utc(start):
        return False
    if end is not None and value > to_utc(end):
        return False
    return True


def filter_by_time_window(
    items: Sequence[Comment | Mapping[str, Any]],
    *,
    start: str | datetime | None = None,
    end: str | datetime | None = None,
    include_no_time: bool = False,
    time_getter: Callable[[Comment | Mapping[str, Any]], datetime | None] | None = None,
) -> list[Comment | Mapping[str, Any]]:
    start_dt = parse_time_bound(start, end_of_day=False)
    end_dt = parse_time_bound(end, end_of_day=True)
    getter = time_getter or extract_anchor_time

    filtered: list[Comment | Mapping[str, Any]] = []
    for item in items:
        anchor = getter(item)
        if anchor is None:
            if include_no_time:
                filtered.append(item)
            continue
        if in_time_window(anchor, start=start_dt, end=end_dt):
            filtered.append(item)
    return filtered


def count_by_day(
    items: Sequence[Comment | Mapping[str, Any]],
    *,
    start: str | datetime | None = None,
    end: str | datetime | None = None,
    time_getter: Callable[[Comment | Mapping[str, Any]], datetime | None] | None = None,
) -> dict[date, int]:
    filtered = filter_by_time_window(
        items,
        start=start,
        end=end,
        include_no_time=False,
        time_getter=time_getter,
    )
    getter = time_getter or extract_anchor_time
    counts: Counter[date] = Counter()
    for item in filtered:
        anchor = getter(item)
        if anchor is None:
            continue
        counts[to_utc(anchor).date()] += 1
    return dict(sorted(counts.items(), key=lambda x: x[0]))
