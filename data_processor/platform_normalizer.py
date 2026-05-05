from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import re
from typing import Any
from urllib.parse import urlparse


CANONICAL_PLATFORMS: tuple[str, ...] = (
    "bilibili",
    "douyin",
    "kuaishou",
    "weibo",
    "xhs",
    "tieba",
    "zhihu",
    "app_store",
    "qq_group",
    "discord",
    "unknown",
)

PLATFORM_ALIASES: dict[str, tuple[str, ...]] = {
    "bilibili": ("bilibili", "bili", "b站", "哔哩哔哩", "哔哩"),
    "douyin": ("douyin", "dy", "抖音", "抖"),
    "kuaishou": ("kuaishou", "ks", "快手"),
    "weibo": ("weibo", "wb", "微博", "新浪微博"),
    "xhs": ("xhs", "xiaohongshu", "red", "小红书", "小红薯"),
    "tieba": ("tieba", "贴吧", "百度贴吧"),
    "zhihu": ("zhihu", "知乎"),
    "app_store": ("appstore", "app_store", "苹果商店", "应用商店", "ios商店", "安卓商店"),
    "qq_group": ("qq", "qq群", "qqgroup", "qq_group"),
    "discord": ("discord",),
}

HOST_HINTS: dict[str, str] = {
    "bilibili.com": "bilibili",
    "douyin.com": "douyin",
    "iesdouyin.com": "douyin",
    "kuaishou.com": "kuaishou",
    "weibo.com": "weibo",
    "xiaohongshu.com": "xhs",
    "xhslink.com": "xhs",
    "tieba.baidu.com": "tieba",
    "zhihu.com": "zhihu",
    "apps.apple.com": "app_store",
}

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical, aliases in PLATFORM_ALIASES.items():
    for alias in aliases:
        _ALIAS_TO_CANONICAL[alias.casefold()] = canonical


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_token(text: str) -> str:
    # Keep Chinese chars, letters and digits.
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", text).casefold()


def infer_platform_from_url(url: Any) -> str | None:
    text = _safe_str(url)
    if not text:
        return None
    parsed = urlparse(text)
    host = parsed.netloc.casefold().strip()
    if not host:
        return None
    if host.startswith("www."):
        host = host[4:]

    for hint, platform in HOST_HINTS.items():
        if host == hint or host.endswith(f".{hint}"):
            return platform
    return None


def normalize_platform_name(
    platform: Any,
    *,
    url: Any = None,
    default: str = "unknown",
) -> str:
    text = _safe_str(platform)
    if text:
        direct = _ALIAS_TO_CANONICAL.get(text.casefold())
        if direct:
            return direct
        normalized = _normalize_token(text)
        direct = _ALIAS_TO_CANONICAL.get(normalized)
        if direct:
            return direct

    inferred = infer_platform_from_url(url)
    if inferred:
        return inferred

    return default if default in CANONICAL_PLATFORMS else "unknown"


def normalize_platform_record(
    record: Mapping[str, Any],
    *,
    platform_key: str = "platform",
    url_key: str = "url",
    keep_raw: bool = True,
) -> dict[str, Any]:
    item = dict(record)
    raw = item.get(platform_key)
    normalized = normalize_platform_name(raw, url=item.get(url_key), default="unknown")
    item[platform_key] = normalized
    if keep_raw and raw is not None:
        item.setdefault("platform_raw", _safe_str(raw))
    return item


def normalize_platform_records(
    records: Sequence[Mapping[str, Any]],
    *,
    platform_key: str = "platform",
    url_key: str = "url",
    keep_raw: bool = True,
) -> list[dict[str, Any]]:
    return [
        normalize_platform_record(
            row,
            platform_key=platform_key,
            url_key=url_key,
            keep_raw=keep_raw,
        )
        for row in records
    ]


def count_platform_distribution(
    records: Sequence[Mapping[str, Any]],
    *,
    platform_key: str = "platform",
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for row in records:
        platform = normalize_platform_name(row.get(platform_key))
        counter[platform] += 1
    return dict(counter)


__all__ = [
    "CANONICAL_PLATFORMS",
    "PLATFORM_ALIASES",
    "HOST_HINTS",
    "normalize_platform_name",
    "infer_platform_from_url",
    "normalize_platform_record",
    "normalize_platform_records",
    "count_platform_distribution",
]
