from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


def normalize_for_dedup(value: Any) -> str:
    """Normalize text to improve duplicate detection."""
    if value is None:
        return ""
    text = str(value).strip().casefold()
    # Remove all whitespace so minor spacing differences are treated as duplicates.
    text = re.sub(r"\s+", "", text)
    return text


def deduplicate_texts(texts: Sequence[Any]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in texts:
        normalized = normalize_for_dedup(item)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(str(item).strip())
    return unique


def deduplicate_records(
    records: Sequence[Mapping[str, Any]],
    text_key: str = "content",
    fallback_keys: Sequence[str] = ("content", "text"),
) -> list[Mapping[str, Any]]:
    seen: set[str] = set()
    unique: list[Mapping[str, Any]] = []

    for record in records:
        value = record.get(text_key)
        if value is None:
            for key in fallback_keys:
                value = record.get(key)
                if value is not None:
                    break
        normalized = normalize_for_dedup(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(record)

    return unique
