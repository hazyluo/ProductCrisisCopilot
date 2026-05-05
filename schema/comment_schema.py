from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional
from urllib.parse import urlparse


class ContentType(str, Enum):
    VIDEO = "video"
    NOTE = "note"
    COMMENT = "comment"
    NEWS = "news"
    CONTENT = "content"


@dataclass(slots=True)
class Comment:
    # ---- Identity ----
    id: Optional[str] = None
    platform_content_id: Optional[str] = None

    # ---- Core content ----
    content: str = ""
    platform: str = ""
    content_type: ContentType = ContentType.CONTENT

    # ---- Author ----
    author_nickname: Optional[str] = None

    # ---- Time ----
    publish_time: Optional[datetime] = None
    crawl_time: Optional[datetime] = None

    # ---- Engagement ----
    rating: Optional[int] = None
    likes: int = 0
    comment_count: int = 0
    shares: int = 0
    views: int = 0

    # ---- Traceability ----
    url: Optional[str] = None
    source_keyword: Optional[str] = None

    # ---- Cleaning status ----
    is_valid: bool = True
    invalid_reason: Optional[str] = None

    # ---- Analysis labels (V2) ----
    feedback_topic: Optional[str] = None
    sub_topic: Optional[str] = None
    topic_confidence: float = 0.0
    topic_source: str = "rule"  # rule / llm_assisted

    emotion_intensity: Optional[str] = None  # 危机信号 / 愤怒声讨 / 情绪抱怨 / 理性反馈
    emotion_score: float = 0.0
    spread_potential: Optional[str] = None  # 高 / 中高 / 中 / 低
    spread_score: float = 0.0

    support_signal: bool = False
    risk_score: float = 0.0
    risk_level: str = "低"

    def __post_init__(self) -> None:
        self.content = self.content.strip()
        self.platform = self.platform.strip().lower()

        if not self.content:
            raise ValueError("content must not be empty")
        if not self.platform:
            raise ValueError("platform must not be empty")

        if isinstance(self.content_type, str):
            self.content_type = ContentType(self.content_type)

        for field_name in ("likes", "comment_count", "shares", "views"):
            value = getattr(self, field_name)
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")
        if self.rating is not None:
            self.rating = int(self.rating)
            if self.rating < 1 or self.rating > 5:
                raise ValueError("rating must be between 1 and 5")

        for field_name in ("topic_confidence", "emotion_score", "spread_score", "risk_score"):
            value = float(getattr(self, field_name))
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")

        self.topic_source = (self.topic_source or "rule").strip().lower()
        if self.topic_source not in {"rule", "llm_assisted"}:
            self.topic_source = "rule"

        self.risk_level = (self.risk_level or "低").strip()

        if self.url is not None:
            self.url = self.url.strip()
            if self.url:
                parsed = urlparse(self.url)
                if not parsed.scheme or not parsed.netloc:
                    raise ValueError("url must be absolute")
            else:
                self.url = None

        if self.invalid_reason:
            self.invalid_reason = self.invalid_reason.strip()
        if self.is_valid and self.invalid_reason:
            self.invalid_reason = None
        if not self.is_valid and not self.invalid_reason:
            self.invalid_reason = "unknown"
