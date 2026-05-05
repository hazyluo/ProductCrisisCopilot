from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class CollectionConfig:
    product: str | None = None
    app_id: str | None = None
    review_detail_id: str | None = None
    review_id: str | None = None
    review_ids_file: Path | None = None
    include_review_replies: bool = False
    platform: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    limit_per_table: int = 200
    include_content_tables: bool = True
    include_comment_tables: bool = True
    only_valid: bool = True
    output_path: Path = Path("data/collected_comments.jsonl")

    def normalized_output_path(self) -> Path:
        return Path(self.output_path)
