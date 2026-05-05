from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _read_dotenv() -> dict[str, str]:
    env_path = _project_root() / ".env"
    if not env_path.exists():
        return {}

    pairs: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            pairs[key] = value
    return pairs


def _env(key: str, default: str) -> str:
    value = os.getenv(key)
    if value is not None and value != "":
        return value
    return _read_dotenv().get(key, default)


@dataclass(frozen=True)
class MediaCrawlerDBSettings:
    host: str
    port: int
    user: str
    password: str
    database: str

    @classmethod
    def from_env(cls) -> "MediaCrawlerDBSettings":
        raw_port = _env("MYSQL_DB_PORT", "3306")
        try:
            port = int(raw_port)
        except (TypeError, ValueError):
            port = 3306

        return cls(
            host=_env("MYSQL_DB_HOST", "localhost"),
            port=port,
            user=_env("MYSQL_DB_USER", "root"),
            password=_env("MYSQL_DB_PWD", ""),
            database=_env("MYSQL_DB_NAME", "media_crawler"),
        )

    @property
    def connection_url(self) -> str:
        user = quote_plus(self.user)
        password = quote_plus(self.password)
        database = quote_plus(self.database)
        return (
            f"mysql+pymysql://{user}:{password}"
            f"@{self.host}:{self.port}/{database}?charset=utf8mb4"
        )


@lru_cache(maxsize=1)
def get_db_settings() -> MediaCrawlerDBSettings:
    return MediaCrawlerDBSettings.from_env()


class _LazyDBSettingsProxy:
    def __getattr__(self, item: str):
        return getattr(get_db_settings(), item)


db_settings = _LazyDBSettingsProxy()
