from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    return Path(__file__).resolve().parent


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


def _env(key: str, default: str = "") -> str:
    value = os.getenv(key)
    if value is not None and value != "":
        return value
    return _read_dotenv().get(key, default)


def _as_bool(value: str, default: bool) -> bool:
    text = value.strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _as_float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class LLMSettings:
    enabled: bool
    api_key: str
    base_url: str
    model: str
    timeout_seconds: float
    temperature: float
    max_tokens: int

    @classmethod
    def from_env(cls) -> "LLMSettings":
        api_key = _env("LLM_API_KEY", "")
        default_enabled = bool(api_key)
        enabled = _as_bool(_env("LLM_ENABLED", ""), default=default_enabled)
        return cls(
            enabled=enabled,
            api_key=api_key,
            base_url=_env("LLM_BASE_URL", ""),
            model=_env("LLM_MODEL", "moonshot-v1-8k"),
            timeout_seconds=_as_float(_env("LLM_TIMEOUT_SECONDS", "180"), 180.0),
            temperature=_as_float(_env("LLM_TEMPERATURE", "0.2"), 0.2),
            max_tokens=_as_int(_env("LLM_MAX_TOKENS", "1800"), 1800),
        )


class OpenAIChatClient:
    """
    Minimal adapter with chat(system=..., user=...) API expected by this project.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "",
        timeout_seconds: float = 180.0,
        temperature: float = 0.2,
        max_tokens: int = 1800,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key is required")
        if not model.strip():
            raise ValueError("model is required")

        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError(
                "openai package is required for LLM API calls. "
                "Install with: pip install openai"
            ) from exc

        kwargs: dict[str, Any] = {
            "api_key": api_key.strip(),
            "timeout": timeout_seconds,
        }
        if base_url.strip():
            kwargs["base_url"] = base_url.strip()

        self._client = OpenAI(**kwargs)
        self.model = model.strip()
        self.temperature = float(temperature)
        self.max_tokens = max(0, int(max_tokens))

    def _format_llm_exception(self, exc: BaseException) -> str:
        lines = [
            "[LLM_ERROR_FULL]",
            f"type={type(exc).__module__}.{type(exc).__name__}",
            f"message={exc}",
            f"model={self.model}",
        ]
        for attr in ("status_code", "code", "param", "type", "request_id"):
            value = getattr(exc, attr, None)
            if value is not None:
                lines.append(f"{attr}={value}")

        body = getattr(exc, "body", None)
        if body is not None:
            lines.append(f"body={body!r}")

        response = getattr(exc, "response", None)
        if response is not None:
            status_code = getattr(response, "status_code", None)
            if status_code is not None:
                lines.append(f"response.status_code={status_code}")
            headers = getattr(response, "headers", None)
            request_id = None
            if headers is not None:
                try:
                    request_id = headers.get("x-request-id") or headers.get("request-id")
                except Exception:
                    request_id = None
            if request_id:
                lines.append(f"response.request_id={request_id}")
            try:
                lines.append(f"response.json={response.json()!r}")
            except Exception:
                try:
                    lines.append(f"response.text={response.text!r}")
                except Exception:
                    pass
        return "\n".join(lines)

    def chat(self, *, system: str, user: str) -> str:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        if self.max_tokens > 0:
            request["max_tokens"] = self.max_tokens

        try:
            resp = self._client.chat.completions.create(**request)
        except Exception as exc:
            print(self._format_llm_exception(exc), file=sys.stderr)
            raise
        choices = getattr(resp, "choices", None) or []
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        if message is None:
            return ""
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                text = getattr(item, "text", None)
                if text is not None:
                    chunks.append(str(text))
                    continue
                if isinstance(item, dict) and "text" in item:
                    chunks.append(str(item["text"]))
            return "".join(chunks)
        return str(content or "")


def _resolve_model(task: str, default_model: str) -> str:
    if task == "report":
        return _env("LLM_REPORT_MODEL", default_model)
    if task == "keyword":
        return _env("LLM_KEYWORD_MODEL", default_model)
    return default_model


def build_llm_client(task: str = "default") -> OpenAIChatClient | None:
    settings = LLMSettings.from_env()
    if not settings.enabled or not settings.api_key:
        return None

    model = _resolve_model(task, settings.model)
    return OpenAIChatClient(
        api_key=settings.api_key,
        model=model,
        base_url=settings.base_url,
        timeout_seconds=settings.timeout_seconds,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
    )


def get_report_llm_clients() -> tuple[OpenAIChatClient | None, OpenAIChatClient | None]:
    metrics_client = build_llm_client(task="report")
    render_client = build_llm_client(task="report")
    return metrics_client, render_client


def get_keyword_llm_client() -> OpenAIChatClient | None:
    return build_llm_client(task="keyword")


def llm_config_snapshot() -> dict[str, Any]:
    settings = LLMSettings.from_env()
    return {
        "enabled": settings.enabled and bool(settings.api_key),
        "base_url": settings.base_url,
        "default_model": settings.model,
        "report_model": _resolve_model("report", settings.model),
        "keyword_model": _resolve_model("keyword", settings.model),
        "timeout_seconds": settings.timeout_seconds,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
    }


__all__ = [
    "LLMSettings",
    "OpenAIChatClient",
    "build_llm_client",
    "get_report_llm_clients",
    "get_keyword_llm_client",
    "llm_config_snapshot",
]
