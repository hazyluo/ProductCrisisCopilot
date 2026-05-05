from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Sequence

try:
    from loguru import logger
except Exception:  # pragma: no cover - fallback for environments without loguru
    logger = logging.getLogger(__name__)


@dataclass(slots=True)
class KeywordExpansionResult:
    product_name: str
    keywords: list[str]
    reasoning: str
    success: bool
    error_message: str = ""


class KeywordExtractor:
    """
    产品危机关键词扩展器
    输入产品名 -> 调用LLM -> 输出负面舆情关键词列表
    """

    def __init__(self, llm_client: Any | None = None) -> None:
        self._client = llm_client

    def set_client(self, llm_client: Any) -> None:
        self._client = llm_client

    def expand(
        self,
        product_name: str,
        product_type: str = "应用软件",
    ) -> KeywordExpansionResult:
        product_name = str(product_name).strip()
        product_type = str(product_type).strip() or "应用软件"

        if not product_name:
            return KeywordExpansionResult(
                product_name="",
                keywords=[],
                reasoning="产品名为空，无法扩展关键词",
                success=False,
                error_message="empty_product_name",
            )

        logger.info(f"开始扩展关键词: {product_name} ({product_type})")

        if self._client is None:
            logger.warning("未配置LLM客户端，使用规则兜底")
            return self._fallback(product_name)

        try:
            raw_keywords, reasoning = self._call_llm(product_name, product_type)
            keywords = self._validate(product_name, raw_keywords)
            logger.info(f"关键词扩展完成，共 {len(keywords)} 个")
            return KeywordExpansionResult(
                product_name=product_name,
                keywords=keywords,
                reasoning=reasoning or "LLM扩展完成",
                success=True,
            )
        except Exception as exc:
            logger.error(f"关键词扩展失败: {exc}，使用规则兜底")
            return self._fallback(product_name, error=str(exc))

    def _call_llm(self, product_name: str, product_type: str) -> tuple[list[str], str]:
        from crisis_insight_engine.prompts.insight_prompts import (
            KEYWORD_EXPANSION_PROMPT,
            render_keyword_expansion_user_prompt,
        )

        user_prompt = render_keyword_expansion_user_prompt(product_name, product_type)
        raw = self._invoke_client(system_prompt=KEYWORD_EXPANSION_PROMPT, user_prompt=user_prompt)
        return self._parse_response(raw)

    def _invoke_client(self, *, system_prompt: str, user_prompt: str) -> str:
        client = self._client
        if client is None:
            raise RuntimeError("LLM client is not configured")

        if hasattr(client, "chat"):
            chat = getattr(client, "chat")
            try:
                return str(chat(system=system_prompt, user=user_prompt))
            except TypeError:
                return str(chat(f"{system_prompt}\n\n{user_prompt}"))

        if callable(client):
            return str(client(system_prompt=system_prompt, user_prompt=user_prompt))

        raise TypeError("Unsupported llm_client. Expect object with chat(...) or callable.")

    def _parse_response(self, raw: str) -> tuple[list[str], str]:
        text = str(raw or "").strip()
        if not text:
            return [], ""

        match = re.search(r"\{[\s\S]*\}", text)
        candidate = match.group(0) if match else text

        try:
            parsed = json.loads(candidate)
            keywords = parsed.get("keywords", [])
            reasoning = str(parsed.get("reasoning", "")).strip()
            if not isinstance(keywords, list):
                keywords = []
            return [str(k).strip() for k in keywords], reasoning
        except json.JSONDecodeError:
            logger.warning("JSON解析失败，尝试文本提取关键词")

        quoted = re.findall(r"[\"“”']([^\"“”'\n]{2,20})[\"“”']", text)
        if quoted:
            return quoted, text

        # Fallback: split on commas/newlines.
        rough_parts = re.split(r"[,\n，、；;]+", text)
        extracted = [p.strip(" -\t") for p in rough_parts if 2 <= len(p.strip()) <= 20]
        return extracted, text

    def _validate(self, product_name: str, keywords: Sequence[Any]) -> list[str]:
        bad_words = {
            "用户体验",
            "体验欠佳",
            "发展趋势",
            "舆情分析",
            "传播效果",
            "未来展望",
        }
        seen: set[str] = set()
        validated: list[str] = []

        # 产品名本身放在第一位，便于最粗粒度抓取。
        validated.append(product_name)
        seen.add(product_name)

        for item in keywords:
            if not isinstance(item, str):
                continue
            kw = item.strip().strip("\"'“”")
            kw = kw.replace(" ", "")
            if not kw:
                continue
            if len(kw) < 2 or len(kw) > 10:
                continue
            if kw in seen:
                continue
            if any(bad in kw for bad in bad_words):
                continue
            validated.append(kw)
            seen.add(kw)

        if len(validated) < 10:
            for kw in self._fallback_keywords(product_name):
                if kw not in seen:
                    validated.append(kw)
                    seen.add(kw)
                if len(validated) >= 10:
                    break

        return validated[:20]

    @staticmethod
    def _fallback_keywords(product_name: str) -> list[str]:
        generic_suffixes = [
            "封号",
            "崩溃",
            "退款",
            "bug",
            "闪退",
            "客服",
            "骗钱",
            "投诉",
            "卸载",
            "维权",
            "卡顿",
            "掉线",
            "黑屏",
            "误封",
            "扣费",
        ]
        return [f"{product_name}{suffix}" for suffix in generic_suffixes]

    def _fallback(self, product_name: str, error: str = "") -> KeywordExpansionResult:
        keywords = [product_name, *self._fallback_keywords(product_name)]
        return KeywordExpansionResult(
            product_name=product_name,
            keywords=keywords[:20],
            reasoning="LLM不可用，使用规则兜底",
            success=False,
            error_message=error,
        )


keyword_extractor = KeywordExtractor()


def configure_keyword_extractor_from_env() -> bool:
    """
    Inject env-configured LLM client into global keyword_extractor.
    Returns True when LLM client is configured, otherwise False.
    """
    try:
        from llm_client import get_keyword_llm_client

        client = get_keyword_llm_client()
        if client is None:
            return False
        keyword_extractor.set_client(client)
        return True
    except Exception:
        return False

__all__ = [
    "KeywordExpansionResult",
    "KeywordExtractor",
    "keyword_extractor",
    "configure_keyword_extractor_from_env",
]
