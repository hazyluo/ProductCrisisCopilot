from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence



DEFAULT_SENTIMENT_MODEL = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"



def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _guess_polarity(label: str) -> str:
    normalized = label.strip().lower()
    if any(token in normalized for token in ("neg", "negative", "bad", "差评", "负")):
        return "negative"
    if any(token in normalized for token in ("pos", "positive", "good", "好评", "正")):
        return "positive"
    if any(token in normalized for token in ("neu", "neutral", "中立")):
        return "neutral"

    # Common binary classifier conventions.
    if normalized in {"label_0", "0"}:
        return "negative"
    if normalized in {"label_1", "1"}:
        return "positive"

    return normalized


@dataclass(slots=True)
class SentimentResult:
    text: str
    label: str
    score: float
    polarity: str
    raw: list[dict[str, Any]]


class SentimentAnalyzer:
    def __init__(
        self,
        model_name: str = DEFAULT_SENTIMENT_MODEL,
        device: int | None = None,
        max_length: int = 512,
        load_on_init: bool = False,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._pipeline = None
        if load_on_init:
            self._ensure_pipeline()

    def _resolve_device(self) -> int:
        if self.device is not None:
            return self.device
        try:
            import torch

            return 0 if torch.cuda.is_available() else -1
        except Exception:
            return -1

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                TextClassificationPipeline,
            )
        except Exception as exc:
            raise RuntimeError(
                "transformers is required for SentimentAnalyzer. "
                "Install dependencies and retry."
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._pipeline = TextClassificationPipeline(
            model=model,
            tokenizer=tokenizer,
            device=self._resolve_device(),
        )
        return self._pipeline

    def _predict_scores(self, texts: Sequence[str]) -> list[list[dict[str, Any]]]:
        pipe = self._ensure_pipeline()
        outputs = pipe(
            list(texts),
            top_k=None,
            truncation=True,
            max_length=self.max_length,
        )
        # For a single input, some versions may return a single list, normalize shape.
        if outputs and isinstance(outputs[0], dict):
            return [outputs]
        return outputs

    @staticmethod
    def _to_result(text: str, scores: list[dict[str, Any]]) -> SentimentResult:
        if not scores:
            return SentimentResult(
                text=text,
                label="unknown",
                score=0.0,
                polarity="unknown",
                raw=[],
            )
        top = max(scores, key=lambda x: float(x.get("score", 0.0)))
        label = str(top.get("label", "unknown"))
        score = float(top.get("score", 0.0))
        return SentimentResult(
            text=text,
            label=label,
            score=score,
            polarity=_guess_polarity(label),
            raw=scores,
        )

    def analyze_text(self, text: Any) -> SentimentResult:
        normalized = _safe_text(text)
        if not normalized:
            return SentimentResult(
                text="",
                label="empty",
                score=0.0,
                polarity="neutral",
                raw=[],
            )
        scores = self._predict_scores([normalized])[0]
        return self._to_result(normalized, scores)

    def analyze_batch(self, texts: Sequence[Any]) -> list[SentimentResult]:
        normalized = [_safe_text(t) for t in texts]
        non_empty = [t for t in normalized if t]
        if not non_empty:
            return [
                SentimentResult(text="", label="empty", score=0.0, polarity="neutral", raw=[])
                for _ in normalized
            ]

        predicted = self._predict_scores(non_empty)
        predicted_iter = iter(predicted)
        results: list[SentimentResult] = []
        for text in normalized:
            if not text:
                results.append(
                    SentimentResult(
                        text="",
                        label="empty",
                        score=0.0,
                        polarity="neutral",
                        raw=[],
                    )
                )
                continue
            scores = next(predicted_iter)
            results.append(self._to_result(text, scores))
        return results


@lru_cache(maxsize=1)
def get_default_analyzer() -> SentimentAnalyzer:
    return SentimentAnalyzer()
