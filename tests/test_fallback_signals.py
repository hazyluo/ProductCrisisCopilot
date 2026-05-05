import os
import unittest
from unittest.mock import patch

from crisis_insight_engine.tools.keyword_extractor import KeywordExtractor
from crisis_insight_engine.tools.risk_scorer import RiskScorer
from crisis_insight_engine.tools.sentiment_analyzer import SentimentAnalyzer
from data_processor.cleaner import clean_text_records
from plugins.mediacrawler.mapper import map_bilibili_video
from plugins.mediacrawler.settings import get_db_settings


class _NonJsonClient:
    def chat(self, **kwargs):
        return '关键词："微信封号","微信闪退","微信投诉"'


class TestFallbackSignals(unittest.TestCase):
    def tearDown(self) -> None:
        get_db_settings.cache_clear()

    def test_fallback_keyword_extractor_no_client(self) -> None:
        extractor = KeywordExtractor()
        result = extractor.expand("王者荣耀", "手机游戏")
        self.assertFalse(result.success)
        print("[FALLBACK_USED] keyword_extractor: llm_unavailable -> rule_based_keywords")

    def test_fallback_keyword_extractor_non_json_parse(self) -> None:
        extractor = KeywordExtractor(llm_client=_NonJsonClient())
        result = extractor.expand("微信", "App")
        self.assertTrue(result.success)
        self.assertIn("微信封号", result.keywords)
        print("[FALLBACK_USED] keyword_extractor: json_parse_failed -> regex_text_extract")

    def test_fallback_settings_invalid_port(self) -> None:
        with patch.dict(os.environ, {"MYSQL_DB_PORT": "invalid"}, clear=False):
            get_db_settings.cache_clear()
            settings = get_db_settings()
            self.assertEqual(settings.port, 3306)
            print("[FALLBACK_USED] mediacrawler_settings: invalid_port -> default_3306")

    def test_fallback_cleaner_legacy_text_key(self) -> None:
        records = [
            {"id": 1, "text": "更新后频繁闪退而且卡顿严重"},
            {"id": 2, "text": "更新后频繁闪退而且卡顿严重"},
        ]
        cleaned = clean_text_records(records, text_key="content")
        self.assertEqual(len(cleaned), 1)
        print("[FALLBACK_USED] cleaner: missing_content -> fallback_to_text_field")

    def test_fallback_mapper_empty_content(self) -> None:
        row = {"title": "", "desc": None, "content": " ", "text": None}
        comment = map_bilibili_video(row)
        self.assertFalse(comment.is_valid)
        self.assertEqual(comment.invalid_reason, "empty_content")
        print("[FALLBACK_USED] mapper: empty_payload -> placeholder_content_and_invalid_mark")

    def test_fallback_sentiment_empty_text(self) -> None:
        analyzer = SentimentAnalyzer()
        result = analyzer.analyze_text("")
        self.assertEqual(result.label, "empty")
        print("[FALLBACK_USED] sentiment_analyzer: empty_text -> neutral_empty_result")

    def test_fallback_risk_scorer_empty_input(self) -> None:
        scorer = RiskScorer()
        result = scorer.score([])
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.score, 0.0)
        print("[FALLBACK_USED] risk_scorer: empty_input -> zero_score_fallback")


if __name__ == "__main__":
    unittest.main()
