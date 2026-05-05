import json
import unittest

from crisis_insight_engine.tools.keyword_extractor import KeywordExtractor


class _FakeClient:
    def chat(self, **kwargs):
        return json.dumps(
            {
                "keywords": [
                    "原神封号",
                    "原神退款",
                    "原神闪退",
                    "用户体验不佳",
                    " 原神封号 ",
                ],
                "reasoning": "测试用",
            },
            ensure_ascii=False,
        )


class _FakeTextClient:
    def chat(self, **kwargs):
        return '关键词："微信封号","微信闪退","微信投诉"'


class TestKeywordExtractor(unittest.TestCase):
    def test_expand_with_llm_json(self) -> None:
        extractor = KeywordExtractor(llm_client=_FakeClient())
        result = extractor.expand("原神", "手机游戏")
        self.assertTrue(result.success)
        self.assertEqual(result.product_name, "原神")
        self.assertIn("原神", result.keywords)
        self.assertIn("原神封号", result.keywords)
        self.assertNotIn("用户体验不佳", result.keywords)
        self.assertGreaterEqual(len(result.keywords), 10)

    def test_expand_with_non_json_text(self) -> None:
        extractor = KeywordExtractor(llm_client=_FakeTextClient())
        result = extractor.expand("微信", "App")
        self.assertTrue(result.success)
        self.assertIn("微信封号", result.keywords)
        self.assertIn("微信闪退", result.keywords)

    def test_expand_fallback_without_client(self) -> None:
        extractor = KeywordExtractor()
        result = extractor.expand("王者荣耀", "手机游戏")
        self.assertFalse(result.success)
        self.assertIn("王者荣耀", result.keywords)
        self.assertIn("王者荣耀封号", result.keywords)


if __name__ == "__main__":
    unittest.main()
