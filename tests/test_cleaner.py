import unittest

from data_processor.cleaner import (
    chinese_char_ratio,
    clean_text_records,
    contains_spam_keyword,
    is_dg_service_text,
    is_empty_like_text,
    should_drop_text,
)


class TestCleanerRules(unittest.TestCase):
    def test_empty_like_text(self) -> None:
        self.assertTrue(is_empty_like_text(None))
        self.assertTrue(is_empty_like_text(""))
        self.assertTrue(is_empty_like_text("null"))
        self.assertTrue(is_empty_like_text("None"))
        self.assertFalse(is_empty_like_text("\u8fd9\u4e2a\u529f\u80fd\u592a\u5dee\u4e86"))

    def test_spam_keyword_filter(self) -> None:
        self.assertTrue(
            contains_spam_keyword("\u5927\u5bb6\u5feb\u6765\u70b9\u51fb\u94fe\u63a5\u62ff\u5956\u52b1")
        )
        self.assertTrue(should_drop_text("\u626b\u7801\u5173\u6ce8\u9001\u793c\u5305\uff0c\u901f\u5ea6\u6765"))

    def test_dg_service_filter(self) -> None:
        self.assertTrue(is_dg_service_text("王者荣耀世界代肝接单，可接包月"))
        self.assertTrue(is_dg_service_text("r 单来，带价私聊"))
        self.assertTrue(is_dg_service_text("接🐟，全职纯手搓"))
        self.assertTrue(should_drop_text("王者荣耀世界代肝接单，可接包月"))

    def test_short_text_filter(self) -> None:
        self.assertTrue(should_drop_text("\u592a\u5361\u4e86"))
        self.assertFalse(should_drop_text("\u66f4\u65b0\u540e\u9891\u7e41\u95ea\u9000\u4e14\u53d1\u70ed\u4e25\u91cd"))

    def test_chinese_ratio_filter(self) -> None:
        self.assertTrue(should_drop_text("abcdefg\u4e2d"))
        self.assertFalse(should_drop_text("abc1234\u4e2d\u6587"))
        self.assertAlmostEqual(chinese_char_ratio("abc\u4e2d\u6587"), 2 / 5)

    def test_clean_and_deduplicate_with_content_key(self) -> None:
        records = [
            {"id": 1, "content": "\u8fd9\u4e2a\u7248\u672c\u5f88\u5361\uff0c\u95ea\u9000\u4e25\u91cd"},
            {"id": 2, "content": "\u8fd9\u4e2a\u7248\u672c\u5f88\u5361\uff0c\u95ea\u9000\u4e25\u91cd"},
            {"id": 3, "content": " \u8fd9\u4e2a\u7248\u672c\u5f88\u5361\uff0c\u95ea\u9000\u4e25\u91cd "},
            {"id": 4, "content": "\u70b9\u51fb\u94fe\u63a5\u9886\u53d6\u793c\u5305"},
            {"id": 5, "content": "None"},
            {"id": 6, "content": "1234567\u4e2d"},
        ]

        cleaned = clean_text_records(records)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["id"], 1)

    def test_compatible_with_legacy_text_key(self) -> None:
        records = [
            {"id": 1, "text": "\u66f4\u65b0\u540e\u9891\u7e41\u5f39\u7a97\u4e14\u5361\u987f\u4e25\u91cd"},
            {"id": 2, "text": "\u66f4\u65b0\u540e\u9891\u7e41\u5f39\u7a97\u4e14\u5361\u987f\u4e25\u91cd"},
        ]

        cleaned = clean_text_records(records)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["id"], 1)


if __name__ == "__main__":
    unittest.main()
