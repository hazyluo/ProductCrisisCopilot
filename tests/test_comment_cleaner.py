from datetime import datetime, timezone
import unittest

from data_processor.cleaner import clean_batch, clean_comment, filter_valid
from schema.comment_schema import Comment


class TestCommentCleaner(unittest.TestCase):
    def test_clean_comment_marks_too_short(self) -> None:
        comment = Comment(content="\u592a\u5361\u4e86", platform="weibo")
        cleaned = clean_comment(comment)
        self.assertFalse(cleaned.is_valid)
        self.assertEqual(cleaned.invalid_reason, "too_short")

    def test_clean_comment_marks_spam(self) -> None:
        comment = Comment(content="\u70b9\u8d5e\u8bc4\u8bba\u62bd\u5956\uff0c\u70b9\u51fb\u94fe\u63a5\u9886\u5956", platform="xhs")
        cleaned = clean_comment(comment)
        self.assertFalse(cleaned.is_valid)
        self.assertEqual(cleaned.invalid_reason, "spam_link")

    def test_clean_comment_marks_no_chinese(self) -> None:
        comment = Comment(content="abcdefg12", platform="xhs")
        cleaned = clean_comment(comment)
        self.assertFalse(cleaned.is_valid)
        self.assertEqual(cleaned.invalid_reason, "no_chinese")

    def test_clean_comment_normalizes_timezone(self) -> None:
        comment = Comment(
            content="\u66f4\u65b0\u540e\u95ea\u9000\u9891\u7e41\u4e14\u53d1\u70ed\u4e25\u91cd",
            platform="xhs",
            publish_time=datetime(2026, 4, 1, 10, 0, 0),
            crawl_time=datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc),
            is_valid=False,
            invalid_reason="legacy",
        )
        cleaned = clean_comment(comment)
        self.assertTrue(cleaned.is_valid)
        self.assertIsNone(cleaned.invalid_reason)
        self.assertIsNotNone(cleaned.publish_time)
        self.assertEqual(cleaned.publish_time.tzinfo, timezone.utc)
        self.assertEqual(cleaned.crawl_time.tzinfo, timezone.utc)

    def test_clean_batch_and_filter_valid(self) -> None:
        comments = [
            Comment(content="\u66f4\u65b0\u540e\u95ea\u9000\u9891\u7e41\u4e14\u53d1\u70ed\u4e25\u91cd", platform="xhs"),
            Comment(content="\u52a0\u6211\u5fae\u4fe1\u79c1\u4fe1\u9886\u53d6\u5956\u52b1", platform="xhs"),
            Comment(content="\u592a\u5361\u4e86", platform="xhs"),
        ]
        cleaned = clean_batch(comments)
        valid_only = filter_valid(cleaned)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual(len(valid_only), 1)
        self.assertTrue(valid_only[0].is_valid)


if __name__ == "__main__":
    unittest.main()
