from datetime import datetime
import unittest

from schema.comment_schema import Comment, ContentType


class TestCommentSchema(unittest.TestCase):
    def test_create_valid_comment(self) -> None:
        comment = Comment(
            content="\u5b89\u88c5\u540e\u95ea\u9000\u4e25\u91cd",
            platform="Weibo",
            content_type=ContentType.COMMENT,
            comment_count=12,
            likes=3,
            shares=1,
            views=100,
            publish_time=datetime.now(),
            crawl_time=datetime.now(),
            url="https://example.com/post/1",
        )
        self.assertEqual(comment.platform, "weibo")
        self.assertEqual(comment.content_type, ContentType.COMMENT)

    def test_string_content_type_is_converted(self) -> None:
        comment = Comment(
            content="\u66f4\u65b0\u540e\u6027\u80fd\u4e0b\u964d",
            platform="xhs",
            content_type="note",
        )
        self.assertEqual(comment.content_type, ContentType.NOTE)

    def test_invalid_when_missing_core_fields(self) -> None:
        with self.assertRaises(ValueError):
            Comment(content="", platform="xhs")
        with self.assertRaises(ValueError):
            Comment(content="\u5185\u5bb9", platform="")

    def test_negative_metrics_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Comment(content="\u5185\u5bb9", platform="xhs", likes=-1)

    def test_invalid_reason_defaulting(self) -> None:
        comment = Comment(
            content="\u5185\u5bb9",
            platform="xhs",
            is_valid=False,
        )
        self.assertEqual(comment.invalid_reason, "unknown")

    def test_valid_comment_clears_invalid_reason(self) -> None:
        comment = Comment(
            content="\u5185\u5bb9",
            platform="xhs",
            is_valid=True,
            invalid_reason="bad source",
        )
        self.assertIsNone(comment.invalid_reason)


if __name__ == "__main__":
    unittest.main()
