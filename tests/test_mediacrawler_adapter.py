from datetime import datetime, timezone
import unittest

from plugins.mediacrawler.adapter import MediaCrawlerAdapter
from schema.comment_schema import Comment


class _FakeClient:
    def __init__(self, comments: list[Comment]) -> None:
        self._comments = comments
        self.last_tables: list[str] | None = None
        self.last_kwargs: dict | None = None

    def fetch_from_tables(self, tables, **kwargs):
        self.last_tables = list(tables)
        self.last_kwargs = kwargs
        return self._comments, {"summary": {"tables": len(tables)}}


class TestMediaCrawlerAdapter(unittest.TestCase):
    def test_resolve_platform_tables_and_keyword(self) -> None:
        client = _FakeClient(
            [Comment(content="更新后频繁闪退且卡顿严重", platform="bilibili")]
        )
        adapter = MediaCrawlerAdapter(client=client)
        comments = adapter.fetch_comments(product="闪退", platform="bili")

        self.assertEqual(len(comments), 1)
        self.assertIn("bilibili_video", client.last_tables)
        self.assertIn("bilibili_video_comment", client.last_tables)
        self.assertEqual(client.last_kwargs["keyword"], "闪退")
        self.assertEqual(client.last_kwargs["source_keyword"], "闪退")

    def test_time_window_filtering(self) -> None:
        in_range = Comment(
            content="这个版本卡顿和闪退明显",
            platform="xhs",
            publish_time=datetime(2026, 4, 20, 10, 0, tzinfo=timezone.utc),
        )
        out_range = Comment(
            content="旧版本投诉",
            platform="xhs",
            publish_time=datetime(2026, 4, 1, 10, 0, tzinfo=timezone.utc),
        )
        no_time = Comment(content="没有时间字段", platform="xhs")
        client = _FakeClient([in_range, out_range, no_time])
        adapter = MediaCrawlerAdapter(client=client)

        comments = adapter.fetch_comments(
            platform="xhs",
            start_date="2026-04-15",
            end_date="2026-04-25",
            include_content_tables=False,
            include_comment_tables=True,
            only_valid=False,
        )
        self.assertEqual(len(comments), 1)
        self.assertEqual(comments[0].content, "这个版本卡顿和闪退明显")

    def test_weibo_platform_is_disabled(self) -> None:
        valid = Comment(content="体验变差，发热严重", platform="weibo")
        invalid = Comment(
            content="空",
            platform="weibo",
            is_valid=False,
            invalid_reason="too_short",
        )
        client = _FakeClient([valid, invalid])
        adapter = MediaCrawlerAdapter(client=client)

        with self.assertRaises(ValueError):
            adapter.fetch_comments(
                platform="weibo",
                include_content_tables=False,
                include_comment_tables=True,
                only_valid=True,
            )


if __name__ == "__main__":
    unittest.main()
