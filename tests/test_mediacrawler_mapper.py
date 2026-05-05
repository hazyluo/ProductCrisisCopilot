import unittest
from datetime import datetime, timezone

from plugins.mediacrawler.mapper import (
    map_batch_bilibili_videos,
    map_bilibili_video,
    map_row,
    parse_datetime_any,
)
from schema.comment_schema import ContentType


class TestMediaCrawlerMapper(unittest.TestCase):
    def test_parse_datetime_any_seconds_and_milliseconds(self) -> None:
        dt_sec = parse_datetime_any(1710000000)
        dt_ms = parse_datetime_any(1710000000000)
        self.assertIsNotNone(dt_sec)
        self.assertIsNotNone(dt_ms)
        self.assertEqual(dt_sec, dt_ms)
        self.assertEqual(dt_sec.tzinfo, timezone.utc)

    def test_parse_datetime_any_iso_keeps_offset_then_to_utc(self) -> None:
        dt = parse_datetime_any("2026-04-20T12:30:00+08:00")
        self.assertEqual(dt, datetime(2026, 4, 20, 4, 30, 0, tzinfo=timezone.utc))

    def test_map_bilibili_video_happy_path(self) -> None:
        row = {
            "title": "更新后频繁闪退且发热严重",
            "bvid": "BV1xx411c7mD",
            "nickname": "测试用户",
            "create_time": 1710000000,
            "add_ts": 1710003600000,
            "like": "1,234",
            "comment": "56",
            "share": "7",
            "view": "8901",
        }
        comment = map_bilibili_video(row, source_keyword="闪退")

        self.assertTrue(comment.is_valid)
        self.assertEqual(comment.platform, "bilibili")
        self.assertEqual(comment.platform_content_id, "BV1xx411c7mD")
        self.assertEqual(comment.likes, 1234)
        self.assertEqual(comment.comment_count, 56)
        self.assertEqual(comment.shares, 7)
        self.assertEqual(comment.views, 8901)
        self.assertEqual(comment.url, "https://www.bilibili.com/video/BV1xx411c7mD")
        self.assertEqual(comment.source_keyword, "闪退")
        self.assertEqual(comment.publish_time.tzinfo, timezone.utc)
        self.assertEqual(comment.crawl_time.tzinfo, timezone.utc)

    def test_map_bilibili_video_empty_content_marked_invalid(self) -> None:
        row = {
            "title": "",
            "desc": None,
            "content": "   ",
            "text": None,
        }
        comment = map_bilibili_video(row)
        self.assertFalse(comment.is_valid)
        self.assertEqual(comment.invalid_reason, "empty_content")
        self.assertEqual(comment.content, "[empty_content]")

    def test_map_batch_stats(self) -> None:
        rows = [
            {"title": "性能下降明显并且卡顿严重", "bvid": "BV1aaa"},
            {"title": "", "desc": None},
        ]
        comments, stats = map_batch_bilibili_videos(rows)
        self.assertEqual(len(comments), 2)
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["invalid"], 1)
        self.assertEqual(stats["valid"], 1)

    def test_map_row_generic_comment_table(self) -> None:
        row = {"id": "123", "content": "这个回复态度很差", "likes": 10}
        comment = map_row("weibo_note_comment", row, source_keyword="态度")
        self.assertEqual(comment.platform, "weibo")
        self.assertEqual(comment.content_type, ContentType.COMMENT)
        self.assertEqual(comment.source_keyword, "态度")
        self.assertTrue(comment.is_valid)


if __name__ == "__main__":
    unittest.main()
