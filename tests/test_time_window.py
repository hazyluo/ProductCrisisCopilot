from datetime import date, datetime, timezone
import unittest

from data_processor.time_window import (
    count_by_day,
    filter_by_time_window,
    parse_datetime_any,
    parse_time_bound,
)
from schema.comment_schema import Comment


class TestTimeWindow(unittest.TestCase):
    def test_parse_datetime_any(self) -> None:
        self.assertEqual(
            parse_datetime_any("2026-04-20T12:30:00+08:00"),
            datetime(2026, 4, 20, 4, 30, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_datetime_any(1710000000000),
            datetime.fromtimestamp(1710000000, tz=timezone.utc),
        )

    def test_parse_time_bound_end_of_day(self) -> None:
        end = parse_time_bound("2026-04-25", end_of_day=True)
        self.assertEqual(end, datetime(2026, 4, 25, 23, 59, 59, 999999, tzinfo=timezone.utc))

    def test_filter_by_time_window(self) -> None:
        comments = [
            Comment(
                content="闪退严重",
                platform="bilibili",
                publish_time=datetime(2026, 4, 20, 10, 0, tzinfo=timezone.utc),
            ),
            Comment(
                content="旧投诉",
                platform="weibo",
                publish_time=datetime(2026, 4, 1, 10, 0, tzinfo=timezone.utc),
            ),
        ]
        filtered = filter_by_time_window(
            comments,
            start="2026-04-15",
            end="2026-04-25",
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].content, "闪退严重")

    def test_count_by_day(self) -> None:
        comments = [
            Comment(
                content="问题1",
                platform="xhs",
                publish_time=datetime(2026, 4, 24, 9, 0, tzinfo=timezone.utc),
            ),
            Comment(
                content="问题2",
                platform="xhs",
                publish_time=datetime(2026, 4, 24, 12, 0, tzinfo=timezone.utc),
            ),
            Comment(
                content="问题3",
                platform="xhs",
                publish_time=datetime(2026, 4, 25, 12, 0, tzinfo=timezone.utc),
            ),
        ]
        stats = count_by_day(comments)
        self.assertEqual(stats[date(2026, 4, 24)], 2)
        self.assertEqual(stats[date(2026, 4, 25)], 1)


if __name__ == "__main__":
    unittest.main()
