import unittest

from plugins.mediacrawler.client import MediaCrawlerClient


class _FakeMediaCrawlerClient(MediaCrawlerClient):
    def __init__(self, rows_by_table: dict[str, list[dict]]):
        super().__init__(connection_url="mysql+pymysql://u:p@localhost:3306/db")
        self._rows_by_table = rows_by_table

    def _fetch_rows(self, table_name: str, limit: int = 200) -> list[dict]:
        rows = self._rows_by_table.get(table_name, [])
        return rows[:limit]


class TestMediaCrawlerClient(unittest.TestCase):
    def test_fetch_comments_from_table_with_keyword(self) -> None:
        client = _FakeMediaCrawlerClient(
            {
                "bilibili_video": [
                    {"title": "更新后闪退严重", "bvid": "BV1a"},
                    {"title": "画质提升明显", "bvid": "BV1b"},
                ]
            }
        )
        comments, stats = client.fetch_comments_from_table(
            "bilibili_video",
            keyword="闪退",
        )
        self.assertEqual(len(comments), 1)
        self.assertEqual(stats["rows"], 2)
        self.assertEqual(stats["rows_after_keyword_filter"], 1)
        self.assertEqual(stats["valid"], 1)

    def test_fetch_from_tables_aggregate(self) -> None:
        client = _FakeMediaCrawlerClient(
            {
                "bilibili_video": [{"title": "发热严重", "bvid": "BV1x"}],
                "weibo_note_comment": [{"content": "客服态度差", "id": "c1"}],
            }
        )
        comments, result = client.fetch_from_tables(
            ["bilibili_video", "weibo_note_comment"],
            limit_per_table=50,
        )
        self.assertEqual(len(comments), 2)
        self.assertEqual(result["summary"]["tables"], 2)
        self.assertEqual(result["summary"]["total_comments"], 2)
        self.assertIn("bilibili_video", result["by_table"])
        self.assertIn("weibo_note_comment", result["by_table"])

    def test_comment_table_uses_parent_id_link_when_keyword_provided(self) -> None:
        client = _FakeMediaCrawlerClient(
            {
                "weibo_note": [
                    {"note_id": "n1", "content": "王者荣耀世界 闪退严重"},
                    {"note_id": "n2", "content": "其他内容"},
                ],
                "weibo_note_comment": [
                    {"id": "c1", "note_id": "n1", "content": "客服不处理，问题还在"},
                    {"id": "c2", "note_id": "n1", "content": "已经申请退款"},
                    {"id": "c3", "note_id": "n2", "content": "与本次关键词无关"},
                ],
            }
        )
        comments, result = client.fetch_from_tables(
            ["weibo_note", "weibo_note_comment"],
            limit_per_table=50,
            keyword="王者荣耀世界",
            source_keyword="王者荣耀世界",
        )
        self.assertEqual(len(comments), 3)  # 1 note + 2 linked comments
        comment_stats = result["by_table"]["weibo_note_comment"]
        self.assertEqual(comment_stats["filter_mode"], "parent_id_linked")
        self.assertEqual(comment_stats["rows_after_keyword_filter"], 2)
        self.assertEqual(comment_stats["parent_ids_count"], 1)


if __name__ == "__main__":
    unittest.main()
