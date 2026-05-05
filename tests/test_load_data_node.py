from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import unittest

from config import CollectionConfig
from crisis_insight_engine.nodes.load_data_node import run_load_data_node
from schema.comment_schema import Comment, ContentType


class _FakeAdapter:
    def fetch_comments_with_stats(self, **kwargs):
        comments = [
            Comment(
                content="更新后频繁闪退且发热严重",
                platform="bilibili",
                content_type=ContentType.VIDEO,
                platform_content_id="BV1demo",
                publish_time=datetime(2026, 4, 20, 10, 0, tzinfo=timezone.utc),
                likes=12,
                comment_count=3,
                shares=1,
                views=100,
                is_valid=True,
            )
        ]
        return comments, {"summary": {"total_comments": 1}, "adapter_kwargs": kwargs}


class _FakeTapTapClient:
    def __init__(self) -> None:
        self.app_id = ""
        self.limit = 0
        self.detail_ids: list[str] = []
        self.reply_ids: list[str] = []

    def fetch_reviews(self, app_id: str, *, limit: int = 200):
        self.app_id = app_id
        self.limit = limit
        return [
            Comment(
                content="跑图太累，没有自动寻路",
                platform="taptap",
                content_type=ContentType.COMMENT,
                platform_content_id="r1",
                likes=5,
                is_valid=True,
            )
        ], {"source": "taptap_review_page", "returned": 1}

    def fetch_review_detail(self, review_id: str, *, app_id: str | None = None):
        self.detail_ids.append(review_id)
        return [
            Comment(
                id=review_id,
                content=f"评价{review_id}：跑图太累，没有自动寻路",
                platform="taptap",
                content_type=ContentType.COMMENT,
                platform_content_id=app_id or review_id,
                rating=1,
                likes=3,
                is_valid=True,
            )
        ], {"source": "taptap_review_detail_api", "returned": 1}

    def fetch_review_comments(self, review_id: str, *, app_id: str | None = None, limit: int = 200):
        self.reply_ids.append(review_id)
        return [
            Comment(
                id=f"{review_id}_reply",
                content=f"回复{review_id}：同意，确实劝退",
                platform="taptap",
                content_type=ContentType.COMMENT,
                platform_content_id=review_id,
                likes=1,
                is_valid=True,
            )
        ], {"source": "taptap_review_comment_api", "returned": 1}


class TestLoadDataNode(unittest.TestCase):
    def test_run_load_data_node_writes_jsonl(self) -> None:
        tmp_dir = Path("tests/.tmp_load_data_node")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        output_path = tmp_dir / "collected.jsonl"
        try:
            config = CollectionConfig(
                product="闪退",
                platform="bili",
                output_path=output_path,
            )

            result = run_load_data_node(config, adapter=_FakeAdapter())
            self.assertEqual(result["collected"], 1)
            self.assertEqual(result["output_path"], str(output_path))
            self.assertTrue(output_path.exists())

            lines = output_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn("\"content\": \"更新后频繁闪退且发热严重\"", lines[0])
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)

    def test_run_load_data_node_uses_taptap_app_id(self) -> None:
        tmp_dir = Path("tests/.tmp_load_data_node_taptap")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        output_path = tmp_dir / "collected.jsonl"
        client = _FakeTapTapClient()
        try:
            config = CollectionConfig(
                app_id="12345",
                platform="taptap",
                output_path=output_path,
                limit_per_table=50,
            )

            result = run_load_data_node(config, taptap_client=client)

            self.assertEqual(result["collected"], 1)
            self.assertEqual(client.app_id, "12345")
            self.assertEqual(client.limit, 50)
            line = output_path.read_text(encoding="utf-8").strip()
            self.assertIn("\"platform\": \"taptap\"", line)
            self.assertIn("跑图太累", line)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)

    def test_taptap_requires_app_id(self) -> None:
        config = CollectionConfig(platform="taptap")
        with self.assertRaises(ValueError):
            run_load_data_node(config, taptap_client=_FakeTapTapClient())

    def test_run_load_data_node_uses_review_ids_file(self) -> None:
        tmp_dir = Path("tests/.tmp_load_data_node_review_ids")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        ids_path = tmp_dir / "review_ids.txt"
        output_path = tmp_dir / "collected.jsonl"
        ids_path.write_text(
            "\n".join(
                [
                    "https://www.taptap.cn/review/48375515",
                    "review_id=48425619",
                    "48375515",
                ]
            ),
            encoding="utf-8",
        )
        client = _FakeTapTapClient()
        try:
            config = CollectionConfig(
                app_id="744415",
                platform="taptap",
                review_ids_file=ids_path,
                include_review_replies=True,
                output_path=output_path,
            )

            result = run_load_data_node(config, taptap_client=client)

            self.assertEqual(result["collected"], 4)
            self.assertEqual(client.detail_ids, ["48375515", "48425619"])
            self.assertEqual(client.reply_ids, ["48375515", "48425619"])
            self.assertEqual(result["stats"]["details"], 2)
            self.assertEqual(result["stats"]["replies"], 2)
            text = output_path.read_text(encoding="utf-8")
            self.assertIn("评价48375515", text)
            self.assertIn("回复48425619", text)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)

    def test_weibo_collection_disabled(self) -> None:
        config = CollectionConfig(platform="weibo")
        with self.assertRaises(ValueError):
            run_load_data_node(config, taptap_client=_FakeTapTapClient())


if __name__ == "__main__":
    unittest.main()
