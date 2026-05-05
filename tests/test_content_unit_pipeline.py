import unittest

from crisis_insight_engine.agent import run_analysis_pipeline
from crisis_insight_engine.nodes.content_unit_node import run_content_unit_node


class TestContentUnitPipeline(unittest.TestCase):
    def test_content_unit_keeps_a_comments_and_counts_b_echoes(self) -> None:
        records = [
            {
                "content_type": "content",
                "post_id": "p1",
                "content": "这次更新后boss太难，前期直接劝退",
                "clean_class": "A",
                "clean_action": "keep",
            },
            {
                "content_type": "comment",
                "comment_id": "c1",
                "parent_post_id": "p1",
                "content": "我也卡在这里，教程完全没讲清楚",
                "clean_class": "A",
                "clean_action": "keep",
            },
            {
                "content_type": "comment",
                "comment_id": "c2",
                "parent_post_id": "p1",
                "content": "我也是",
                "clean_class": "B",
                "clean_action": "aggregate_only",
            },
        ]

        result = run_content_unit_node(records)

        self.assertEqual(result["stats"]["total_units"], 1)
        unit = result["records"][0]
        self.assertEqual(unit["post_id"], "p1")
        self.assertEqual(unit["a_comments"], ["我也卡在这里，教程完全没讲清楚"])
        self.assertEqual(unit["echo_count"], 1)
        self.assertEqual(unit["total_reach"], 3)

    def test_hierarchical_analysis_uses_negative_units_and_free_topics(self) -> None:
        records = [
            {
                "content_type": "content",
                "post_id": "p1",
                "platform": "weibo",
                "time": "2026-05-01T10:00:00+08:00",
                "content": "游戏关卡太难了，boss机制恶心，完全劝退",
                "sentiment": "negative",
                "sentiment_score": 0.9,
            },
            {
                "content_type": "comment",
                "comment_id": "c1",
                "parent_post_id": "p1",
                "platform": "weibo",
                "time": "2026-05-01T10:01:00+08:00",
                "content": "我也觉得boss太难，打不过去",
            },
            {
                "content_type": "comment",
                "comment_id": "c2",
                "parent_post_id": "p1",
                "platform": "weibo",
                "time": "2026-05-01T10:02:00+08:00",
                "content": "我也是",
            },
        ]

        result = run_analysis_pipeline(
            records,
            product_name="测试游戏",
            report_period={"start": "2026-05-01", "end": "2026-05-01"},
            cleaning_mode="hierarchical",
            use_model_sentiment=False,
            include_report_summary=True,
        )

        self.assertIn("content_units", result)
        self.assertIn("free_topics", result)
        self.assertIn("topic_merge", result)
        self.assertEqual(len(result["content_units"]["records"]), 1)
        self.assertEqual(len(result["negative_units"]), 1)
        self.assertEqual(result["negative_units"][0]["echo_count"], 1)
        self.assertTrue(result["negative_units"][0]["free_topics"])
        self.assertIn("report_text", result["report_summary"])
        report_text = result["report_summary"]["report_text"]
        self.assertIn("危机仪表盘", report_text)
        self.assertIn("问题优先级矩阵", report_text)
        self.assertIn("趋势与异常", report_text)
        self.assertIn("情绪压力指标", report_text)
        self.assertIn("处置建议表", report_text)


if __name__ == "__main__":
    unittest.main()
