import unittest

from crisis_insight_engine.nodes.clean_data_node import run_clean_data_node
from crisis_insight_engine.nodes.sentiment_node import run_sentiment_node
from crisis_insight_engine.nodes.trend_node import run_trend_node


class TestNodesPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            {
                "comment_id": "1",
                "platform": "bilibili",
                "time": "2026-04-24T10:00:00+08:00",
                "content": "更新后一直闪退，客服不处理",
            },
            {
                "comment_id": "2",
                "platform": "weibo",
                "time": "2026-04-25T10:00:00+08:00",
                "content": "充值扣费不到账，准备投诉",
            },
            {
                "comment_id": "3",
                "platform": "weibo",
                "time": "2026-04-25T11:00:00+08:00",
                "content": "充值扣费不到账，准备投诉",  # duplicate
            },
            {
                "comment_id": "4",
                "platform": "xhs",
                "time": "2026-04-26T10:00:00+08:00",
                "content": "点击链接领取奖励",  # spam
            },
        ]

    def test_clean_node(self) -> None:
        result = run_clean_data_node(self.records)
        self.assertEqual(result["stats"]["input_total"], 4)
        self.assertEqual(result["stats"]["kept_total"], 2)
        self.assertEqual(result["stats"]["reason_breakdown"].get("duplicate"), 1)
        self.assertEqual(result["stats"]["reason_breakdown"].get("spam_link"), 1)

    def test_sentiment_node_keyword_fallback(self) -> None:
        clean = run_clean_data_node(self.records)["records"]
        result = run_sentiment_node(clean, use_model=False)
        self.assertEqual(len(result["records"]), 2)
        self.assertIn("sentiment_keyword_fallback", result["fallback_used"])
        neg_count = result["stats"]["distribution"].get("negative", 0)
        self.assertGreaterEqual(neg_count, 1)
        print(f"[FALLBACK_USED] sentiment_node: {result['fallback_used']}")

    def test_trend_node(self) -> None:
        clean = run_clean_data_node(self.records)["records"]
        sentiment = run_sentiment_node(clean, use_model=False)["records"]
        trend = run_trend_node(sentiment)
        self.assertTrue(trend["has_time_field"])
        self.assertGreaterEqual(len(trend["series"]), 1)
        self.assertIn("trend_type", trend)

    def test_dg_service_split_and_ratio(self) -> None:
        records = [
            {"comment_id": "n1", "platform": "weibo", "content": "更新后频繁闪退，卡顿严重"},
            {"comment_id": "n2", "platform": "weibo", "content": "王者荣耀世界代肝接单，可接包月"},
            {"comment_id": "n3", "platform": "weibo", "content": "r 单来，带价私聊"},
        ]
        result = run_clean_data_node(records)
        self.assertEqual(result["stats"]["kept_total"], 1)
        self.assertEqual(result["stats"]["dg_service_filtered"], 2)
        self.assertAlmostEqual(result["stats"]["dg_ratio_in_normal_scope"], 2 / 3, places=4)


if __name__ == "__main__":
    unittest.main()
