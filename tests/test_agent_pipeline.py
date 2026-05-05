import unittest

from crisis_insight_engine.agent import run_analysis_pipeline


class TestAgentPipeline(unittest.TestCase):
    def test_run_analysis_pipeline(self) -> None:
        records = [
            {
                "comment_id": "1",
                "platform": "B站",
                "time": "2026-04-24T10:00:00+08:00",
                "content": "更新后一直闪退，客服不处理",
                "url": "https://www.bilibili.com/video/BV1demo1",
            },
            {
                "comment_id": "2",
                "platform": "微博",
                "time": "2026-04-25T11:00:00+08:00",
                "content": "充值扣费不到账，准备投诉",
                "url": "https://weibo.com/u/123",
            },
            {
                "comment_id": "3",
                "platform": "微博",
                "time": "2026-04-25T11:05:00+08:00",
                "content": "点击链接领取奖励",  # spam
            },
        ]

        result = run_analysis_pipeline(
            records,
            product_name="产品A",
            use_model_sentiment=False,
            include_report_summary=False,
        )

        self.assertIn("clean", result)
        self.assertIn("sentiment", result)
        self.assertIn("aggregate", result)
        self.assertIn("trend", result)
        self.assertIn("risk", result)
        self.assertIn("fallback_used", result)

        clean_records = result["clean"]["records"]
        self.assertEqual(len(clean_records), 2)
        self.assertEqual(clean_records[0]["platform"], "bilibili")
        self.assertEqual(clean_records[1]["platform"], "weibo")

        self.assertIn("sentiment_keyword_fallback", result["fallback_used"])
        self.assertIn("score", result["risk"])
        print(f"[FALLBACK_USED] analysis_pipeline: {result['fallback_used']}")


if __name__ == "__main__":
    unittest.main()

