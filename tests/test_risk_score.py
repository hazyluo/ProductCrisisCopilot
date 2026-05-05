import unittest

from crisis_insight_engine.nodes.aggregate_node import run_aggregate_node
from crisis_insight_engine.nodes.risk_score_node import run_risk_score_node
from crisis_insight_engine.tools.risk_scorer import RiskScorer


class TestRiskScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            {
                "comment_id": "1",
                "sentiment": "negative",
                "primary_issue": "\u5145\u503c/\u9000\u6b3e\u95ee\u9898",
                "issue_confidence": 0.95,
                "matched_keywords": "\u5145\u503c|\u4e0d\u5230\u8d26",
            },
            {
                "comment_id": "2",
                "sentiment": "negative",
                "primary_issue": "\u5145\u503c/\u9000\u6b3e\u95ee\u9898",
                "issue_confidence": 0.90,
                "matched_keywords": "\u5145\u503c|\u6263\u8d39",
            },
            {
                "comment_id": "3",
                "sentiment": "negative",
                "primary_issue": "Bug/\u6027\u80fd\u95ee\u9898",
                "issue_confidence": 0.88,
                "matched_keywords": "\u95ea\u9000",
            },
            {
                "comment_id": "4",
                "sentiment": "neutral",
                "primary_issue": "Bug/\u6027\u80fd\u95ee\u9898",
                "issue_confidence": 0.50,
                "matched_keywords": "\u5361\u987f",
            },
        ]

    def test_score_from_records(self) -> None:
        scorer = RiskScorer()
        result = scorer.score(self.records)
        self.assertGreaterEqual(result.score, 0)
        self.assertIn(result.level, {"\u4f4e\u98ce\u9669", "\u4e2d\u98ce\u9669", "\u4e2d\u9ad8\u98ce\u9669", "\u9ad8\u98ce\u9669"})
        self.assertTrue(len(result.topic_ranking) >= 1)
        self.assertIn("overall_topic_avg", result.component_scores)
        self.assertIn("overall_concentration", result.component_scores)

    def test_score_override_negative_ratio(self) -> None:
        scorer = RiskScorer()
        agg = run_aggregate_node(self.records)
        result = scorer.score(agg, negative_ratio=0.2)
        self.assertAlmostEqual(result.negative_ratio, 0.2)
        self.assertGreaterEqual(result.score, 0.0)

    def test_score_fallback_empty_input(self) -> None:
        scorer = RiskScorer()
        result = scorer.score([])
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.level, "\u4f4e\u98ce\u9669")
        self.assertTrue(result.fallback_used)
        print("[FALLBACK_USED] risk_scorer: empty_input -> zero_score_fallback")

    def test_risk_score_node_output(self) -> None:
        result = run_risk_score_node(self.records)
        self.assertIn("score", result)
        self.assertIn("level", result)
        self.assertIn("drivers", result)
        self.assertIn("component_scores", result)
        self.assertIn("topic_ranking", result)


if __name__ == "__main__":
    unittest.main()
