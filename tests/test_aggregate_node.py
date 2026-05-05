import unittest

from crisis_insight_engine.nodes.aggregate_node import run_aggregate_node


class TestAggregateNode(unittest.TestCase):
    def test_run_aggregate_node(self) -> None:
        issue_recharge = "\u5145\u503c/\u9000\u6b3e\u95ee\u9898"
        issue_perf = "Bug/\u6027\u80fd\u95ee\u9898"
        issue_heavy = "\u6d3b\u52a8\u8d1f\u62c5\u8fc7\u91cd"

        records = [
            {
                "comment_id": "1",
                "text_clean": "\u5145\u503c\u6263\u4e86\u94b1\u4e0d\u5230\u8d26",
                "sentiment": "negative",
                "platform": "bilibili",
                "primary_issue": issue_recharge,
                "secondary_issues": "",
                "matched_keywords": "\u5145\u503c|\u4e0d\u5230\u8d26",
                "issue_confidence": 0.95,
                "likes": 20,
                "comment_count": 3,
                "shares": 1,
                "views": 200,
            },
            {
                "comment_id": "2",
                "text_clean": "\u66f4\u65b0\u540e\u4e00\u76f4\u95ea\u9000\u5ba2\u670d\u4e5f\u4e0d\u56de",
                "sentiment": "negative",
                "platform": "weibo",
                "primary_issue": issue_perf,
                "secondary_issues": "\u5ba2\u670d/\u5b98\u65b9\u56de\u5e94\u95ee\u9898",
                "matched_keywords": "\u95ea\u9000|\u5ba2\u670d|\u4e0d\u56de",
                "issue_confidence": 0.90,
                "likes": 15,
                "comment_count": 2,
                "shares": 2,
                "views": 100,
            },
            {
                "comment_id": "3",
                "text_clean": "\u8fd9\u7248\u672c\u6bcf\u5929\u50cf\u4e0a\u73ed",
                "sentiment": "negative",
                "platform": "xhs",
                "primary_issue": issue_heavy,
                "secondary_issues": "",
                "matched_keywords": "\u6bcf\u5929\u50cf\u4e0a\u73ed",
                "issue_confidence": 0.85,
                "likes": 5,
                "comment_count": 1,
                "shares": 0,
                "views": 80,
            },
            {
                "comment_id": "4",
                "text_clean": "\u95ea\u9000\u53ef\u80fd\u662f\u624b\u673a\u95ee\u9898\uff0c\u6211\u8fd9\u91cc\u6682\u65f6\u8fd8\u597d",
                "sentiment": "neutral",
                "platform": "bilibili",
                "primary_issue": issue_perf,
                "secondary_issues": "",
                "matched_keywords": "\u95ea\u9000",
                "issue_confidence": 0.60,
                "likes": 3,
                "comment_count": 0,
                "shares": 0,
                "views": 20,
            },
        ]

        agg = run_aggregate_node(
            records,
            top_k_keywords=5,
            high_risk_threshold=0.9,
            representative_per_issue=2,
        )

        self.assertEqual(agg["total_comments"], 4)
        self.assertEqual(agg["high_risk"]["count"], 2)
        self.assertEqual(agg["high_risk"]["comment_ids"], ["1", "2"])

        issue_names = [x["name"] for x in agg["primary_issue_distribution"]]
        self.assertIn(issue_recharge, issue_names)
        self.assertIn(issue_perf, issue_names)
        self.assertIn(issue_heavy, issue_names)

        top_keywords = [x["keyword"] for x in agg["top_matched_keywords"]]
        self.assertIn("\u95ea\u9000", top_keywords)
        self.assertIn("\u5145\u503c", top_keywords)

        self.assertIn("representative_comments", agg)
        reps = agg["representative_comments"]
        self.assertIn(issue_perf, reps)
        self.assertEqual(len(reps[issue_perf]), 2)
        self.assertEqual(reps[issue_perf][0]["comment_id"], "2")
        self.assertEqual(
            set(reps[issue_perf][0].keys()),
            {
                "comment_id",
                "text_clean",
                "sentiment",
                "issue_confidence",
                "matched_keywords",
                "platform",
            },
        )


if __name__ == "__main__":
    unittest.main()
