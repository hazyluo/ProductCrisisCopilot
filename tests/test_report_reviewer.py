import unittest

from report_engine.report_reviewer import review_report_metrics


class TestReportReviewer(unittest.TestCase):
    def test_review_warns_when_evidence_missing(self) -> None:
        metrics = {
            "meta": {"sample_size": 10},
            "issues": [
                {"issue_type": "服务器性能", "representative_comment_ids": []},
            ],
            "risk_scoring": {"confidence_note": ""},
            "topic_risk_ranking": [{"topic": "服务器性能", "count": 3}],
            "low_freq_high_risk_topics": [],
        }
        result = review_report_metrics(metrics)
        self.assertIn(result["status"], {"needs_attention", "needs_fix"})
        self.assertTrue(len(result["findings"]) >= 1)


if __name__ == "__main__":
    unittest.main()
