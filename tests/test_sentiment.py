import unittest

from crisis_insight_engine.tools.sentiment_analyzer import SentimentAnalyzer


class _FakeAnalyzer(SentimentAnalyzer):
    def _predict_scores(self, texts):  # type: ignore[override]
        outputs = []
        for text in texts:
            if "好" in text:
                outputs.append(
                    [
                        {"label": "positive", "score": 0.91},
                        {"label": "negative", "score": 0.09},
                    ]
                )
            else:
                outputs.append(
                    [
                        {"label": "negative", "score": 0.88},
                        {"label": "positive", "score": 0.12},
                    ]
                )
        return outputs


class TestSentimentAnalyzer(unittest.TestCase):
    def test_analyze_text_empty(self) -> None:
        analyzer = _FakeAnalyzer()
        result = analyzer.analyze_text("")
        self.assertEqual(result.label, "empty")
        self.assertEqual(result.polarity, "neutral")

    def test_analyze_text_negative(self) -> None:
        analyzer = _FakeAnalyzer()
        result = analyzer.analyze_text("这个产品太差了")
        self.assertEqual(result.label, "negative")
        self.assertEqual(result.polarity, "negative")
        self.assertGreater(result.score, 0.8)

    def test_analyze_batch_keeps_order(self) -> None:
        analyzer = _FakeAnalyzer()
        results = analyzer.analyze_batch(["这个产品太差了", "", "这个产品真好"])
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].polarity, "negative")
        self.assertEqual(results[1].label, "empty")
        self.assertEqual(results[2].polarity, "positive")


if __name__ == "__main__":
    unittest.main()
