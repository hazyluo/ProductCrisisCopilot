import unittest

from crisis_insight_engine.nodes.issue_cluster_node import run_issue_cluster_node
from crisis_insight_engine.tools.topic_cluster import ISSUE_KEYWORDS, classify_issue, classify_issue_records


def _topic_by_keyword(keyword: str) -> str:
    for topic, words in ISSUE_KEYWORDS.items():
        if keyword in words:
            return topic
    return "其他"


class _DummyBatchTopicClient:
    def __init__(self) -> None:
        self.calls = 0
        self.hot_topics = ["充值到账争议", "版本稳定性问题", "活动奖励不满", "前期引导劝退", "宣发认知不足"]

    def chat(self, **kwargs):
        self.calls += 1
        return (
            '{"hot_issues":['
            '{"topic":"充值到账争议","description":"充值后权益未到账","severity_score":90,"keywords":["充值","不到账"]},'
            '{"topic":"版本稳定性问题","description":"闪退卡顿","severity_score":85,"keywords":["闪退"]},'
            '{"topic":"活动奖励不满","description":"奖励和任务体验不佳","severity_score":55,"keywords":["奖励"]},'
            '{"topic":"前期引导劝退","description":"新手阶段不顺","severity_score":60,"keywords":["引导"]},'
            '{"topic":"宣发认知不足","description":"传播和认知问题","severity_score":45,"keywords":["宣发"]}],'
            '"items":['
            '{"comment_id":"1","feedback_topic":"充值到账争议","sub_topic":"充值不到账","confidence":0.9,"matched_keywords":["充值","不到账"],"reason":"充值扣费不到账"},'
            '{"comment_id":"2","feedback_topic":"版本稳定性问题","sub_topic":"情绪吐槽","confidence":0.72,"matched_keywords":[],"reason":"负面体验吐槽"}]}'
        )


class _DummyCustomTopicClient:
    def __init__(self) -> None:
        self.calls = 0
        self.custom_topic = "美术表现争议"

    def chat(self, **kwargs):
        self.calls += 1
        return (
            '{"hot_issues":['
            '{"topic":"美术表现争议","description":"实机视觉与宣传差异","severity_score":62,"keywords":["脸模","实机"]},'
            '{"topic":"前期引导劝退","description":"新手体验不顺","severity_score":60,"keywords":["引导"]},'
            '{"topic":"功能缺失争议","description":"基础功能缺失","severity_score":58,"keywords":["功能"]},'
            '{"topic":"性能稳定性反馈","description":"运行体验问题","severity_score":80,"keywords":["卡顿"]},'
            '{"topic":"宣发预期落差","description":"宣发与玩家预期不一致","severity_score":55,"keywords":["宣传"]}],'
            '"items":[{"comment_id":"x1","feedback_topic":"'
            + self.custom_topic
            + '","sub_topic":"角色视觉反馈","confidence":0.84,'
            '"matched_keywords":["脸模","实机"],"reason":"rule vocab missed visual complaint"}]}'
        )


class TestIssueCluster(unittest.TestCase):
    def test_classify_issue_examples(self) -> None:
        recharge_topic = _topic_by_keyword("充值")
        perf_topic = _topic_by_keyword("闪退")

        r1 = classify_issue("充值扣了钱不到账，准备投诉", sentiment="negative", comment_id="1").to_record()
        self.assertEqual(r1["primary_issue"], recharge_topic)
        self.assertIn("充值", r1["matched_keywords"])
        self.assertGreaterEqual(r1["issue_confidence"], 0.4)
        self.assertIn(r1["emotion_intensity"], {"危机信号", "愤怒声讨", "情绪抱怨", "理性反馈"})
        self.assertIn(r1["spread_potential"], {"高", "中高", "中", "低"})

        r2 = classify_issue("更新后一直闪退客服也不回", sentiment="negative", comment_id="2").to_record()
        self.assertEqual(r2["primary_issue"], perf_topic)
        self.assertIn("客服", r2["matched_keywords"])
        self.assertGreaterEqual(r2["risk_score"], 0.0)

    def test_structured_fields(self) -> None:
        records = [
            {"id": 1, "content": "充值扣了钱不到账", "sentiment": "negative"},
            {"id": 2, "content": "更新后一直闪退客服也不回", "sentiment": "negative"},
            {"id": 3, "content": "建议优化新手引导", "sentiment": "negative"},
        ]
        results = classify_issue_records(records)
        self.assertEqual(len(results), 3)
        required = {
            "comment_id",
            "text_clean",
            "sentiment",
            "primary_issue",
            "secondary_issues",
            "matched_keywords",
            "issue_confidence",
            "feedback_topic",
            "sub_topic",
            "topic_confidence",
            "topic_source",
            "emotion_intensity",
            "emotion_score",
            "spread_potential",
            "spread_score",
            "support_signal",
            "risk_score",
            "risk_level",
        }
        self.assertTrue(required.issubset(set(results[0].keys())))
        self.assertEqual(results[0]["comment_id"], "1")

    def test_issue_cluster_node(self) -> None:
        records = [
            {"comment_id": "1", "text_clean": "充值扣了钱不到账", "sentiment": "negative"},
            {"comment_id": "2", "text_clean": "更新后一直闪退客服也不回", "sentiment": "negative"},
        ]
        results = run_issue_cluster_node(records)
        self.assertEqual(len(results), 2)
        self.assertIn(results[0]["primary_issue"], set(ISSUE_KEYWORDS.keys()))

    def test_batch_llm_for_low_confidence_records(self) -> None:
        client = _DummyBatchTopicClient()
        records = [
            {"comment_id": "1", "content": "充值扣了钱不到账", "sentiment": "negative"},
            {"comment_id": "2", "content": "这版本太离谱了，真的受不了", "sentiment": "negative"},
        ]
        results = classify_issue_records(
            records,
            llm_client=client,
            rule_conf_threshold=0.99,
            llm_batch_size=10,
        )
        self.assertEqual(len(results), 2)
        by_id = {x["comment_id"]: x for x in results}
        self.assertEqual(by_id["1"]["topic_source"], "llm_hot_issue")
        self.assertEqual(by_id["1"]["primary_issue"], "充值到账争议")
        self.assertEqual(by_id["2"]["topic_source"], "llm_hot_issue")
        self.assertNotEqual(by_id["2"]["primary_issue"], "其他")
        self.assertGreaterEqual(client.calls, 1)

    def test_llm_custom_topic_is_not_forced_to_other(self) -> None:
        client = _DummyCustomTopicClient()
        other_topic = next((topic for topic, words in ISSUE_KEYWORDS.items() if not words), "其他")
        results = classify_issue_records(
            [{"comment_id": "x1", "content": "脸模很怪，宣传片和实机差很多", "sentiment": "negative"}],
            llm_client=client,
            rule_conf_threshold=0.8,
            llm_batch_size=10,
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["primary_issue"], client.custom_topic)
        self.assertEqual(results[0]["feedback_topic"], client.custom_topic)
        self.assertNotEqual(results[0]["primary_issue"], other_topic)
        self.assertEqual(results[0]["topic_source"], "llm_hot_issue")
        self.assertEqual(results[0]["hot_issue_min_count"], 5)
        self.assertGreaterEqual(client.calls, 1)


if __name__ == "__main__":
    unittest.main()
