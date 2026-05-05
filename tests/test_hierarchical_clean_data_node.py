import unittest

from crisis_insight_engine.nodes.clean_data_node import run_clean_data_node


class _DummyJsonClient:
    def chat(self, **kwargs):
        _ = kwargs
        return (
            '{"is_real_player_feedback": true, "target": "product", '
            '"feedback_type": "complaint", "sentiment": "negative", "confidence": 0.92}'
        )


class _CategoryClient:
    def __init__(self, category: str, target: str = "product") -> None:
        self.category = category
        self.target = target

    def chat(self, **kwargs):
        _ = kwargs
        return (
            '{"category": "%s", "target": "%s", "feedback_type": "other", '
            '"sentiment": "negative", "confidence": 0.91}'
            % (self.category, self.target)
        )


class TestHierarchicalCleanDataNode(unittest.TestCase):
    def test_hierarchical_mode_without_llm(self) -> None:
        records = [
            {"comment_id": "1", "content_type": "comment", "platform": "weibo", "content": "更新后一直闪退"},
            {"comment_id": "2", "content_type": "comment", "platform": "weibo", "content": "加我微信点击链接领福利"},
            {"comment_id": "3", "content_type": "comment", "platform": "weibo", "content": "我也是"},
            {"comment_id": "4", "content_type": "comment", "platform": "weibo", "content": "博主今天又在带节奏，这条不是产品反馈"},
        ]

        result = run_clean_data_node(
            records,
            cleaning_mode="hierarchical",
            product_keywords=["王者荣耀世界"],
            keep_invalid=True,
            llm_client=None,
        )
        self.assertEqual(result["stats"]["mode"], "hierarchical")
        self.assertIn("hierarchical_cleaner_llm_not_configured", result["fallback_used"])
        self.assertIn("hierarchical_cleaner_llm_fallback", result["fallback_used"])
        self.assertEqual(result["stats"]["input_total"], 4)
        self.assertGreaterEqual(result["stats"]["clean_class_breakdown"].get("A", 0), 1)
        print(f"[FALLBACK_USED] hierarchical_clean_data_node: {result['fallback_used']}")

    def test_hierarchical_llm_budget_exhausted(self) -> None:
        records = [
            {"comment_id": "1", "content_type": "comment", "platform": "weibo", "content": "博主这波就是误导"},
            {"comment_id": "2", "content_type": "comment", "platform": "weibo", "content": "UP主是不是带节奏"},
            {"comment_id": "3", "content_type": "comment", "platform": "weibo", "content": "楼主这条信息有误"},
        ]
        result = run_clean_data_node(
            records,
            cleaning_mode="hierarchical",
            product_keywords=["王者荣耀世界"],
            keep_invalid=True,
            llm_client=_DummyJsonClient(),
            llm_max_calls=1,
        )
        self.assertIn("hierarchical_cleaner_llm_budget_exhausted", result["fallback_used"])
        self.assertIn("hierarchical_cleaner_llm_fallback", result["fallback_used"])
        self.assertGreaterEqual(result["stats"].get("llm_calls", 0), 2)
        print(f"[FALLBACK_USED] hierarchical_clean_data_budget: {result['fallback_used']}")

    def test_esports_team_attack_is_not_product_feedback(self) -> None:
        records = [
            {
                "content": "微博俱乐部WB王者荣耀战队 北京微博你是世界上最恶心的队伍",
                "content_type": "content",
                "platform": "weibo",
            }
        ]
        result = run_clean_data_node(
            records,
            cleaning_mode="hierarchical",
            product_keywords=["王者荣耀世界"],
            keep_invalid=True,
        )

        self.assertEqual(len(result["records"]), 1)
        self.assertFalse(result["records"][0]["is_valid"])
        self.assertEqual(result["records"][0]["invalid_reason"], "offtopic_event_or_fandom")

    def test_esports_words_do_not_drop_product_issue(self) -> None:
        records = [
            {
                "content": "匹配到的队伍强度差距太大，连败体验很差",
                "content_type": "content",
                "platform": "weibo",
            }
        ]
        result = run_clean_data_node(
            records,
            cleaning_mode="hierarchical",
            product_keywords=["王者荣耀世界"],
            keep_invalid=True,
        )

        self.assertEqual(len(result["records"]), 1)
        self.assertTrue(result["records"][0]["is_valid"])

    def test_new_llm_category_emotion_vent_is_aggregate_only(self) -> None:
        records = [
            {
                "content": "这游戏真的让我ptsd了服了服了",
                "content_type": "content",
                "platform": "weibo",
            }
        ]
        result = run_clean_data_node(
            records,
            cleaning_mode="hierarchical",
            product_keywords=["测试游戏"],
            keep_invalid=True,
            llm_client=_CategoryClient("emotion_vent"),
        )

        self.assertEqual(result["records"][0]["clean_class"], "B")
        self.assertEqual(result["records"][0]["clean_action"], "aggregate_only")
        self.assertEqual(result["records"][0]["llm_category"], "emotion_vent")

    def test_new_llm_category_product_feedback_is_kept(self) -> None:
        records = [
            {
                "content": "关卡boss设计完全打不过，教程也没讲清楚",
                "content_type": "comment",
                "platform": "weibo",
            }
        ]
        result = run_clean_data_node(
            records,
            cleaning_mode="hierarchical",
            product_keywords=["测试游戏"],
            keep_invalid=True,
            llm_client=_CategoryClient("product_feedback"),
        )

        self.assertEqual(result["records"][0]["clean_class"], "A")
        self.assertEqual(result["records"][0]["clean_action"], "keep")


if __name__ == "__main__":
    unittest.main()
