import unittest
from pathlib import Path

from crisis_insight_engine.nodes.report_summary_node import run_report_summary_node
from report_engine.report_generator import ReportGenerator


class _DummyReviewLLM:
    def chat(self, *, system: str, user: str) -> str:
        _ = user
        if "质检员" in system:
            return (
                '{"status":"revised","score":88,'
                '"findings":[{"level":"warning","message":"补充置信度说明","fix":"已补充"}],'
                '"revised_report":"# 修订后报告\\n\\n已完成LLM审查和修订。"}'
            )
        return "# 初稿报告\n\n等待审查。"


class _DummyDirectRawLLM:
    def __init__(self) -> None:
        self.system = ""
        self.user = ""

    def chat(self, *, system: str, user: str) -> str:
        self.system = system
        self.user = user
        return "# Direct Raw Report\n\nok"


class _FailingLLM:
    def chat(self, *, system: str, user: str) -> str:
        _ = system, user
        raise RuntimeError("boom")


class TestReportGeneration(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = {
            "product_name": "产品A",
            "report_period": {"start": "2026-04-20", "end": "2026-04-26"},
            "source_platforms": ["bilibili", "weibo"],
            "comments": [
                {
                    "comment_id": "1",
                    "platform": "bilibili",
                    "time": "2026-04-24T10:00:00+08:00",
                    "content": "更新后一直闪退，客服不处理",
                    "like_count": 10,
                    "reply_count": 2,
                    "share_count": 1,
                    "keyword_hit": "闪退|客服不处理",
                    "issue_type": "服务器性能",
                    "sentiment_label": "negative",
                },
                {
                    "comment_id": "2",
                    "platform": "weibo",
                    "time": "2026-04-25T12:00:00+08:00",
                    "content": "充值扣费不到账，准备投诉退款",
                    "like_count": 6,
                    "reply_count": 1,
                    "share_count": 0,
                    "keyword_hit": "充值|扣费|投诉|退款",
                    "issue_type": "付费/氪金",
                    "sentiment_label": "negative",
                },
                {
                    "comment_id": "3",
                    "platform": "bilibili",
                    "time": "2026-04-26T09:00:00+08:00",
                    "content": "建议优化新手引导",
                    "like_count": 2,
                    "reply_count": 0,
                    "share_count": 0,
                    "keyword_hit": "",
                    "issue_type": "新手引导问题",
                    "sentiment_label": "neutral",
                },
            ],
        }

    def test_generate_markdown_without_llm(self) -> None:
        generator = ReportGenerator()
        output_path = Path("report_engine/outputs/test_v1_report.md")
        result = generator.generate(
            self.payload,
            output_format="markdown",
            output_path=output_path,
        )

        self.assertTrue(output_path.exists())
        self.assertIn("metrics_llm_not_configured", result["fallback_used"])
        self.assertIn("render_llm_not_configured", result["fallback_used"])
        self.assertIn("review_llm_not_configured", result["fallback_used"])
        self.assertIn("# 《产品A负面舆情报告》", result["report_text"])
        self.assertIn("## 一. 整体数据概况", result["report_text"])
        self.assertIn("## 二. 核心问题排序", result["report_text"])
        self.assertIn("## 三. 与往期相比", result["report_text"])
        self.assertIn("topic_risk_ranking", result["metrics_json"])
        print(f"[FALLBACK_USED] report_generation(markdown): {result['fallback_used']}")

    def test_generate_html_without_llm(self) -> None:
        generator = ReportGenerator()
        output_path = Path("report_engine/outputs/test_v1_report.html")
        result = generator.generate(
            self.payload,
            output_format="html",
            output_path=output_path,
        )

        self.assertTrue(output_path.exists())
        self.assertIn("<!doctype html>", result["report_text"].lower())
        self.assertIn("负面舆情报告", result["report_text"])
        self.assertIn("metrics_llm_not_configured", result["fallback_used"])
        print(f"[FALLBACK_USED] report_generation(html): {result['fallback_used']}")

    def test_llm_review_revises_final_report(self) -> None:
        generator = ReportGenerator(render_llm_client=_DummyReviewLLM())
        output_path = Path("report_engine/outputs/test_v1_report_reviewed.md")
        result = generator.generate(
            self.payload,
            output_format="markdown",
            output_path=output_path,
            render_llm_client=_DummyReviewLLM(),
        )

        self.assertTrue(output_path.exists())
        self.assertIn("# 修订后报告", result["report_text"])
        self.assertIn("## LLM 报告审查与修订记录", result["report_text"])
        self.assertEqual(result["metrics_json"]["llm_report_review"]["status"], "revised")
        self.assertTrue(result["metrics_json"]["llm_report_review"]["used_revised_report"])

    def test_render_llm_error_is_reported_in_fallback_used(self) -> None:
        generator = ReportGenerator(render_llm_client=_FailingLLM())
        output_path = Path("report_engine/outputs/test_v1_report_render_fallback.md")
        result = generator.generate(
            self.payload,
            output_format="markdown",
            output_path=output_path,
            render_llm_client=_FailingLLM(),
        )

        self.assertTrue(output_path.exists())
        self.assertIn("render_llm_error:RuntimeError", result["fallback_used"])
        self.assertTrue(
            any(str(item).startswith("review_llm_fallback") for item in result["fallback_used"])
        )

    def test_generate_direct_raw_report_uses_original_comments(self) -> None:
        llm = _DummyDirectRawLLM()
        generator = ReportGenerator(render_llm_client=llm)
        output_path = Path("report_engine/outputs/test_direct_raw_report.md")
        result = generator.generate_direct_raw(
            self.payload,
            output_format="markdown",
            output_path=output_path,
        )

        self.assertTrue(output_path.exists())
        self.assertEqual(result["report_text"], "# Direct Raw Report\n\nok")
        self.assertIn("直接引用原文", llm.system)
        self.assertIn("不能只写条数", llm.system)
        self.assertIn("自动寻路", llm.system)
        self.assertIn("原神/洛克王国", llm.system)
        self.assertIn("risk=", llm.user)
        self.assertIn("1.", llm.user)
        self.assertEqual(result["metrics_json"]["direct_raw_report"]["negative_comments"], 2)

    def test_fallback_root_cause_uses_specific_product_signals(self) -> None:
        payload = {
            "product_name": "王者荣耀世界",
            "comments": [
                {
                    "comment_id": "1",
                    "platform": "weibo",
                    "time": "2026-04-24T10:00:00+08:00",
                    "content": "开放世界还要一直手动跑图，手游没自动寻路真的累",
                    "sentiment_label": "negative",
                },
                {
                    "comment_id": "2",
                    "platform": "weibo",
                    "time": "2026-04-24T11:00:00+08:00",
                    "content": "不如原神，也撞上洛克王国，竞品对比太明显",
                    "sentiment_label": "negative",
                },
            ],
        }

        metrics = run_report_summary_node(payload)

        self.assertTrue(all("ratio" in issue for issue in metrics["issues"]))
        root_cause = "\n".join(issue["root_cause_hypothesis"] for issue in metrics["issues"])
        self.assertIn("自动寻路", root_cause)
        self.assertIn("原神", root_cause)
        self.assertIn("洛克王国", root_cause)


if __name__ == "__main__":
    unittest.main()
