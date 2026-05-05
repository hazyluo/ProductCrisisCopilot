from pathlib import Path
import shutil
import unittest

from crisis_insight_engine.dual_source_pipeline import merge_sources, run_dual_source_pipeline


class TestDualSourcePipeline(unittest.TestCase):
    def test_merge_sources_uses_weibo_volume_and_taptap_depth(self) -> None:
        weibo = {
            "技术优化": {
                "count": 23,
                "intensity": {"危机信号": 3, "愤怒": 12, "抱怨": 8},
                "trend": "2026-04-25激增",
            }
        }
        taptap = {
            "性能与稳定性": {
                "count": 2,
                "quotes": ["闪退卡顿太严重"],
                "root_cause": "中低端机型优化不足",
                "player_solution": "先修闪退和卡顿",
            },
            "装备无保底": {
                "count": 1,
                "quotes": ["装备刷不到"],
                "root_cause": "掉落缺少确定性",
                "player_solution": "增加保底",
            },
        }

        merged = merge_sources(weibo, taptap)

        self.assertEqual(merged["技术优化"]["weibo_count"], 23)
        self.assertEqual(merged["技术优化"]["taptap_count"], 2)
        self.assertEqual(merged["技术优化"]["root_cause"], "中低端机型优化不足")
        self.assertEqual(merged["装备无保底"]["weibo_count"], 0)
        self.assertEqual(merged["装备无保底"]["note"], "深度玩家发现，微博尚未发酵")

    def test_run_dual_source_pipeline_outputs_report(self) -> None:
        tmp_dir = Path("tests/.tmp_dual_source_pipeline")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            records = [
                {
                    "id": "w1",
                    "platform": "weibo",
                    "content": "王者荣耀世界闪退卡顿太垃圾了，已经卸载",
                    "publish_time": "2026-04-25T10:00:00",
                },
                {
                    "id": "w2",
                    "platform": "weibo",
                    "content": "没有自动寻路，跑图很烦，体验差",
                    "publish_time": "2026-04-25T11:00:00",
                },
                {
                    "id": "t1",
                    "platform": "taptap",
                    "rating": 1,
                    "content": "优化很差，闪退卡顿。跑图也累，没有自动寻路。",
                },
            ]

            result = run_dual_source_pipeline(
                records,
                product_name="王者荣耀世界",
                llm_client=None,
                report_output=tmp_dir / "pipeline_report.md",
                assignments_output=tmp_dir / "topic_assignments.csv",
                merged_output=tmp_dir / "merged_sources.json",
            )

            self.assertTrue((tmp_dir / "pipeline_report.md").exists())
            self.assertTrue((tmp_dir / "topic_assignments.csv").exists())
            self.assertTrue((tmp_dir / "merged_sources.json").exists())
            self.assertIn("双源负面反馈报告", result["report_text"])
            self.assertIn("不使用LLM合并topic", result["report_text"])
            self.assertGreaterEqual(len(result["merged"]), 1)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    unittest.main()
