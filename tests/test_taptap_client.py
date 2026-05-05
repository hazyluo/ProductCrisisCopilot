import unittest

from plugins.taptap.client import _extract_review_comments_from_json, _extract_review_detail_from_json, _extract_reviews_from_html


class TestTapTapClient(unittest.TestCase):
    def test_extract_reviews_from_html_visible_text(self) -> None:
        html = """
        <html><body>
        <nav>TapTap 下载 隐私政策</nav>
        <section>
          <div>全部评价</div>
          <p>跑图太累了，没有自动寻路，任务来回走真的很烦。</p>
          <span>2026/2/26</span>
          <span>来自 Android 设备</span>
          <p>boss难度很奇怪，前期打不过，体验很劝退。</p>
        </section>
        <footer>
          <p>沪 ICP 备 16012525 号</p>
          <p>增值电信业务经营许可证：沪 B2-20170322 B1-20204119</p>
          <p>内容安全算法 网信算备 310115202300012 号</p>
          <p>易玩（上海）网络科技有限公司</p>
          <p>公司地址：上海市静安区灵石路 695 号 25 幢 1301 室</p>
          <p>投诉举报邮箱：kefu@taptap.com</p>
        </footer>
        <script>window.__DATA__ = {"content":"这不是可见评价"}</script>
        </body></html>
        """

        reviews = _extract_reviews_from_html(
            html,
            app_id="234567",
            source_url="https://www.taptap.cn/app/234567/review",
        )

        self.assertEqual(len(reviews), 2)
        self.assertEqual(reviews[0].platform, "taptap")
        self.assertIn("自动寻路", reviews[0].content)
        self.assertIn("boss", reviews[1].content)

    def test_extract_review_comments_from_api_json(self) -> None:
        payload = {
            "data": {
                "list": [
                    {
                        "id": 35561057,
                        "contents": {"text": "怪好难打，一堆操作手忙脚乱", "raw_text": "怪好难打，一堆操作手忙脚乱"},
                        "ups": 8,
                        "created_time": 1777515238,
                        "is_official": False,
                        "author": {"name": "User328610880"},
                    },
                    {
                        "id": 35561099,
                        "contents": {"text": "官方回复", "raw_text": "官方回复"},
                        "is_official": True,
                    },
                ]
            }
        }

        comments = _extract_review_comments_from_json(
            payload,
            review_id="48540339",
            source_url="https://www.taptap.cn/webapiv2/review-comment/v1/by-review?review_id=48540339",
        )

        self.assertEqual(len(comments), 1)
        self.assertEqual(comments[0].id, "35561057")
        self.assertEqual(comments[0].platform_content_id, "48540339")
        self.assertEqual(comments[0].likes, 8)
        self.assertEqual(comments[0].author_nickname, "User328610880")
        self.assertIsNone(comments[0].rating)

    def test_extract_review_detail_from_api_json(self) -> None:
        payload = {
            "data": {
                "moment": {
                    "created_time": 1776344208,
                    "author": {"user": {"name": "User419938244"}},
                    "review": {
                        "id": 48375515,
                        "score": 1,
                        "contents": {"text": "HTML<br />正文", "raw_text": "真实评价正文"},
                        "stat": {"ups": 372, "comments": 113},
                    },
                },
                "app": {"id": 744415, "title": "王者荣耀世界"},
            }
        }

        comment = _extract_review_detail_from_json(
            payload,
            review_id="48375515",
            source_url="https://www.taptap.cn/webapiv2/review/v2/detail?id=48375515",
        )

        self.assertIsNotNone(comment)
        assert comment is not None
        self.assertEqual(comment.id, "48375515")
        self.assertEqual(comment.platform_content_id, "744415")
        self.assertEqual(comment.content, "真实评价正文")
        self.assertEqual(comment.rating, 1)
        self.assertEqual(comment.likes, 372)
        self.assertEqual(comment.comment_count, 113)
        self.assertEqual(comment.author_nickname, "User419938244")


if __name__ == "__main__":
    unittest.main()
