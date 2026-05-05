import unittest

from data_processor.platform_normalizer import (
    infer_platform_from_url,
    normalize_platform_name,
    normalize_platform_records,
)


class TestPlatformNormalizer(unittest.TestCase):
    def test_alias_normalization(self) -> None:
        self.assertEqual(normalize_platform_name("B站"), "bilibili")
        self.assertEqual(normalize_platform_name("抖音"), "douyin")
        self.assertEqual(normalize_platform_name("小红书"), "xhs")
        self.assertEqual(normalize_platform_name(""), "unknown")

    def test_url_inference(self) -> None:
        self.assertEqual(
            infer_platform_from_url("https://www.bilibili.com/video/BV1xx"),
            "bilibili",
        )
        self.assertEqual(
            infer_platform_from_url("https://www.xiaohongshu.com/explore/123"),
            "xhs",
        )
        self.assertIsNone(infer_platform_from_url("not-a-url"))

    def test_normalize_records(self) -> None:
        rows = [
            {"id": "1", "platform": "B站", "url": "https://www.bilibili.com/video/1"},
            {"id": "2", "platform": "", "url": "https://weibo.com/u/123"},
        ]
        normalized = normalize_platform_records(rows)
        self.assertEqual(normalized[0]["platform"], "bilibili")
        self.assertEqual(normalized[1]["platform"], "weibo")
        self.assertEqual(normalized[0]["platform_raw"], "B站")


if __name__ == "__main__":
    unittest.main()

