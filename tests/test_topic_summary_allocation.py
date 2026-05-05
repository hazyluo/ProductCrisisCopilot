import unittest

from app import _allocate_topic_summary_counts


class TestTopicSummaryAllocation(unittest.TestCase):
    def test_allocation_respects_total_and_per_topic_bounds(self) -> None:
        groups = {
            "topic_a": [{} for _ in range(100)],
            "topic_b": [{} for _ in range(40)],
            "topic_c": [{} for _ in range(12)],
            "topic_d": [{} for _ in range(3)],
        }

        allocation = _allocate_topic_summary_counts(groups, max_total=30, min_per_topic=2, max_per_topic=10)

        self.assertLessEqual(sum(allocation.values()), 30)
        self.assertEqual(set(allocation), set(groups))
        for topic, count in allocation.items():
            self.assertGreaterEqual(count, 2)
            self.assertLessEqual(count, 10)
            self.assertLessEqual(count, len(groups[topic]))

    def test_allocation_does_not_fabricate_rows_for_small_topics(self) -> None:
        groups = {
            "single": [{}],
            "normal": [{} for _ in range(8)],
        }

        allocation = _allocate_topic_summary_counts(groups, max_total=30, min_per_topic=2, max_per_topic=10)

        self.assertEqual(allocation["single"], 1)
        self.assertGreaterEqual(allocation["normal"], 2)

    def test_allocation_omits_tail_topics_when_minimum_budget_is_impossible(self) -> None:
        groups = {f"topic_{i:02d}": [{} for _ in range(5)] for i in range(20)}

        allocation = _allocate_topic_summary_counts(groups, max_total=30, min_per_topic=2, max_per_topic=10)

        self.assertEqual(sum(allocation.values()), 30)
        self.assertEqual(len(allocation), 15)
        self.assertTrue(all(count == 2 for count in allocation.values()))


if __name__ == "__main__":
    unittest.main()
