from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Sequence

from crisis_insight_engine.tools.risk_scorer import risk_scorer


def run_risk_score_node(
    issue_records_or_aggregate: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    negative_ratio: float | None = None,
) -> dict[str, Any]:
    """
    计算风险评分并返回结构化结果。

    Args:
        issue_records_or_aggregate:
            - issue 分类后的记录列表，或
            - aggregate_node 输出字典
        negative_ratio: 可选，外部显式覆盖负面占比
    """
    result = risk_scorer.score(issue_records_or_aggregate, negative_ratio=negative_ratio)
    return asdict(result)
