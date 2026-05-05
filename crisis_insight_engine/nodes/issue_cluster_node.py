from __future__ import annotations

from typing import Any, Mapping, Sequence

from crisis_insight_engine.tools.topic_cluster import classify_issue_records


def run_issue_cluster_node(
    records: Sequence[Mapping[str, Any]],
    *,
    llm_client: Any | None = None,
    rule_conf_threshold: float = 0.8,
    llm_batch_size: int = 20,
) -> list[dict[str, Any]]:
    """
    输入评论记录列表，输出结构化问题分类字段：
    comment_id,text_clean,sentiment,primary_issue,secondary_issues,matched_keywords,issue_confidence
    """
    return classify_issue_records(
        records,
        llm_client=llm_client,
        rule_conf_threshold=rule_conf_threshold,
        llm_batch_size=llm_batch_size,
    )
