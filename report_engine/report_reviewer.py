from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import re
from typing import Any, Mapping, Sequence


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


@dataclass(slots=True)
class ReviewFinding:
    level: str  # info / warning / error
    message: str
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def review_report_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    findings: list[ReviewFinding] = []

    issues = metrics.get("issues", [])
    if not isinstance(issues, Sequence):
        issues = []
    reps = metrics.get("representative_comments", [])
    if not isinstance(reps, Sequence):
        reps = []
    low_freq_high_risk = metrics.get("low_freq_high_risk_topics", [])
    if not isinstance(low_freq_high_risk, Sequence):
        low_freq_high_risk = []

    # 1) Evidence support: each issue should have representative sample.
    for row in issues:
        if not isinstance(row, Mapping):
            continue
        issue_type = _safe_str(row.get("issue_type"))
        rep_ids = row.get("representative_comment_ids", [])
        if issue_type and (not isinstance(rep_ids, Sequence) or len(list(rep_ids)) == 0):
            findings.append(
                ReviewFinding(
                    level="warning",
                    message=f"问题类型 {issue_type} 缺少代表性样本",
                    suggestion="补充 1-2 条代表评论，避免结论失去证据支撑",
                )
            )

    # 2) Low-frequency high-risk should not be omitted.
    if not low_freq_high_risk:
        findings.append(
            ReviewFinding(
                level="info",
                message="未检测到低频高危问题提示",
                suggestion="建议检查 topic 风险排序，避免遗漏低频但高风险问题",
            )
        )

    # 3) Over-generalization / uncertainty control.
    risk = metrics.get("risk_scoring", {})
    confidence_note = _safe_str(risk.get("confidence_note")) if isinstance(risk, Mapping) else ""
    sample_size = 0
    meta = metrics.get("meta", {})
    if isinstance(meta, Mapping):
        sample_size = int(float(meta.get("sample_size", 0) or 0))
    if sample_size < 20 and "样本量较小" not in confidence_note:
        findings.append(
            ReviewFinding(
                level="warning",
                message="样本量较小但未明确置信度风险",
                suggestion="在风险结论中加入“样本量较小，评分波动可能较大”",
            )
        )

    # 4) Duplicate topic check.
    topic_names: list[str] = []
    topic_ranking = metrics.get("topic_risk_ranking", [])
    if isinstance(topic_ranking, Sequence):
        for row in topic_ranking:
            if isinstance(row, Mapping):
                name = _safe_str(row.get("topic"))
                if name:
                    topic_names.append(name)
    if len(topic_names) != len(set(topic_names)):
        findings.append(
            ReviewFinding(
                level="error",
                message="发现重复 topic，可能导致风险排序失真",
                suggestion="合并重复 topic 并重新计算 topic_risk_score",
            )
        )

    review_status = "pass"
    if any(x.level == "error" for x in findings):
        review_status = "needs_fix"
    elif any(x.level == "warning" for x in findings):
        review_status = "needs_attention"

    return {
        "status": review_status,
        "findings": [x.to_dict() for x in findings],
        "checked_items": [
            "结论是否有样本支撑",
            "低频高危是否遗漏",
            "样本量与置信度声明",
            "topic 是否重复",
        ],
    }


LLM_REPORT_REVIEW_SYSTEM_PROMPT = """
你是一名严格的产品负面舆情报告质检员和修订编辑。

你的任务是在报告生成后检查最终报告文本，并在必要时直接给出修订后的完整报告。

重点检查：
1. 所有核心结论是否有数据、topic、关键词或代表评论支撑。
2. 是否遗漏高风险 topic、低频高危问题或明显的“其他问题”异常。
3. 是否把非产品主体、人身攻击、赛事/饭圈内容误写成产品反馈。
4. 是否存在 topic 重复、问题类型混乱、占比分母不清。
5. 是否存在编造数据、过度推断、空泛建议。
6. 行动建议是否可执行，是否包含负责团队、优先级、预期效果。
7. 根因是否空洞：如果只是“用户体验不好”“产品设计不佳”“需要优化”，必须判为 warning/error 并改成更具体的产品/设计/运营/技术原因。遇到“自动寻路/手动跑图”应改为手游玩家低摩擦任务习惯与开放世界手动移动成本冲突；遇到“原神/洛克王国/竞品/不如”应改为同类产品对比下内容完成度、差异化或上线节奏不足形成对比劣势。
8. 建议是否具体：如果建议没有明确动作、对象或验证方式，必须改写为可执行动作。
9. 内容是否逻辑自洽：检查总量、负面量、占比、topic占比、趋势描述是否互相矛盾。
10. 是否符合三段式报告结构：整体数据概况、核心问题排序、与往期相比。

修订要求：
- 不得编造输入中没有的数据。
- 没有证据的判断要降级措辞，并标注“建议人工复核”。
- 如果报告已经合格，可以保持原文不变。
- 如果需要修订，必须返回完整修订后报告，而不是只返回修改建议。

只输出 JSON，不要输出 Markdown 包裹符：
{
  "status": "pass|revised|needs_human_review",
  "score": 0-100,
  "findings": [
    {"level": "info|warning|error", "message": "...", "fix": "..."}
  ],
  "revised_report": "完整报告文本；如果无需修订则返回原报告文本"
}
""".strip()


def _invoke_llm(client: Any, *, system: str, user: str) -> str:
    if client is None:
        raise RuntimeError("llm client is not configured")
    if hasattr(client, "chat"):
        chat = getattr(client, "chat")
        try:
            return str(chat(system=system, user=user))
        except TypeError:
            return str(chat(f"{system}\n\n{user}"))
    if callable(client):
        return str(client(system_prompt=system, user_prompt=user))
    raise TypeError("Unsupported llm client")


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    text = _safe_str(raw)
    if not text:
        return None
    match = re.search(r"\{[\s\S]*\}", text)
    candidate = match.group(0) if match else text
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _compact_metrics_for_review(metrics: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "meta",
        "data_quality",
        "kpis",
        "issues",
        "topic_risk_ranking",
        "topic_intensity_distribution",
        "topic_spread_distribution",
        "topic_representative_comments",
        "low_freq_high_risk_topics",
        "keywords",
        "representative_comments",
        "risk_scoring",
        "review",
    )
    compact: dict[str, Any] = {}
    for key in keys:
        value = metrics.get(key)
        if value is not None:
            compact[key] = value
    return compact


def review_and_revise_report_text(
    *,
    report_text: str,
    metrics: Mapping[str, Any],
    output_format: str,
    llm_client: Any | None,
) -> tuple[str, dict[str, Any], bool]:
    """
    LLM post-render review. Returns (possibly revised report, review result, success).
    """
    if llm_client is None:
        return (
            report_text,
            {
                "status": "skipped",
                "score": None,
                "findings": [],
                "error": "llm client is not configured",
            },
            False,
        )

    user_prompt = (
        f"output_format={_safe_str(output_format) or 'markdown'}\n\n"
        "结构化数据摘要：\n"
        f"{json.dumps(_compact_metrics_for_review(metrics), ensure_ascii=False, default=str)[:12000]}\n\n"
        "待审查报告全文：\n"
        f"{report_text[:24000]}"
    )

    try:
        raw = _invoke_llm(llm_client, system=LLM_REPORT_REVIEW_SYSTEM_PROMPT, user=user_prompt)
        parsed = _parse_json_object(raw)
        if parsed is None:
            return (
                report_text,
                {
                    "status": "parse_failed",
                    "score": None,
                    "findings": [
                        {
                            "level": "warning",
                            "message": "LLM报告审查结果不是合法JSON",
                            "fix": "保留原报告，建议人工复核",
                        }
                    ],
                    "raw": raw[:1000],
                },
                False,
            )

        revised = _safe_str(parsed.get("revised_report"))
        if not revised:
            revised = report_text
        parsed["used_revised_report"] = revised != report_text
        return revised, parsed, True
    except Exception as exc:
        return (
            report_text,
            {
                "status": "error",
                "score": None,
                "findings": [
                    {
                        "level": "warning",
                        "message": "LLM报告审查调用失败",
                        "fix": "保留原报告，建议人工复核",
                    }
                ],
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
            False,
        )


__all__ = [
    "ReviewFinding",
    "review_report_metrics",
    "review_and_revise_report_text",
]
