from __future__ import annotations

from dataclasses import dataclass
import json
import re
import sys
from typing import Any, Mapping, Sequence

from .cleaner import chinese_char_ratio, is_dg_service_text, is_empty_like_text, is_spam_text

SPAM_PATTERNS: tuple[str, ...] = (
    "加我微信",
    "点击链接",
    "私信领取",
    "扫码关注",
    "进群",
    "代练",
    "陪玩",
    "招募",
    "返利",
    "推广",
    "抽奖",
)

PERSON_TARGET_HINTS: tuple[str, ...] = (
    "楼主",
    "博主",
    "up主",
    "UP主",
    "主播",
    "作者",
    "主持人",
    "粉丝",
)

WEAK_SIGNAL_PATTERNS: tuple[str, ...] = (
    "我也是",
    "同感",
    "同意",
    "确实",
    "顶",
    "666",
    "哈哈哈",
    "笑死",
    "支持",
)

OFFTOPIC_HINTS: tuple[str, ...] = (
    "应援",
    "超话",
    "饭圈",
    "夺冠",
    "比赛",
    "赛事",
    "明星",
)

ESPORTS_CONTEXT_HINTS: tuple[str, ...] = (
    "战队",
    "俱乐部",
    "队伍",
)

SUGGESTION_HINTS: tuple[str, ...] = (
    "建议",
    "希望",
    "优化",
    "改进",
)


SOCIAL_REQUEST_HINTS: tuple[str, ...] = (
    "求组队",
    "组队",
    "求带",
    "带过",
    "代练",
    "代打",
    "陪玩",
    "交易",
    "蹲队伍",
    "招募",
)

POST_CLEANING_SYSTEM_PROMPT = """
你是游戏产品舆情清洗判定器。
只返回JSON，不要解释。

输出字段：
- category: product_feedback | emotion_vent | social_request | noise
- target: product | person | event | unclear
- feedback_type: complaint | suggestion | bug | payment | praise | other
- sentiment: negative | neutral | positive
- confidence: 0~1

category说明：

product_feedback（保留，进topic分类）：
有明确针对游戏产品的具体反馈，包括但不限于：
- 技术问题：闪退/卡顿/崩溃/兼容性
- 游戏设计：难度/关卡/引导/剧情/玩法
- 付费体验：定价/氪金/活动奖励/性价比
- 功能缺失：自动寻路/视角/按键/设置
- 整体评价：游戏质量/内容/世界观
注意：有情绪但同时有具体问题的，仍然归product_feedback
例："这关卡设计气死我了，boss根本打不过" → product_feedback

emotion_vent（保留，只计数，不进topic）：
只有情绪表达，没有任何具体产品问题描述
例："气死我了气死我了" / "玩晕了" / "我不行了"
例："这游戏让我ptsd" / "服了服了"

social_request（保留，只计数，不进topic）：
代肝/求组队/求带/交易/招募相关
例："求组队过关卡" / "有没有人帮忙代打"
例："蹲队伍" / "需要有人带" / "接代练"

noise（过滤，不保留）：
与游戏产品完全无关的内容：
- 职业赛事/战队相关讨论
- 明星/艺人粉丝应援内容
- 内容过于模糊无法判断
- 纯打卡/风景分享/日常记录
例："职业联赛今天比赛结果" / "偶像代言活动"
例："打卡第X天" / "游戏风景好美"
""".strip()

COMMENT_CLEANING_SYSTEM_PROMPT = """
你是游戏产品舆情评论清洗判定器。
只返回JSON，不要解释。

输出字段：
- category: product_feedback | emotion_vent | social_request | echo | noise
- target: product | person | event | unclear
- feedback_type: complaint | suggestion | bug | payment | praise | other
- sentiment: negative | neutral | positive
- confidence: 0~1

category说明：

product_feedback（保留，进topic分类）：
有明确针对游戏产品的具体反馈
例："这个关卡boss设计完全打不过"
例："充值之后皮肤没到账"
例："建议加一个自动寻路功能"

emotion_vent（保留，只计数）：
只有情绪，没有具体产品问题
例："无语了" / "服了" / "离谱"

social_request（保留，只计数）：
求组队/代练/交易相关
例："有没有人一起打" / "求带过这关"

echo（保留，作为共鸣信号）：
附和父帖，无独立观点
例："我也是" / "确实" / "同感" / "+1"
注意：需结合父帖判断
- 父帖是产品负面反馈 + echo → 计入父帖的共鸣数
- 父帖是赛事/明星内容 + echo → noise

noise（过滤）：
赛事/明星/完全无关内容
例："今天职业赛谁赢了" / "偶像太可爱了"

target判断辅助规则：
- 含"楼主/博主/up主/作者" → 优先判断target=person
- 父帖是赛事内容 → 评论大概率是event
- 有具体游戏功能/场景描述 → target=product
""".strip()


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _debug_print(message: str) -> None:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    safe_message = str(message).encode(encoding, errors="replace").decode(encoding, errors="replace")
    print(safe_message)


def _normalize_text(text: Any) -> str:
    return re.sub(r"\s+", "", _safe_str(text))


def _contains_any(text: str, words: Sequence[str]) -> bool:
    return any(w and w in text for w in words)


def _hit_count(text: str, words: Sequence[str]) -> int:
    return sum(1 for w in words if w and w in text)


def _is_offtopic_event_or_fandom(
    text: str,
    *,
    product_keywords: Sequence[str],
    issue_keywords: Sequence[str],
) -> bool:
    if _contains_any(text, product_keywords) or _contains_any(text, issue_keywords):
        return False
    if _contains_any(text, OFFTOPIC_HINTS):
        return True
    return _hit_count(text, ESPORTS_CONTEXT_HINTS) >= 2


def _is_symbol_only(text: str) -> bool:
    if not text:
        return True
    remaining = re.sub(r"[\u4e00-\u9fffA-Za-z0-9]+", "", text)
    return len(remaining) == len(text)


def _is_low_info(text: str, *, issue_keywords: Sequence[str], product_keywords: Sequence[str], min_len: int) -> bool:
    if text in WEAK_SIGNAL_PATTERNS:
        return True
    if len(text) >= min_len:
        return False
    return (not _contains_any(text, issue_keywords)) and (not _contains_any(text, product_keywords))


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
    raise TypeError("unsupported llm client")


def _parse_llm_json(raw: str) -> dict[str, Any] | None:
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


@dataclass(slots=True)
class LLMJudgeResult:
    is_real_player_feedback: bool
    category: str
    target: str
    feedback_type: str
    sentiment: str
    confidence: float
    raw: str = ""
    fallback_used: bool = False


def _fallback_post_judge(text: str, *, product_keywords: Sequence[str], issue_keywords: Sequence[str]) -> LLMJudgeResult:
    target = "unknown"
    feedback_type = "noise"
    sentiment = "neutral"
    is_feedback = False

    if _contains_any(text, issue_keywords):
        target = "product"
        feedback_type = "complaint"
        sentiment = "negative"
        is_feedback = True
    elif _contains_any(text, SUGGESTION_HINTS):
        target = "product" if _contains_any(text, product_keywords) else "unknown"
        feedback_type = "suggestion"
        sentiment = "neutral"
        is_feedback = target == "product"
    elif _contains_any(text, product_keywords):
        target = "product"
        feedback_type = "other"
        sentiment = "neutral"
        is_feedback = True
    elif _contains_any(text, PERSON_TARGET_HINTS):
        target = "person"
        feedback_type = "noise"

    return LLMJudgeResult(
        is_real_player_feedback=is_feedback,
        category="product_feedback" if is_feedback else "noise",
        target=target,
        feedback_type=feedback_type,
        sentiment=sentiment,
        confidence=0.62 if is_feedback else 0.45,
        raw="fallback",
        fallback_used=True,
    )


def judge_post_by_llm(
    text: str,
    *,
    product_keywords: Sequence[str],
    issue_keywords: Sequence[str],
    llm_client: Any | None,
) -> LLMJudgeResult:
    normalized = _normalize_text(text)
    if llm_client is None:
        return _fallback_post_judge(
            normalized,
            product_keywords=product_keywords,
            issue_keywords=issue_keywords,
        )

    system = (
        "你是舆情清洗判定器。"
        "只返回 JSON，不要解释。"
        "字段: is_real_player_feedback(bool), target(product|person|unknown), "
        "feedback_type(complaint|suggestion|bug|payment|account|praise|noise|other), "
        "sentiment(negative|neutral|positive), confidence(0~1)"
    )
    user = (
        f"product_keywords={json.dumps(list(product_keywords), ensure_ascii=False)}\n"
        f"issue_keywords={json.dumps(list(issue_keywords), ensure_ascii=False)}\n"
        f"text={normalized}"
    )
    try:
        raw = _invoke_llm(llm_client, system=POST_CLEANING_SYSTEM_PROMPT, user=user)
        parsed = _parse_llm_json(raw)
        if not parsed:
            raise ValueError("invalid json")
        category = _safe_str(parsed.get("category"))
        is_feedback = category == "product_feedback"
        if not category:
            is_feedback = bool(parsed.get("is_real_player_feedback", False))
            category = "product_feedback" if is_feedback else "noise"
        return LLMJudgeResult(
            is_real_player_feedback=is_feedback,
            category=category,
            target=_safe_str(parsed.get("target", "unclear")) or "unclear",
            feedback_type=_safe_str(parsed.get("feedback_type", "other")) or "other",
            sentiment=_safe_str(parsed.get("sentiment", "neutral")) or "neutral",
            confidence=max(0.0, min(1.0, float(parsed.get("confidence", 0.5) or 0.5))),
            raw=raw,
            fallback_used=False,
        )
    except Exception:
        return _fallback_post_judge(
            normalized,
            product_keywords=product_keywords,
            issue_keywords=issue_keywords,
        )


def judge_comment_target_by_llm(
    text: str,
    *,
    product_keywords: Sequence[str],
    parent_content: str = "",
    llm_client: Any | None,
) -> LLMJudgeResult:
    normalized = _normalize_text(text)
    if llm_client is None:
        target = "product" if _contains_any(normalized, product_keywords) else "unknown"
        return LLMJudgeResult(
            is_real_player_feedback=(target == "product"),
            category="product_feedback" if target == "product" else "noise",
            target=target,
            feedback_type="other",
            sentiment="neutral",
            confidence=0.5,
            raw="fallback",
            fallback_used=True,
        )

    system = (
        "你是评论对象判定器。"
        "只返回 JSON，不要解释。"
        "字段: target(product|person|unknown), is_real_player_feedback(bool), "
        "feedback_type(other|complaint|suggestion), sentiment(negative|neutral|positive), confidence(0~1)"
    )
    user = (
        f"product_keywords={json.dumps(list(product_keywords), ensure_ascii=False)}\n"
        f"parent_post={_safe_str(parent_content)}\n"
        f"text={normalized}"
    )
    try:
        raw = _invoke_llm(llm_client, system=COMMENT_CLEANING_SYSTEM_PROMPT, user=user)
        parsed = _parse_llm_json(raw)
        if not parsed:
            raise ValueError("invalid json")
        category = _safe_str(parsed.get("category"))
        is_feedback = category == "product_feedback"
        if not category:
            is_feedback = bool(parsed.get("is_real_player_feedback", False))
            category = "product_feedback" if is_feedback else "noise"
        return LLMJudgeResult(
            is_real_player_feedback=is_feedback,
            category=category,
            target=_safe_str(parsed.get("target", "unclear")) or "unclear",
            feedback_type=_safe_str(parsed.get("feedback_type", "other")) or "other",
            sentiment=_safe_str(parsed.get("sentiment", "neutral")) or "neutral",
            confidence=max(0.0, min(1.0, float(parsed.get("confidence", 0.5) or 0.5))),
            raw=raw,
            fallback_used=False,
        )
    except Exception:
        target = "product" if _contains_any(normalized, product_keywords) else "unknown"
        return LLMJudgeResult(
            is_real_player_feedback=(target == "product"),
            category="product_feedback" if target == "product" else "noise",
            target=target,
            feedback_type="other",
            sentiment="neutral",
            confidence=0.5,
            raw="fallback",
            fallback_used=True,
        )


def _post_clean_decision_from_judge(judge: LLMJudgeResult) -> tuple[str, str, str]:
    category = _safe_str(judge.category)
    if category == "product_feedback" and judge.target == "product":
        return ("A", "keep", "llm_product_feedback")
    if category in {"emotion_vent", "social_request"}:
        return ("B", "aggregate_only", f"llm_{category}")
    if judge.target == "person":
        return ("C", "drop", "llm_target_person")
    if judge.target == "event":
        return ("D", "drop", "llm_target_event")
    return ("D", "drop", f"llm_{category or 'noise'}")


def _comment_clean_decision_from_judge(judge: LLMJudgeResult) -> tuple[str, str, str]:
    category = _safe_str(judge.category)
    if category == "product_feedback" and judge.target == "product":
        return ("A", "keep", "llm_product_feedback")
    if category in {"emotion_vent", "social_request", "echo"}:
        return ("B", "aggregate_only", f"llm_{category}")
    if judge.target == "person":
        return ("C", "drop", "llm_target_person")
    if judge.target == "event":
        return ("D", "drop", "llm_target_event")
    return ("D", "drop", f"llm_{category or 'noise'}")


def _build_parent_map(
    posts: Sequence[Mapping[str, Any]],
    *,
    id_keys: Sequence[str] = ("note_id", "video_id", "aweme_id", "content_id", "id", "platform_content_id"),
) -> dict[str, Mapping[str, Any]]:
    parent_map: dict[str, Mapping[str, Any]] = {}
    for row in posts:
        for key in id_keys:
            value = _safe_str(row.get(key))
            if value:
                parent_map[value] = row
    return parent_map


def clean_posts_hierarchical(
    posts: Sequence[Mapping[str, Any]],
    *,
    product_keywords: Sequence[str],
    issue_keywords: Sequence[str],
    llm_client: Any | None = None,
    min_len: int = 8,
) -> dict[str, Any]:
    cleaned: list[dict[str, Any]] = []
    stats = {
        "input_total": len(posts),
        "A_keep": 0,
        "B_aggregate": 0,
        "C_drop": 0,
        "D_drop": 0,
        "dg_service_filtered": 0,
        "llm_calls": 0,
        "llm_fallback": 0,
    }

    for row in posts:
        item = dict(row)
        text = _normalize_text(item.get("content", item.get("text", item.get("text_clean", ""))))

        if is_empty_like_text(text):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "empty"})
            stats["D_drop"] += 1
            cleaned.append(item)
            continue
        if is_dg_service_text(text):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "dg_service"})
            stats["D_drop"] += 1
            stats["dg_service_filtered"] += 1
            cleaned.append(item)
            continue
        if _contains_any(text, SOCIAL_REQUEST_HINTS):
            item.update({"clean_class": "B", "clean_action": "aggregate_only", "clean_reason": "rule_social_request"})
            stats["B_aggregate"] += 1
            cleaned.append(item)
            continue
        if is_spam_text(text, spam_patterns=SPAM_PATTERNS):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "spam_or_traffic"})
            stats["D_drop"] += 1
            cleaned.append(item)
            continue
        if chinese_char_ratio(text) < 0.15 or _is_symbol_only(text):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "no_chinese_or_symbol_only"})
            stats["D_drop"] += 1
            cleaned.append(item)
            continue
        if _is_offtopic_event_or_fandom(
            text,
            product_keywords=product_keywords,
            issue_keywords=issue_keywords,
        ):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "offtopic_event_or_fandom"})
            stats["D_drop"] += 1
            cleaned.append(item)
            continue
        if _is_low_info(text, issue_keywords=issue_keywords, product_keywords=product_keywords, min_len=min_len):
            item.update({"clean_class": "B", "clean_action": "aggregate_only", "clean_reason": "short_or_weak"})
            stats["B_aggregate"] += 1
            cleaned.append(item)
            continue

        # Cost control: deterministic fast path before LLM.
        if _contains_any(text, issue_keywords) and not _contains_any(text, PERSON_TARGET_HINTS):
            item.update({"clean_class": "A", "clean_action": "keep", "clean_reason": "rule_issue_hit"})
            stats["A_keep"] += 1
            cleaned.append(item)
            continue
        if _contains_any(text, product_keywords) and not _contains_any(text, PERSON_TARGET_HINTS):
            item.update({"clean_class": "A", "clean_action": "keep", "clean_reason": "rule_product_hit"})
            stats["A_keep"] += 1
            cleaned.append(item)
            continue

        stats["llm_calls"] += 1
        _debug_print(f"[LLM判断] text={text[:50]}")
        judge = judge_post_by_llm(
            text,
            product_keywords=product_keywords,
            issue_keywords=issue_keywords,
            llm_client=llm_client,
        )
        _debug_print(f"[LLM结果] target={judge.target}, is_feedback={judge.is_real_player_feedback}")
        if judge.fallback_used:
            stats["llm_fallback"] += 1

        clean_class, clean_action, clean_reason = _post_clean_decision_from_judge(judge)
        if clean_class == "A":
            stats["A_keep"] += 1
        elif clean_class == "B":
            stats["B_aggregate"] += 1
        elif clean_class == "C":
            stats["C_drop"] += 1
        else:
            stats["D_drop"] += 1

        item.update(
            {
                "clean_class": clean_class,
                "clean_action": clean_action,
                "clean_reason": clean_reason,
                "llm_category": judge.category,
                "llm_target": judge.target,
                "llm_feedback_type": judge.feedback_type,
                "llm_sentiment": judge.sentiment,
                "llm_confidence": judge.confidence,
                "llm_fallback": judge.fallback_used,
            }
        )
        cleaned.append(item)

    return {"records": cleaned, "stats": stats}


def clean_comments_hierarchical(
    comments: Sequence[Mapping[str, Any]],
    *,
    parent_posts: Sequence[Mapping[str, Any]] | None = None,
    product_keywords: Sequence[str],
    issue_keywords: Sequence[str],
    llm_client: Any | None = None,
    min_len: int = 8,
) -> dict[str, Any]:
    parent_map = _build_parent_map(parent_posts or [])
    cleaned: list[dict[str, Any]] = []
    stats = {
        "input_total": len(comments),
        "A_keep": 0,
        "B_aggregate": 0,
        "C_to_A": 0,
        "C_drop": 0,
        "D_drop": 0,
        "dg_service_filtered": 0,
        "llm_calls": 0,
        "llm_fallback": 0,
    }

    for row in comments:
        item = dict(row)
        text = _normalize_text(item.get("content", item.get("text", item.get("text_clean", ""))))

        parent_id = _safe_str(
            item.get("note_id")
            or item.get("video_id")
            or item.get("aweme_id")
            or item.get("content_id")
            or item.get("parent_post_id")
        )
        if parent_id and parent_id in parent_map:
            item["parent_post_id"] = parent_id
            item["parent_post_content"] = _safe_str(parent_map[parent_id].get("content", ""))[:120]

        if is_empty_like_text(text):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "empty"})
            stats["D_drop"] += 1
            cleaned.append(item)
            continue
        if is_dg_service_text(text):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "dg_service"})
            stats["D_drop"] += 1
            stats["dg_service_filtered"] += 1
            cleaned.append(item)
            continue
        if _contains_any(text, SOCIAL_REQUEST_HINTS):
            item.update({"clean_class": "B", "clean_action": "aggregate_only", "clean_reason": "rule_social_request"})
            stats["B_aggregate"] += 1
            cleaned.append(item)
            continue
        if is_spam_text(text, spam_patterns=SPAM_PATTERNS):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "spam_or_traffic"})
            stats["D_drop"] += 1
            cleaned.append(item)
            continue
        if chinese_char_ratio(text) < 0.15 or _is_symbol_only(text):
            item.update({"clean_class": "D", "clean_action": "drop", "clean_reason": "no_chinese_or_symbol_only"})
            stats["D_drop"] += 1
            cleaned.append(item)
            continue
        if _is_low_info(text, issue_keywords=issue_keywords, product_keywords=product_keywords, min_len=min_len):
            item.update({"clean_class": "B", "clean_action": "aggregate_only", "clean_reason": "weak_or_echo"})
            stats["B_aggregate"] += 1
            cleaned.append(item)
            continue

        c_like = _contains_any(text, PERSON_TARGET_HINTS) and not _contains_any(text, product_keywords)
        if c_like:
            stats["llm_calls"] += 1
            judge = judge_comment_target_by_llm(
                text,
                product_keywords=product_keywords,
                parent_content=_safe_str(item.get("parent_post_content")),
                llm_client=llm_client,
            )
            if judge.fallback_used:
                stats["llm_fallback"] += 1

            clean_class, clean_action, clean_reason = _comment_clean_decision_from_judge(judge)
            if clean_class == "A":
                item.update(
                    {
                        "clean_class": clean_class,
                        "clean_action": clean_action,
                        "clean_reason": clean_reason,
                        "llm_category": judge.category,
                        "llm_target": judge.target,
                        "llm_feedback_type": judge.feedback_type,
                        "llm_sentiment": judge.sentiment,
                        "llm_confidence": judge.confidence,
                    }
                )
                stats["C_to_A"] += 1
                stats["A_keep"] += 1
                cleaned.append(item)
                continue

            if clean_class == "B":
                item.update(
                    {
                        "clean_class": clean_class,
                        "clean_action": clean_action,
                        "clean_reason": clean_reason,
                        "llm_category": judge.category,
                        "llm_target": judge.target,
                        "llm_feedback_type": judge.feedback_type,
                        "llm_sentiment": judge.sentiment,
                        "llm_confidence": judge.confidence,
                    }
                )
                stats["B_aggregate"] += 1
                cleaned.append(item)
                continue

            if judge.target == "person":
                stats["llm_calls"] += 1
                _debug_print(f"[LLM判断] text={text[:50]}")
                content_judge = judge_post_by_llm(
                    text,
                    product_keywords=product_keywords,
                    issue_keywords=issue_keywords,
                    llm_client=llm_client,
                )
                _debug_print(
                    f"[LLM结果] target={content_judge.target}, "
                    f"is_feedback={content_judge.is_real_player_feedback}"
                )
                if content_judge.fallback_used:
                    stats["llm_fallback"] += 1
                content_clean_class, content_clean_action, content_clean_reason = _comment_clean_decision_from_judge(
                    content_judge
                )
                if content_clean_class == "A":
                    item.update(
                        {
                            "clean_class": "A",
                            "clean_action": "keep",
                            "clean_reason": content_clean_reason,
                            "llm_category": content_judge.category,
                            "llm_target": "product",
                            "llm_feedback_type": content_judge.feedback_type,
                            "llm_sentiment": content_judge.sentiment,
                            "llm_confidence": content_judge.confidence,
                        }
                    )
                    stats["C_to_A"] += 1
                    stats["A_keep"] += 1
                    cleaned.append(item)
                    continue

                if content_clean_class == "B":
                    item.update(
                        {
                            "clean_class": "B",
                            "clean_action": "aggregate_only",
                            "clean_reason": content_clean_reason,
                            "llm_category": content_judge.category,
                            "llm_target": content_judge.target,
                            "llm_feedback_type": content_judge.feedback_type,
                            "llm_sentiment": content_judge.sentiment,
                            "llm_confidence": content_judge.confidence,
                        }
                    )
                    stats["B_aggregate"] += 1
                    cleaned.append(item)
                    continue

                item.update(
                    {
                        "clean_class": "C",
                        "clean_action": "drop",
                        "clean_reason": "C_target_person_not_product_feedback",
                        "llm_target": "person",
                        "llm_confidence": content_judge.confidence,
                    }
                )
                stats["C_drop"] += 1
                cleaned.append(item)
                continue

            item.update(
                {
                    "clean_class": "C",
                    "clean_action": "drop",
                    "clean_reason": "C_target_unknown",
                    "llm_target": judge.target,
                    "llm_confidence": judge.confidence,
                }
            )
            stats["C_drop"] += 1
            cleaned.append(item)
            continue

        if llm_client is not None:
            stats["llm_calls"] += 1
            judge = judge_comment_target_by_llm(
                text,
                product_keywords=product_keywords,
                parent_content=_safe_str(item.get("parent_post_content")),
                llm_client=llm_client,
            )
            if judge.fallback_used:
                stats["llm_fallback"] += 1
            clean_class, clean_action, clean_reason = _comment_clean_decision_from_judge(judge)
            item.update(
                {
                    "clean_class": clean_class,
                    "clean_action": clean_action,
                    "clean_reason": clean_reason,
                    "llm_category": judge.category,
                    "llm_target": judge.target,
                    "llm_feedback_type": judge.feedback_type,
                    "llm_sentiment": judge.sentiment,
                    "llm_confidence": judge.confidence,
                    "llm_fallback": judge.fallback_used,
                }
            )
            if clean_class == "A":
                stats["A_keep"] += 1
            elif clean_class == "B":
                stats["B_aggregate"] += 1
            elif clean_class == "C":
                stats["C_drop"] += 1
            else:
                stats["D_drop"] += 1
            cleaned.append(item)
            continue

        item.update({"clean_class": "A", "clean_action": "keep", "clean_reason": "substantive_feedback"})
        stats["A_keep"] += 1
        cleaned.append(item)

    return {"records": cleaned, "stats": stats}


__all__ = [
    "LLMJudgeResult",
    "SPAM_PATTERNS",
    "clean_posts_hierarchical",
    "clean_comments_hierarchical",
    "judge_post_by_llm",
    "judge_comment_target_by_llm",
]
