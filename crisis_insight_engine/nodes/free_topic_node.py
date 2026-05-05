from __future__ import annotations

from collections import Counter, defaultdict
import json
import re
from typing import Any, Mapping, Sequence


INTENSITY_LABELS: tuple[str, ...] = ("危机信号", "愤怒", "抱怨", "理性建议")
CRISIS_WORDS: tuple[str, ...] = ("退游", "卸载", "退款", "投诉", "举报", "维权", "再也不玩", "跑路")
ANGER_WORDS: tuple[str, ...] = ("垃圾", "恶心", "离谱", "气死", "骗", "策划出来", "烂")
RATIONAL_WORDS: tuple[str, ...] = ("建议", "希望", "优化", "改进", "可以考虑", "不合理")

FALLBACK_TOPIC_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("游戏难度问题", ("难", "过不去", "boss", "关卡", "卡关", "劝退", "教程", "新手")),
    ("服务器稳定性问题", ("闪退", "崩溃", "卡顿", "掉线", "黑屏", "加载", "进不去")),
    ("付费与退款问题", ("充值", "扣费", "退款", "氪金", "太贵", "不到账")),
    ("账号封禁问题", ("封号", "误封", "解封", "账号", "登录失败")),
    ("客服响应问题", ("客服", "工单", "不处理", "不回复", "反馈")),
    ("活动奖励问题", ("活动", "奖励", "福利", "补偿", "任务")),
    ("玩法机制问题", ("匹配", "机制", "公平", "平衡", "概率", "外挂")),
    ("产品体验问题", ("不好玩", "体验", "操作", "视角", "地图", "功能")),
)


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", _safe_str(text))


def _contains_any(text: str, words: Sequence[str]) -> bool:
    return any(w and w in text for w in words)


def _invoke_llm(client: Any, *, system_prompt: str, user_prompt: str) -> str:
    if client is None:
        raise RuntimeError("llm client is not configured")
    if hasattr(client, "chat"):
        chat = getattr(client, "chat")
        try:
            return str(chat(system=system_prompt, user=user_prompt))
        except TypeError:
            return str(chat(f"{system_prompt}\n\n{user_prompt}"))
    if callable(client):
        return str(client(system_prompt=system_prompt, user_prompt=user_prompt))
    raise TypeError("Unsupported llm client")


def _parse_json_payload(raw: str) -> Any:
    text = _safe_str(raw)
    if not text:
        return None
    for pattern in (r"\{[\s\S]*\}", r"\[[\s\S]*\]"):
        match = re.search(pattern, text)
        if not match:
            continue
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
    return None


def _extract_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [dict(x) for x in payload if isinstance(x, Mapping)]
    if isinstance(payload, Mapping):
        for key in ("items", "results", "units"):
            value = payload.get(key)
            if isinstance(value, list):
                return [dict(x) for x in value if isinstance(x, Mapping)]
        if payload.get("post_id"):
            return [dict(payload)]
    return []


def _unit_text(unit: Mapping[str, Any]) -> str:
    comments = unit.get("a_comments", [])
    comment_text = ""
    if isinstance(comments, Sequence) and not isinstance(comments, (str, bytes)):
        comment_text = " ".join(_safe_str(x) for x in comments if _safe_str(x))
    return f"{_safe_str(unit.get('post_content', unit.get('content')))} {comment_text}"


def _fallback_topics(text: str) -> list[str]:
    normalized = _normalize_text(text)
    topics: list[str] = []
    for topic, keywords in FALLBACK_TOPIC_KEYWORDS:
        if _contains_any(normalized, keywords):
            topics.append(topic)
    return topics or ["产品体验问题"]


def _fallback_intensity(text: str) -> str:
    normalized = _normalize_text(text)
    if _contains_any(normalized, CRISIS_WORDS):
        return "危机信号"
    if _contains_any(normalized, ANGER_WORDS):
        return "愤怒"
    if _contains_any(normalized, RATIONAL_WORDS):
        return "理性建议"
    return "抱怨"


def _chunked(items: Sequence[Mapping[str, Any]], size: int) -> list[list[Mapping[str, Any]]]:
    n = max(1, int(size))
    return [list(items[i : i + n]) for i in range(0, len(items), n)]


def run_free_topic_node(
    units: Sequence[Mapping[str, Any]],
    *,
    llm_client: Any | None = None,
    batch_size: int = 6,
) -> dict[str, Any]:
    """
    First LLM call family: discover free topics for negative content units.
    Each unit may receive multiple topics and one intensity label.
    """
    fallback_used: list[str] = []
    mapped: dict[str, dict[str, Any]] = {}

    if llm_client is not None:
        for batch in _chunked(units, batch_size):
            payload = []
            for unit in batch:
                payload.append(
                    {
                        "post_id": _safe_str(unit.get("post_id")),
                        "post": _safe_str(unit.get("post_content", unit.get("content"))),
                        "comments": [
                            _safe_str(x)
                            for x in unit.get("a_comments", [])
                            if _safe_str(x)
                        ]
                        if isinstance(unit.get("a_comments"), Sequence)
                        and not isinstance(unit.get("a_comments"), (str, bytes))
                        else [],
                        "echo_count": _safe_int(unit.get("echo_count")),
                    }
                )
            system_prompt = (
                "你是产品负面舆情主题发现助手。只返回严格 JSON。"
                "不要使用预设类别，从文本自然归纳 topic。一个内容单元可以有多个 topic。"
                "情绪烈度只能是：危机信号、愤怒、抱怨、理性建议。"
                '输出格式：{"items":[{"post_id":"...","topics":["..."],"intensity":"...","reason":"..."}]}'
            )
            user_lines = []
            for item in payload:
                user_lines.append(f"post_id={item['post_id']}")
                user_lines.append(f"【帖子】{item['post']}")
                user_lines.append("【评论】")
                for comment in item["comments"]:
                    user_lines.append(f"- {comment}")
                user_lines.append(f"【附和数】{item['echo_count']}条")
            user_prompt = "\n\n".join(user_lines)
            try:
                raw = _invoke_llm(llm_client, system_prompt=system_prompt, user_prompt=user_prompt)
                parsed = _parse_json_payload(raw)
                for item in _extract_items(parsed):
                    post_id = _safe_str(item.get("post_id"))
                    if not post_id:
                        continue
                    raw_topics = item.get("topics", item.get("topic", []))
                    if isinstance(raw_topics, str):
                        topics = [raw_topics]
                    elif isinstance(raw_topics, Sequence):
                        topics = [_safe_str(x) for x in raw_topics if _safe_str(x)]
                    else:
                        topics = []
                    intensity = _safe_str(item.get("intensity"))
                    if intensity not in INTENSITY_LABELS:
                        intensity = "抱怨"
                    mapped[post_id] = {
                        "topics": topics or ["产品体验问题"],
                        "intensity": intensity,
                        "reason": _safe_str(item.get("reason")) or "llm_free_topic",
                        "topic_source": "llm_free",
                    }
            except Exception as exc:
                fallback_used.append(f"free_topic_llm_error:{type(exc).__name__}")

    if llm_client is None:
        fallback_used.append("free_topic_llm_not_configured")

    output: list[dict[str, Any]] = []
    for unit in units:
        row = dict(unit)
        post_id = _safe_str(row.get("post_id"))
        decision = mapped.get(post_id)
        text = _unit_text(row)
        if decision is None:
            decision = {
                "topics": _fallback_topics(text),
                "intensity": _fallback_intensity(text),
                "reason": "free_topic_rule_fallback",
                "topic_source": "rule_fallback",
            }
        row["free_topics"] = list(decision["topics"])
        row["emotion_intensity"] = decision["intensity"]
        row["topic_reason"] = decision["reason"]
        row["topic_source"] = decision["topic_source"]
        output.append(row)

    return {
        "records": output,
        "stats": {
            "input_total": len(units),
            "llm_assigned": len(mapped),
            "fallback_assigned": max(0, len(units) - len(mapped)),
        },
        "fallback_used": list(dict.fromkeys(fallback_used)),
    }


def _choose_representative(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    return max(
        rows,
        key=lambda r: (
            _safe_int(r.get("total_reach")),
            len(_safe_str(r.get("post_content", r.get("content")))),
        ),
    )


def _fallback_merge_topics(units: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    topic_units: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        topics = unit.get("free_topics", [])
        if not isinstance(topics, Sequence) or isinstance(topics, (str, bytes)):
            topics = ["产品体验问题"]
        for topic in topics:
            name = _safe_str(topic) or "产品体验问题"
            topic_units[name].append(dict(unit))

    ranked_topics = sorted(topic_units.keys(), key=lambda x: len(topic_units[x]), reverse=True)[:8]
    merged: dict[str, Any] = {}
    for topic in ranked_topics:
        rows = topic_units[topic]
        intensity_counter = Counter(_safe_str(r.get("emotion_intensity")) or "抱怨" for r in rows)
        rep = _choose_representative(rows)
        rep_comments = [
            _safe_str(x)
            for x in rep.get("a_comments", [])
            if _safe_str(x)
        ] if isinstance(rep.get("a_comments"), Sequence) and not isinstance(rep.get("a_comments"), (str, bytes)) else []
        merged[topic] = {
            "count": len(rows),
            "echo_count": sum(_safe_int(r.get("echo_count")) for r in rows),
            "total_reach": sum(_safe_int(r.get("total_reach"), 1) for r in rows),
            "intensity": {label: int(intensity_counter.get(label, 0)) for label in INTENSITY_LABELS},
            "representative_post": _safe_str(rep.get("post_content", rep.get("content"))),
            "representative_comments": rep_comments[:2],
            "unit_ids": [_safe_str(r.get("post_id")) for r in rows],
        }
    return merged


def run_topic_merge_node(
    topic_units: Sequence[Mapping[str, Any]],
    *,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """
    Second LLM call: merge similar free topics into at most 8 major categories.
    """
    fallback_used: list[str] = []
    fallback = _fallback_merge_topics(topic_units)
    if llm_client is None or not topic_units:
        if llm_client is None:
            fallback_used.append("topic_merge_llm_not_configured")
        return {"topics": fallback, "stats": {"topic_count": len(fallback)}, "fallback_used": fallback_used}

    unit_payload = []
    for unit in topic_units:
        unit_payload.append(
            {
                "post_id": _safe_str(unit.get("post_id")),
                "free_topics": list(unit.get("free_topics", []))
                if isinstance(unit.get("free_topics"), Sequence)
                and not isinstance(unit.get("free_topics"), (str, bytes))
                else [],
                "intensity": _safe_str(unit.get("emotion_intensity")),
                "echo_count": _safe_int(unit.get("echo_count")),
                "total_reach": _safe_int(unit.get("total_reach"), 1),
                "post": _safe_str(unit.get("post_content", unit.get("content"))),
                "comments": [
                    _safe_str(x)
                    for x in unit.get("a_comments", [])
                    if _safe_str(x)
                ]
                if isinstance(unit.get("a_comments"), Sequence)
                and not isinstance(unit.get("a_comments"), (str, bytes))
                else [],
            }
        )

    system_prompt = (
        "你是产品舆情 topic 合并助手。只返回严格 JSON。"
        "把相似 topic 合并成不超过 8 个大类，例如关卡难度和 boss 难度合并为游戏难度问题。"
        "每类必须选择最有代表性的原帖和评论原文，不要改写。"
    )
    user_prompt = (
        "输入是所有自由 topic 列表和对应内容单元。"
        '输出格式：{"topics":{"游戏难度问题":{"count":8,"echo_count":23,'
        '"total_reach":45,"intensity":{"危机信号":2,"愤怒":5,"抱怨":1,"理性建议":0},'
        '"representative_post":"原文","representative_comments":["评论1"],"unit_ids":["..."]}}}\n'
        f"units={json.dumps(unit_payload, ensure_ascii=False)}"
    )
    try:
        raw = _invoke_llm(llm_client, system_prompt=system_prompt, user_prompt=user_prompt)
        parsed = _parse_json_payload(raw)
        topics = parsed.get("topics") if isinstance(parsed, Mapping) else None
        if not isinstance(topics, Mapping):
            raise ValueError("missing topics object")
        normalized: dict[str, Any] = {}
        for name, value in list(topics.items())[:8]:
            if not isinstance(value, Mapping):
                continue
            normalized[_safe_str(name)] = {
                "count": _safe_int(value.get("count")),
                "echo_count": _safe_int(value.get("echo_count")),
                "total_reach": _safe_int(value.get("total_reach")),
                "intensity": {
                    label: _safe_int((value.get("intensity") or {}).get(label))
                    if isinstance(value.get("intensity"), Mapping)
                    else 0
                    for label in INTENSITY_LABELS
                },
                "representative_post": _safe_str(value.get("representative_post")),
                "representative_comments": [
                    _safe_str(x)
                    for x in value.get("representative_comments", [])
                    if _safe_str(x)
                ]
                if isinstance(value.get("representative_comments"), Sequence)
                and not isinstance(value.get("representative_comments"), (str, bytes))
                else [],
                "unit_ids": [
                    _safe_str(x)
                    for x in value.get("unit_ids", [])
                    if _safe_str(x)
                ]
                if isinstance(value.get("unit_ids"), Sequence)
                and not isinstance(value.get("unit_ids"), (str, bytes))
                else [],
            }
        if not normalized:
            raise ValueError("empty merged topics")
        return {"topics": normalized, "stats": {"topic_count": len(normalized)}, "fallback_used": fallback_used}
    except Exception as exc:
        fallback_used.append(f"topic_merge_llm_error:{type(exc).__name__}")
        return {"topics": fallback, "stats": {"topic_count": len(fallback)}, "fallback_used": fallback_used}


__all__ = ["run_free_topic_node", "run_topic_merge_node"]
