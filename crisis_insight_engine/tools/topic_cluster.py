from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import re
from typing import Any, Mapping, Sequence


# Fallback-only vocabulary. Normal topic discovery now uses the current batch
# of negative texts via LLM and requires at least MIN_LLM_HOT_ISSUES hotspots.
ISSUE_KEYWORDS: dict[str, list[str]] = {
    "匹配机制": [
        "匹配", "排位", "队友", "控胜率", "连败", "elo", "人机"
    ],
    "服务器性能": [
        "卡顿", "闪退", "崩溃", "掉线", "延迟", "黑屏",
        "进不去", "服务器", "发热", "掉帧", "加载慢", "龟速"
    ],
    "活动奖励": [
        "活动", "奖励", "福利", "补偿", "任务", "肝",
        "太肝", "蚊子腿", "回馈", "肝死", "材料", "体力"
    ],
    "付费/氪金": [
        "充值", "氪金", "扣费", "不到账", "退款", "付费",
        "骗氪", "定价", "太贵", "直购", "保值", "月卡"
    ],
    "角色/英雄平衡": [
        "英雄", "角色", "平衡", "削弱", "加强",
        "数值", "强度", "ban位"
    ],
    "剧情/关卡设计": [
        "剧情", "关卡", "boss", "新手引导", "教程",
        "卡关", "机制", "打不过", "劝退", "太难", "过不去"
    ],
    "举报/客服系统": [
        "举报", "客服", "工单", "不处理",
        "不回复", "反馈", "官方回应"
    ],
    "账号/封禁问题": [
        "账号", "封号", "误封", "申诉",
        "解封", "被盗", "登录失败"
    ],
    "版本更新问题": [
        "更新", "版本", "热更", "回滚",
        "更新后", "新版本", "维护"
    ],
    "新手引导问题": [
        "新手", "引导", "教程", "看不懂",
        "不会玩", "门槛高", "前期", "不能跳过"
    ],
    # 新增通用类
    "产品整体评价": [
        "凉了", "失败", "烂透", "垃圾游戏", "卸载",
        "弃游", "退游", "不好玩", "没人玩", "糊了"
    ],
    "宣发/认知问题": [
        "没人知道", "宣发", "传播", "名字",
        "绕口", "缩写", "知名度", "推广"
    ],
    "功能缺失": [
        "自动寻路", "寻路", "视角", "传送",
        "地图", "按键", "自定义", "设置"
    ],
    "其他": [],
}
TOPIC_SEVERITY_SCORE_100: dict[str, float] = {
    "匹配机制": 70.0,
    "服务器性能": 88.0,
    "活动奖励": 55.0,
    "付费/氪金": 95.0,
    "角色/英雄平衡": 62.0,
    "剧情/关卡设计": 50.0,
    "举报/客服系统": 72.0,
    "账号/封禁问题": 94.0,
    "版本更新问题": 68.0,
    "新手引导问题": 48.0,
    "其他": 35.0,
}

INTENSITY_CRISIS_WORDS: tuple[str, ...] = (
    "退游",
    "卸载",
    "退款",
    "投诉",
    "举报",
    "维权",
    "再也不玩",
    "永不回头",
    "凉了",
    "官方装死",
    "策划不做人",
)
INTENSITY_ANGER_WORDS: tuple[str, ...] = (
    "垃圾",
    "烂",
    "恶心",
    "离谱",
    "毁了",
    "骗氪",
    "吃相难看",
    "策划出来挨打",
)
INTENSITY_RATIONAL_WORDS: tuple[str, ...] = (
    "建议",
    "希望",
    "优化",
    "可以考虑",
    "不太合理",
    "体验上有点问题",
)

SPREAD_EVIDENCE_WORDS: tuple[str, ...] = ("截图", "复盘", "时间线", "对比", "证据", "全过程")
WEAK_SUPPORT_WORDS: tuple[str, ...] = ("我也是", "一样", "确实", "同感", "+1", "你也一样", "有同样问题")

RULE_CONFIDENCE_THRESHOLD = 0.8
DEFAULT_LLM_BATCH_SIZE = 20
MIN_LLM_HOT_ISSUES = 5


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _normalize_sentiment(value: Any) -> str:
    text = _safe_text(value).lower()
    if text in {"negative", "neg", "label_0", "0"}:
        return "negative"
    if text in {"positive", "pos", "label_1", "1"}:
        return "positive"
    if text in {"neutral", "neu"}:
        return "neutral"
    return text or "unknown"


def _extract_comment_id(record: Mapping[str, Any], fallback_index: int) -> str:
    for key in ("comment_id", "id", "platform_content_id"):
        value = _safe_text(record.get(key))
        if value:
            return value
    return str(fallback_index)


def _extract_text(record: Mapping[str, Any]) -> str:
    for key in ("text_clean", "content", "text"):
        value = _safe_text(record.get(key))
        if value:
            return value
    return ""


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


def _contains_any(text: str, words: Sequence[str]) -> bool:
    return any(w and w in text for w in words)


def _score_topics(text: str) -> tuple[dict[str, float], dict[str, list[str]]]:
    normalized = _normalize_text(text)
    score_map: dict[str, float] = {}
    hit_map: dict[str, list[str]] = {}
    for topic, kws in ISSUE_KEYWORDS.items():
        hits: list[str] = []
        score = 0.0
        for kw in kws:
            if kw and kw in normalized:
                hits.append(kw)
                score += max(1.0, len(kw) / 2.0)
        if hits:
            score_map[topic] = score
            hit_map[topic] = hits

    # crash/perf signals get extra weight
    if _contains_any(normalized, ("闪退", "崩溃", "卡顿", "黑屏", "掉线")):
        score_map["服务器性能"] = score_map.get("服务器性能", 0.0) + 2.0
    return score_map, hit_map


def _rule_topic_decision(text: str) -> dict[str, Any]:
    topic_scores, hit_map = _score_topics(text)
    ranked = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
    if not ranked:
        return {
            "rule_topic": "其他",
            "rule_confidence": 0.0,
            "rule_candidates": [],
            "secondary_issues": "",
            "matched_keywords": "",
            "topic_reason": "rule_no_hit",
        }

    top_topic, top_score = ranked[0]
    total_score = sum(score for _, score in ranked)
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin_score = max(0.0, top_score - second_score)
    topic_hit_count = len(hit_map.get(top_topic, []))

    ratio_score = top_score / max(total_score, 1e-6)
    margin_ratio = margin_score / max(top_score, 1e-6)
    coverage = min(1.0, topic_hit_count / 3.0)
    confidence = min(0.99, max(0.0, ratio_score * 0.65 + margin_ratio * 0.20 + coverage * 0.15))

    flat_hits: list[str] = []
    for topic, _ in ranked:
        flat_hits.extend(hit_map.get(topic, []))

    return {
        "rule_topic": top_topic if top_topic in ISSUE_KEYWORDS else "其他",
        "rule_confidence": round(confidence, 4),
        "rule_candidates": [name for name, _ in ranked[:2]],
        "secondary_issues": ",".join(name for name, _ in ranked[1:3]),
        "matched_keywords": "|".join(dict.fromkeys(flat_hits)),
        "topic_reason": "rule_keyword_match",
    }


def _parse_json_payload(raw: str) -> Any:
    text = _safe_text(raw)
    if not text:
        return None

    for pattern in (r"\{[\s\S]*\}", r"\[[\s\S]*\]"):
        match = re.search(pattern, text)
        if not match:
            continue
        payload = match.group(0)
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            continue
    return None


def _extract_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [dict(x) for x in payload if isinstance(x, Mapping)]
    if isinstance(payload, Mapping):
        if "items" in payload and isinstance(payload.get("items"), list):
            return [dict(x) for x in payload.get("items", []) if isinstance(x, Mapping)]
        if "results" in payload and isinstance(payload.get("results"), list):
            return [dict(x) for x in payload.get("results", []) if isinstance(x, Mapping)]
        if "comment_id" in payload:
            return [dict(payload)]
    return []


def _other_topic() -> str:
    for topic, keywords in ISSUE_KEYWORDS.items():
        if not keywords:
            return topic
    return "other"


def _topic_from_any(value: Any, *, preserve_unknown: bool = False) -> str:
    topic = _safe_text(value)
    if not topic:
        return _other_topic()
    if topic.lower() == "other" or topic in {"其他", "其它"}:
        return _other_topic()
    if topic in ISSUE_KEYWORDS:
        return topic
    if preserve_unknown:
        return topic
    aligned = _topic_alias_rule_align(topic)
    if aligned != _other_topic():
        return aligned
    return _other_topic()


def _topic_alias_rule_align(topic: str) -> str:
    normalized = _safe_text(topic)
    if normalized in ISSUE_KEYWORDS:
        return normalized
    for canonical, keywords in ISSUE_KEYWORDS.items():
        if canonical == _other_topic():
            continue
        if any(kw and kw in normalized for kw in keywords):
            return canonical
    return _other_topic()


def _chunked(items: Sequence[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    n = max(1, int(size))
    return [list(items[i : i + n]) for i in range(0, len(items), n)]


def _batch_llm_classify_low_confidence(
    low_conf_items: Sequence[dict[str, Any]],
    *,
    llm_client: Any | None,
    llm_batch_size: int,
) -> tuple[dict[str, dict[str, Any]], bool]:
    mapped: dict[str, dict[str, Any]] = {}
    if not low_conf_items:
        return mapped, False
    if llm_client is None:
        return mapped, True

    allowed_topics = list(ISSUE_KEYWORDS.keys())
    fallback_used = False
    batches = _chunked(list(low_conf_items), llm_batch_size)
    for batch in batches:
        payload = [
            {
                "comment_id": _safe_text(x.get("comment_id")),
                "content": _safe_text(x.get("text_clean")),
                "parent_content": _safe_text(x.get("parent_content")),
                "rule_candidates": list(x.get("rule_candidates", [])),
            }
            for x in batch
        ]
        system_prompt = (
            "You classify product crisis comments by topic. "
            "Return strict JSON object: "
            '{"items":[{"comment_id":"...","feedback_topic":"...","sub_topic":"...",'
            '"confidence":0.0,"reason":"..."}]}. '
            "Prefer allowed_topics when one clearly fits. "
            "If none fits, create a concise concrete product-issue topic name. "
            "Do not use Other/其他 unless the record is not a product issue."
        )
        user_prompt = (
            f"allowed_topics={json.dumps(allowed_topics, ensure_ascii=False)}\n"
            f"records={json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            raw = _invoke_llm(llm_client, system_prompt=system_prompt, user_prompt=user_prompt)
            parsed = _parse_json_payload(raw)
            for item in _extract_items(parsed):
                comment_id = _safe_text(item.get("comment_id"))
                if not comment_id:
                    continue
                mapped[comment_id] = {
                    "feedback_topic": _topic_from_any(item.get("feedback_topic"), preserve_unknown=True),
                    "sub_topic": _safe_text(item.get("sub_topic")),
                    "confidence": max(0.0, min(1.0, float(item.get("confidence", 0.55) or 0.55))),
                    "reason": _safe_text(item.get("reason")) or "llm_batch_classify",
                }
        except Exception as exc:
            print(f"[TOPIC_LLM_ERROR] stage=classify type={type(exc).__name__} message={exc}")
            fallback_used = True
    return mapped, fallback_used


def _batch_llm_align_topic_names(
    items: Sequence[dict[str, Any]],
    *,
    llm_client: Any | None,
    llm_batch_size: int,
) -> tuple[dict[str, str], bool]:
    aligned: dict[str, str] = {}
    if not items:
        return aligned, False

    for row in items:
        comment_id = _safe_text(row.get("comment_id"))
        if not comment_id:
            continue
        candidate = _safe_text(row.get("feedback_topic"))
        rule_aligned = _topic_alias_rule_align(candidate)
        aligned[comment_id] = (
            candidate
            if candidate and rule_aligned == _other_topic() and candidate not in ISSUE_KEYWORDS
            else rule_aligned
        )

    if llm_client is None:
        return aligned, True

    allowed_topics = list(ISSUE_KEYWORDS.keys())
    fallback_used = False
    batches = _chunked(list(items), llm_batch_size)
    for batch in batches:
        payload = [
            {
                "comment_id": _safe_text(x.get("comment_id")),
                "topic": _safe_text(x.get("feedback_topic")),
                "content": _safe_text(x.get("text_clean"))[:80],
            }
            for x in batch
        ]
        system_prompt = (
            "You align provisional topics to canonical topics. "
            "Return strict JSON object: "
            '{"items":[{"comment_id":"...","aligned_topic":"...","reason":"..."}]}. '
            "Prefer allowed_topics when one clearly fits. "
            "If no canonical topic fits, keep or create a concise concrete product-issue topic. "
            "Do not collapse a specific product issue to Other/其他."
        )
        user_prompt = (
            f"allowed_topics={json.dumps(allowed_topics, ensure_ascii=False)}\n"
            f"records={json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            raw = _invoke_llm(llm_client, system_prompt=system_prompt, user_prompt=user_prompt)
            parsed = _parse_json_payload(raw)
            for item in _extract_items(parsed):
                comment_id = _safe_text(item.get("comment_id"))
                if not comment_id:
                    continue
                aligned[comment_id] = _topic_from_any(item.get("aligned_topic"), preserve_unknown=True)
        except Exception as exc:
            print(f"[TOPIC_LLM_ERROR] stage=align type={type(exc).__name__} message={exc}")
            fallback_used = True
    return aligned, fallback_used


def _fallback_hot_issue_names(min_topics: int = MIN_LLM_HOT_ISSUES) -> list[str]:
    names = [topic for topic, keywords in ISSUE_KEYWORDS.items() if keywords]
    return names[: max(1, min_topics)]


def _normalize_hot_issues(payload: Any, *, min_topics: int = MIN_LLM_HOT_ISSUES) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if isinstance(payload, Mapping):
        raw_issues = payload.get("hot_issues", payload.get("topics", []))
    else:
        raw_issues = []

    if isinstance(raw_issues, Sequence) and not isinstance(raw_issues, (str, bytes)):
        for item in raw_issues:
            if isinstance(item, Mapping):
                topic = _safe_text(item.get("topic", item.get("feedback_topic")))
                if not topic:
                    continue
                issues.append(
                    {
                        "topic": topic,
                        "description": _safe_text(item.get("description")),
                        "severity_score": max(0.0, min(100.0, float(item.get("severity_score", 55) or 55))),
                        "keywords": [
                            _safe_text(x)
                            for x in item.get("keywords", [])
                            if _safe_text(x)
                        ]
                        if isinstance(item.get("keywords"), Sequence)
                        and not isinstance(item.get("keywords"), (str, bytes))
                        else [],
                        "root_cause": _safe_text(item.get("root_cause")),
                        "recommendation": _safe_text(item.get("recommendation")),
                    }
                )
            elif isinstance(item, str) and item.strip():
                issues.append({"topic": item.strip(), "description": "", "severity_score": 55.0, "keywords": []})

    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for issue in issues:
        topic = _safe_text(issue.get("topic"))
        if topic and topic not in seen:
            deduped.append(issue)
            seen.add(topic)

    return deduped


def _normalize_llm_assignments(payload: Any) -> dict[str, dict[str, Any]]:
    mapped: dict[str, dict[str, Any]] = {}
    for item in _extract_items(payload):
        comment_id = _safe_text(item.get("comment_id"))
        topic = _safe_text(item.get("feedback_topic", item.get("topic")))
        if not comment_id or not topic:
            continue
        try:
            confidence = float(item.get("confidence", 0.65) or 0.65)
        except (TypeError, ValueError):
            confidence = 0.65
        mapped[comment_id] = {
            "feedback_topic": topic,
            "sub_topic": _safe_text(item.get("sub_topic")),
            "confidence": max(0.0, min(1.0, confidence)),
            "reason": _safe_text(item.get("reason")) or "llm_hot_issue_assign",
            "matched_keywords": "|".join(
                _safe_text(x)
                for x in item.get("matched_keywords", [])
                if _safe_text(x)
            )
            if isinstance(item.get("matched_keywords"), Sequence)
            and not isinstance(item.get("matched_keywords"), (str, bytes))
            else _safe_text(item.get("matched_keywords")),
        }
    return mapped


def _best_effort_assign_to_hot_issue(text: str, hot_issues: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    normalized = _normalize_text(text)
    best_issue: Mapping[str, Any] | None = None
    best_score = -1
    best_hits: list[str] = []
    for issue in hot_issues:
        topic = _safe_text(issue.get("topic"))
        keywords = [
            _safe_text(x)
            for x in issue.get("keywords", [])
            if _safe_text(x)
        ] if isinstance(issue.get("keywords"), Sequence) and not isinstance(issue.get("keywords"), (str, bytes)) else []
        signals = [topic, *keywords]
        hits = [x for x in signals if x and x in normalized]
        score = len(hits)
        if score > best_score:
            best_issue = issue
            best_score = score
            best_hits = hits
    if best_issue is None:
        fallback_topic = _fallback_hot_issue_names(1)[0]
        return {
            "feedback_topic": fallback_topic,
            "sub_topic": "",
            "confidence": 0.35,
            "reason": "llm_hot_issue_missing_assignment_rule_fallback",
            "matched_keywords": "",
        }
    return {
        "feedback_topic": _safe_text(best_issue.get("topic")),
        "sub_topic": "",
        "confidence": 0.45 if best_score <= 0 else 0.62,
        "reason": "llm_hot_issue_missing_assignment_best_effort",
        "matched_keywords": "|".join(dict.fromkeys(best_hits)),
    }


def _llm_hot_issue_classify_records(
    prepared: Sequence[dict[str, Any]],
    *,
    llm_client: Any | None,
    min_topics: int = MIN_LLM_HOT_ISSUES,
) -> tuple[list[dict[str, Any]] | None, bool]:
    if llm_client is None or not prepared:
        return None, True

    records_payload = [
        {
            "comment_id": _safe_text(row.get("comment_id")),
            "content": _safe_text(row.get("text_clean"))[:220],
            "sentiment": _normalize_sentiment(row.get("sentiment")),
            "platform": _safe_text(row.get("record", {}).get("platform")),
            "like_count": row.get("record", {}).get("like_count", row.get("record", {}).get("likes", 0)),
            "reply_count": row.get("record", {}).get(
                "reply_count",
                row.get("record", {}).get("comment_count", row.get("record", {}).get("comments", 0)),
            ),
        }
        for row in prepared
    ]
    system_prompt = (
        "你是产品负面舆情热点问题发现器。不要使用预设词表。"
        "你必须直接根据本批负面文本归纳热点问题，并把每条文本归入其中一个热点。"
        "只输出严格 JSON，不要 Markdown。"
        "hot_issues 最少 5 个；如果真实问题少于 5 个，也要拆出相对独立的具体问题，禁止用一个'其他'兜底。"
        "topic 必须是具体产品问题，例如'前期引导劝退'、'自动寻路缺失'、'宣发认知不足'。"
        "不要输出泛化词如'其他'、'用户不满'、'体验问题'。"
        "输出格式："
        '{"hot_issues":[{"topic":"...","description":"...","severity_score":0,'
        '"keywords":["..."],"root_cause":"...","recommendation":"..."}],'
        '"items":[{"comment_id":"...","feedback_topic":"必须等于hot_issues中的topic",'
        '"sub_topic":"...","confidence":0.0,"matched_keywords":["..."],"reason":"..."}]}'
    )
    user_prompt = (
        f"min_hot_issues={max(1, int(min_topics))}\n"
        f"negative_records={json.dumps(records_payload, ensure_ascii=False)}"
    )
    try:
        raw = _invoke_llm(llm_client, system_prompt=system_prompt, user_prompt=user_prompt)
        parsed = _parse_json_payload(raw)
        hot_issues = _normalize_hot_issues(parsed, min_topics=min_topics)
        hot_issue_names = {_safe_text(x.get("topic")) for x in hot_issues if _safe_text(x.get("topic"))}
        assignments = _normalize_llm_assignments(parsed)
        if len(hot_issue_names) < min_topics:
            return None, True

        severity_by_topic = {
            _safe_text(issue.get("topic")): max(0.0, min(100.0, float(issue.get("severity_score", 55) or 55)))
            for issue in hot_issues
            if _safe_text(issue.get("topic"))
        }
        keyword_by_topic = {
            _safe_text(issue.get("topic")): [
                _safe_text(x)
                for x in issue.get("keywords", [])
                if _safe_text(x)
            ]
            if isinstance(issue.get("keywords"), Sequence)
            and not isinstance(issue.get("keywords"), (str, bytes))
            else []
            for issue in hot_issues
            if _safe_text(issue.get("topic"))
        }

        results: list[dict[str, Any]] = []
        for row in prepared:
            comment_id = _safe_text(row.get("comment_id"))
            assignment = assignments.get(comment_id)
            if assignment is None or _safe_text(assignment.get("feedback_topic")) not in hot_issue_names:
                assignment = _best_effort_assign_to_hot_issue(_safe_text(row.get("text_clean")), hot_issues)
            topic = _safe_text(assignment.get("feedback_topic"))
            if not _safe_text(assignment.get("matched_keywords")):
                assignment["matched_keywords"] = "|".join(keyword_by_topic.get(topic, [])[:8])

            result = _build_result_from_decision(
                source_record=row.get("record", {}),
                fallback_index=int(row.get("index", 1) or 1),
                comment_id=comment_id,
                text_clean=_safe_text(row.get("text_clean")),
                sentiment=_safe_text(row.get("sentiment")),
                feedback_topic=topic,
                sub_topic=_safe_text(assignment.get("sub_topic")),
                topic_confidence=float(assignment.get("confidence", 0.65) or 0.65),
                topic_source="llm_hot_issue",
                topic_reason=_safe_text(assignment.get("reason")) or "llm_hot_issue_assign",
                secondary_issues="",
                matched_keywords=_safe_text(assignment.get("matched_keywords")),
            )
            record = result.to_record()
            if topic in severity_by_topic:
                record["severity_score"] = round(severity_by_topic[topic], 2)
            record["hot_issue_min_count"] = max(1, int(min_topics))
            results.append(record)
        return results, False
    except Exception as exc:
        print(f"[TOPIC_LLM_ERROR] stage=hot_issue type={type(exc).__name__} message={exc}")
        return None, True


def _emotion_intensity(text: str, sentiment: str) -> tuple[str, float, float]:
    normalized = _normalize_text(text)
    if _contains_any(normalized, INTENSITY_CRISIS_WORDS):
        return "危机信号", 20.0, 100.0
    if _contains_any(normalized, INTENSITY_ANGER_WORDS):
        return "愤怒声讨", 15.0, 75.0
    if _contains_any(normalized, INTENSITY_RATIONAL_WORDS):
        return "理性反馈", 3.0, 15.0
    if sentiment == "negative" or "!" in text or "？" in text or "?" in text:
        return "情绪抱怨", 8.0, 40.0
    return "理性反馈", 3.0, 15.0


def _engagement_score_100(record: Mapping[str, Any], support_signal: bool) -> float:
    likes = max(int(float(record.get("like_count", record.get("likes", 0)) or 0)), 0)
    replies = max(
        int(float(record.get("reply_count", record.get("comment_count", record.get("comments", 0))) or 0)),
        0,
    )
    shares = max(int(float(record.get("share_count", record.get("shares", 0)) or 0)), 0)
    raw = likes * 1.0 + replies * 2.0 + shares * 3.0 + (8.0 if support_signal else 0.0)
    return max(0.0, min(100.0, (raw / 50.0) * 100.0))


def _spread_potential(
    text: str,
    *,
    topic_hit_count: int,
    intensity: str,
    engagement_score_100: float,
) -> tuple[str, float]:
    normalized = _normalize_text(text)
    text_len = len(normalized)
    has_evidence = _contains_any(normalized, SPREAD_EVIDENCE_WORDS)
    has_group_signal = any(w in normalized for w in WEAK_SUPPORT_WORDS)

    if (text_len >= 90 and topic_hit_count >= 2 and engagement_score_100 >= 25) or has_evidence:
        return "高", 90.0
    if intensity in {"危机信号", "愤怒声讨"} and (engagement_score_100 >= 12 or has_group_signal):
        return "中高", 70.0
    if text_len >= 24 and topic_hit_count >= 1:
        return "中", 50.0
    return "低", 30.0


def _risk_level(score: float) -> str:
    if score >= 80:
        return "高"
    if score >= 60:
        return "中高"
    if score >= 40:
        return "中"
    return "低"


def _support_signal(record: Mapping[str, Any], text: str) -> bool:
    normalized = _normalize_text(text)
    has_weak = any(w in normalized for w in WEAK_SUPPORT_WORDS)
    has_parent = bool(_safe_text(record.get("parent_post_id")) or _safe_text(record.get("parent_post_content")))
    return has_weak and has_parent


def _matched_keywords_for_topic(text: str, topic: str, matched_keywords: str) -> str:
    if matched_keywords:
        return matched_keywords
    normalized = _normalize_text(text)
    hits = [kw for kw in ISSUE_KEYWORDS.get(topic, []) if kw and kw in normalized]
    return "|".join(dict.fromkeys(hits))


@dataclass(slots=True)
class IssueClassificationResult:
    comment_id: str
    text_clean: str
    sentiment: str
    primary_issue: str
    secondary_issues: str
    matched_keywords: str
    issue_confidence: float
    feedback_topic: str
    sub_topic: str
    topic_confidence: float
    topic_source: str
    emotion_intensity: str
    emotion_score: float
    spread_potential: str
    spread_score: float
    support_signal: bool
    risk_score: float
    risk_level: str
    topic_reason: str = ""
    severity_score: float = 0.0
    engagement_score: float = 0.0

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


def _build_result_from_decision(
    *,
    source_record: Mapping[str, Any],
    fallback_index: int,
    comment_id: str,
    text_clean: str,
    sentiment: str,
    feedback_topic: str,
    sub_topic: str,
    topic_confidence: float,
    topic_source: str,
    topic_reason: str,
    secondary_issues: str,
    matched_keywords: str,
) -> IssueClassificationResult:
    normalized_sentiment = _normalize_sentiment(sentiment)
    normalized_topic = _topic_from_any(feedback_topic, preserve_unknown=True)
    normalized_keywords = _matched_keywords_for_topic(text_clean, normalized_topic, matched_keywords)
    support_signal = _support_signal(source_record, text_clean)
    engagement_score = _engagement_score_100(source_record, support_signal)

    intensity, emotion_score_raw, emotion_score_100 = _emotion_intensity(text_clean, normalized_sentiment)
    topic_hit_count = len([x for x in normalized_keywords.split("|") if x])
    spread_potential, spread_score_100 = _spread_potential(
        text_clean,
        topic_hit_count=topic_hit_count,
        intensity=intensity,
        engagement_score_100=engagement_score,
    )
    spread_score_raw = round(spread_score_100 / 5.0, 2)
    severity_score_100 = TOPIC_SEVERITY_SCORE_100.get(normalized_topic, 35.0)

    content_risk = (
        severity_score_100 * 0.30
        + emotion_score_100 * 0.25
        + spread_score_100 * 0.25
        + engagement_score * 0.20
    )
    content_risk = round(max(0.0, min(100.0, content_risk)), 2)

    return IssueClassificationResult(
        comment_id=comment_id or str(fallback_index),
        text_clean=text_clean,
        sentiment=normalized_sentiment,
        primary_issue=normalized_topic,
        secondary_issues=secondary_issues,
        matched_keywords=normalized_keywords,
        issue_confidence=round(max(0.0, min(1.0, topic_confidence)), 4),
        feedback_topic=normalized_topic,
        sub_topic=sub_topic,
        topic_confidence=round(max(0.0, min(1.0, topic_confidence)), 4),
        topic_source=topic_source,
        emotion_intensity=intensity,
        emotion_score=emotion_score_raw,
        spread_potential=spread_potential,
        spread_score=spread_score_raw,
        support_signal=support_signal,
        risk_score=content_risk,
        risk_level=_risk_level(content_risk),
        topic_reason=topic_reason,
        severity_score=round(severity_score_100, 2),
        engagement_score=round(engagement_score, 2),
    )


def classify_issue_records(
    records: Sequence[Mapping[str, Any]],
    *,
    llm_client: Any | None = None,
    rule_conf_threshold: float = RULE_CONFIDENCE_THRESHOLD,
    llm_batch_size: int = DEFAULT_LLM_BATCH_SIZE,
) -> list[dict[str, Any]]:
    # Step 1: prepare records. The fixed ISSUE_KEYWORDS table is fallback-only;
    # when llm_client is available, topic discovery is driven by the current
    # batch of negative texts instead of the static vocabulary.
    prepared: list[dict[str, Any]] = []
    for i, record in enumerate(records, start=1):
        comment_id = _extract_comment_id(record, fallback_index=i)
        text_clean = _extract_text(record)
        sentiment = _safe_text(record.get("sentiment", record.get("sentiment_label", "unknown")))
        parent_content = _safe_text(record.get("parent_post_content"))
        rule_decision = _rule_topic_decision(text_clean)
        prepared.append(
            {
                "index": i,
                "record": dict(record),
                "comment_id": comment_id,
                "text_clean": text_clean,
                "sentiment": sentiment,
                "parent_content": parent_content,
                **rule_decision,
            }
        )

    # Step 2: LLM-first hot issue discovery. This directly feeds negative texts
    # to the LLM and requires at least 5 hot issues each run.
    llm_hot_results, llm_hot_fallback = _llm_hot_issue_classify_records(
        prepared,
        llm_client=llm_client,
        min_topics=MIN_LLM_HOT_ISSUES,
    )
    if llm_hot_results is not None:
        return llm_hot_results

    # Step 3: fallback to the old rule/low-confidence path only when LLM is not
    # configured or hot issue discovery fails.
    low_conf_items = [
        row
        for row in prepared
        if float(row.get("rule_confidence", 0.0) or 0.0) < float(rule_conf_threshold)
        or _safe_text(row.get("rule_topic")) == "其他"
    ]
    low_conf_ids = {_safe_text(x.get("comment_id")) for x in low_conf_items}

    # Step 3: batch LLM for low-confidence rows
    llm_topic_map, llm_batch_fallback = _batch_llm_classify_low_confidence(
        low_conf_items,
        llm_client=None if llm_hot_fallback else llm_client,
        llm_batch_size=llm_batch_size,
    )

    for row in prepared:
        comment_id = _safe_text(row.get("comment_id"))
        row["feedback_topic"] = _safe_text(row.get("rule_topic")) or "其他"
        row["sub_topic"] = ""
        row["topic_confidence"] = float(row.get("rule_confidence", 0.0) or 0.0)
        row["topic_source"] = "rule"
        row["topic_reason_final"] = _safe_text(row.get("topic_reason")) or "rule_keyword_match"

        if comment_id in low_conf_ids:
            llm_row = llm_topic_map.get(comment_id)
            if llm_row is not None and _safe_text(llm_row.get("feedback_topic")):
                row["feedback_topic"] = _topic_from_any(llm_row.get("feedback_topic"), preserve_unknown=True)
                row["sub_topic"] = _safe_text(llm_row.get("sub_topic"))
                row["topic_confidence"] = max(
                    float(row.get("rule_confidence", 0.0) or 0.0),
                    float(llm_row.get("confidence", 0.55) or 0.55),
                )
                row["topic_source"] = "llm_assisted"
                row["topic_reason_final"] = _safe_text(llm_row.get("reason")) or "llm_batch_classify"
            else:
                row["topic_source"] = "rule_low_conf_fallback"
                suffix = "low_conf_no_llm_result"
                if llm_batch_fallback:
                    suffix = "low_conf_llm_batch_fallback"
                row["topic_reason_final"] = f"{row['topic_reason_final']}; {suffix}"

    # Step 4: second-pass topic name alignment
    aligned_map, align_fallback = _batch_llm_align_topic_names(
        prepared,
        llm_client=llm_client,
        llm_batch_size=llm_batch_size,
    )
    if align_fallback:
        for row in prepared:
            row["topic_reason_final"] = f"{row['topic_reason_final']}; topic_align_fallback"

    # Step 5: merge and build final structured records
    results: list[dict[str, Any]] = []
    for row in prepared:
        comment_id = _safe_text(row.get("comment_id"))
        aligned_topic = _topic_from_any(
            aligned_map.get(comment_id, row.get("feedback_topic")),
            preserve_unknown=True,
        )
        source = _safe_text(row.get("topic_source"))
        if aligned_topic != _safe_text(row.get("feedback_topic")):
            source = "llm_assisted_aligned" if source.startswith("llm") else f"{source}_aligned"

        result = _build_result_from_decision(
            source_record=row.get("record", {}),
            fallback_index=int(row.get("index", 1) or 1),
            comment_id=comment_id,
            text_clean=_safe_text(row.get("text_clean")),
            sentiment=_safe_text(row.get("sentiment")),
            feedback_topic=aligned_topic,
            sub_topic=_safe_text(row.get("sub_topic")),
            topic_confidence=float(row.get("topic_confidence", 0.0) or 0.0),
            topic_source=source or "rule",
            topic_reason=_safe_text(row.get("topic_reason_final")),
            secondary_issues=_safe_text(row.get("secondary_issues")),
            matched_keywords=_safe_text(row.get("matched_keywords")),
        )
        results.append(result.to_record())
    return results


def classify_issue(
    text_clean: str,
    sentiment: str = "unknown",
    comment_id: str = "",
    *,
    parent_content: str = "",
    llm_client: Any | None = None,
) -> IssueClassificationResult:
    records = [
        {
            "comment_id": comment_id or "1",
            "text_clean": text_clean,
            "sentiment": sentiment,
            "parent_post_content": parent_content,
        }
    ]
    rows = classify_issue_records(records, llm_client=llm_client)
    if not rows:
        return IssueClassificationResult(
            comment_id=comment_id or "1",
            text_clean=_safe_text(text_clean),
            sentiment=_normalize_sentiment(sentiment),
            primary_issue="其他",
            secondary_issues="",
            matched_keywords="",
            issue_confidence=0.0,
            feedback_topic="其他",
            sub_topic="",
            topic_confidence=0.0,
            topic_source="rule_no_data",
            emotion_intensity="理性反馈",
            emotion_score=3.0,
            spread_potential="低",
            spread_score=6.0,
            support_signal=False,
            risk_score=0.0,
            risk_level="低",
        )
    dataclass_keys = {f.name for f in fields(IssueClassificationResult)}
    payload = {k: rows[0].get(k) for k in dataclass_keys}
    return IssueClassificationResult(**payload)


def classify_issue_record(
    record: Mapping[str, Any],
    *,
    index: int = 1,
    llm_client: Any | None = None,
) -> IssueClassificationResult:
    rows = classify_issue_records(
        [dict(record, comment_id=_extract_comment_id(record, fallback_index=index))],
        llm_client=llm_client,
    )
    if not rows:
        return classify_issue("", sentiment="unknown", comment_id=_extract_comment_id(record, fallback_index=index))
    dataclass_keys = {f.name for f in fields(IssueClassificationResult)}
    payload = {k: rows[0].get(k) for k in dataclass_keys}
    return IssueClassificationResult(**payload)


__all__ = [
    "ISSUE_KEYWORDS",
    "TOPIC_SEVERITY_SCORE_100",
    "IssueClassificationResult",
    "classify_issue",
    "classify_issue_record",
    "classify_issue_records",
]
