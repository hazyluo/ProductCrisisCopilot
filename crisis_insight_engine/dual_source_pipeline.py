from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Sequence

from crisis_insight_engine.nodes.clean_data_node import run_clean_data_node
from crisis_insight_engine.nodes.sentiment_node import run_sentiment_node


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _invoke_llm(client: Any, *, system: str, user: str) -> str:
    if client is None:
        raise RuntimeError("llm client is not configured")
    if hasattr(client, "chat"):
        try:
            return str(client.chat(system=system, user=user))
        except TypeError:
            return str(client.chat(f"{system}\n\n{user}"))
    if callable(client):
        return str(client(system_prompt=system, user_prompt=user))
    raise TypeError("unsupported llm client")


def _parse_json(raw: str) -> Any:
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


def _content(row: Mapping[str, Any]) -> str:
    for key in ("content", "text", "raw_text", "text_clean"):
        text = _safe_str(row.get(key))
        if text:
            return text
    return ""


def _record_id(row: Mapping[str, Any], fallback: int) -> str:
    for key in ("id", "comment_id", "platform_content_id", "review_id"):
        value = _safe_str(row.get(key))
        if value:
            return value
    return str(fallback)


def _platform(row: Mapping[str, Any]) -> str:
    text = _safe_str(row.get("platform")).lower()
    if "tap" in text:
        return "taptap"
    if "微博" in text or "weibo" in text:
        return "weibo"
    url = _safe_str(row.get("url")).lower()
    if "taptap.cn" in url:
        return "taptap"
    if "weibo.com" in url:
        return "weibo"
    return text


def split_sources(records: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    weibo: list[dict[str, Any]] = []
    taptap: list[dict[str, Any]] = []
    for idx, row in enumerate(records, start=1):
        item = dict(row)
        item.setdefault("record_id", _record_id(item, idx))
        platform = _platform(item)
        item["platform"] = platform or _safe_str(item.get("platform"))
        if platform == "taptap":
            taptap.append(item)
        elif platform == "weibo":
            weibo.append(item)
    return weibo, taptap


_TOPIC_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("技术优化", ("优化", "卡顿", "闪退", "发热", "掉帧", "黑屏", "加载", "性能", "帧率")),
    ("自动寻路缺失", ("自动寻路", "寻路", "跑图", "传送", "地图", "赶路")),
    ("装备无保底", ("装备", "保底", "掉落", "刷本", "词条", "毕业")),
    ("战斗难度", ("boss", "BOSS", "打不过", "难度", "数值", "怪好难")),
    ("内容缝合与同质化", ("缝合", "原神", "洛克王国", "同类", "开放世界", "没新意")),
    ("剧情与叙事", ("剧情", "对话", "跳过", "叙事", "文案")),
    ("商业化与付费", ("氪", "战令", "皮肤", "付费", "抽", "充值", "保底")),
)


def canonical_topic(topic: str, detail: str = "") -> str:
    text = f"{_safe_str(topic)} {_safe_str(detail)}"
    for canonical, keys in _TOPIC_ALIASES:
        if any(key.lower() in text.lower() for key in keys):
            return canonical
    return _safe_str(topic) or "其他体验问题"


def fallback_topic(text: str) -> str:
    return canonical_topic("其他体验问题", text)


def _fallback_taptap_structure(row: Mapping[str, Any]) -> dict[str, Any]:
    text = _content(row)
    topic = fallback_topic(text)
    return {
        "positives": [],
        "negatives": [{"topic": topic, "detail": text[:160], "quote": text[:180]}],
        "player_type": "硬核" if len(text) > 300 else "轻度",
        "churn_risk": "已卸载" if "卸载" in text else ("考虑卸载" if any(x in text for x in ("劝退", "不玩", "退坑")) else "继续"),
    }


def extract_taptap_structures(
    records: Sequence[Mapping[str, Any]],
    *,
    llm_client: Any | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    fallback_used: list[str] = []
    review_records = [dict(row) for row in records if _safe_int(row.get("rating")) > 0]

    for idx, row in enumerate(review_records, start=1):
        rid = _record_id(row, idx)
        text = _content(row)
        parsed: Any = None
        if llm_client is not None:
            try:
                raw = _invoke_llm(
                    llm_client,
                    system="你是TapTap长评结构化助手。只输出JSON，不要解释。",
                    user=(
                        "从TapTap评测提取结构化信息。输出格式："
                        '{"positives":[],"negatives":[{"topic":"...","detail":"...","quote":"原文短句"}],'
                        '"player_type":"硬核/轻度/新手","churn_risk":"已卸载/考虑卸载/继续"}\n'
                        f"review={json.dumps({'review_id': rid, 'rating': row.get('rating'), 'content': text}, ensure_ascii=False)}"
                    ),
                )
                parsed = _parse_json(raw)
            except Exception as exc:
                fallback_used.append(f"taptap_structure_llm_error:{type(exc).__name__}")
        else:
            fallback_used.append("taptap_structure_llm_not_configured")

        if not isinstance(parsed, Mapping):
            parsed = _fallback_taptap_structure(row)
        negatives = parsed.get("negatives", [])
        if not isinstance(negatives, list):
            negatives = []
        normalized_negatives: list[dict[str, str]] = []
        for item in negatives:
            if not isinstance(item, Mapping):
                continue
            topic = canonical_topic(_safe_str(item.get("topic")), _safe_str(item.get("detail")))
            detail = _safe_str(item.get("detail"))
            quote = _safe_str(item.get("quote")) or text[:180]
            if topic:
                normalized_negatives.append({"topic": topic, "detail": detail, "quote": quote})
        if not normalized_negatives:
            normalized_negatives = _fallback_taptap_structure(row)["negatives"]
        outputs.append(
            {
                "review_id": rid,
                "rating": row.get("rating"),
                "content": text,
                "positives": parsed.get("positives", []) if isinstance(parsed.get("positives"), list) else [],
                "negatives": normalized_negatives,
                "player_type": _safe_str(parsed.get("player_type")) or "轻度",
                "churn_risk": _safe_str(parsed.get("churn_risk")) or "继续",
            }
        )
    return outputs, {"input_total": len(records), "review_total": len(review_records), "fallback_used": list(dict.fromkeys(fallback_used))}


def merge_taptap_issues(structures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    player_types: dict[str, Counter[str]] = defaultdict(Counter)
    churn: dict[str, Counter[str]] = defaultdict(Counter)
    for row in structures:
        negatives = row.get("negatives", [])
        if not isinstance(negatives, list):
            continue
        seen_topics: set[str] = set()
        for item in negatives:
            if not isinstance(item, Mapping):
                continue
            topic = canonical_topic(_safe_str(item.get("topic")), _safe_str(item.get("detail")))
            if not topic:
                continue
            buckets[topic].append({"quote": _safe_str(item.get("quote")), "detail": _safe_str(item.get("detail"))})
            if topic not in seen_topics:
                player_types[topic][_safe_str(row.get("player_type")) or "未知"] += 1
                churn[topic][_safe_str(row.get("churn_risk")) or "未知"] += 1
                seen_topics.add(topic)

    merged: dict[str, Any] = {}
    for topic, rows in buckets.items():
        quotes = [_safe_str(x.get("quote")) for x in rows if _safe_str(x.get("quote"))]
        details = [_safe_str(x.get("detail")) for x in rows if _safe_str(x.get("detail"))]
        root_cause = details[0] if details else None
        player_solution = _derive_player_solution(topic)
        merged[topic] = {
            "count": len(rows),
            "quotes": list(dict.fromkeys(quotes))[:5],
            "root_cause": root_cause,
            "player_solution": player_solution,
            "player_type": dict(player_types[topic]),
            "churn_risk": dict(churn[topic]),
        }
    return dict(sorted(merged.items(), key=lambda x: x[1]["count"], reverse=True))


def _derive_player_solution(topic: str) -> str:
    if topic == "自动寻路缺失":
        return "降低主线跑图成本：自动寻路、任务追踪、传送点解锁节奏优先调整。"
    if topic == "技术优化":
        return "按机型和场景公开修复排期，优先解决闪退、卡顿、发热和加载问题。"
    if topic == "装备无保底":
        return "明确装备掉落、保底或进度补偿机制，减少无效刷本感。"
    if topic == "战斗难度":
        return "拆分新手/普通/挑战难度，降低早期Boss和数值墙的劝退率。"
    if topic == "内容缝合与同质化":
        return "突出王者IP差异化玩法，减少与原神/洛克王国等同类产品的对比劣势。"
    return "把玩家原声拆成可排期问题单，并补充版本、场景和机型验证。"


def clean_weibo_short_comments(
    records: Sequence[Mapping[str, Any]],
    *,
    llm_client: Any | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cleaned = run_clean_data_node(
        records,
        text_key="content",
        platform_key="platform",
        normalize_platform=True,
        min_length=5,
        deduplicate=True,
        keep_invalid=False,
        cleaning_mode="hierarchical" if llm_client is not None else "basic",
        product_keywords=["王者荣耀世界", "王者世界"],
        llm_client=llm_client,
        llm_max_calls=80,
    )
    kept = [dict(x) for x in cleaned["records"] if _platform(x) == "weibo"]
    return kept, {"clean": cleaned.get("stats", {}), "fallback_used": cleaned.get("fallback_used", [])}


def classify_intensity(text: str, sentiment: str, score: float) -> str:
    if any(x in text for x in ("卸载", "退坑", "投诉", "维权", "诈骗", "骗钱", "不玩了")):
        return "危机信号"
    if sentiment == "negative" and (score >= 0.75 or any(x in text for x in ("垃圾", "恶心", "离谱", "无语", "烂"))):
        return "愤怒"
    return "抱怨"


def _date_key(row: Mapping[str, Any]) -> str:
    raw = _safe_str(row.get("publish_time") or row.get("time") or row.get("created_time") or row.get("crawl_time"))
    if not raw:
        return ""
    if re.fullmatch(r"\d+(\.\d+)?", raw):
        try:
            return datetime.fromtimestamp(float(raw)).date().isoformat()
        except (OSError, ValueError):
            return ""
    match = re.search(r"\d{4}-\d{1,2}-\d{1,2}", raw)
    if match:
        parts = match.group(0).split("-")
        return f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"
    return ""


def extract_weibo_topics(
    records: Sequence[Mapping[str, Any]],
    *,
    llm_client: Any | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    sentiment = run_sentiment_node(records, text_key="content", use_model=True, overwrite=True)
    negative_records = [dict(x) for x in sentiment["records"] if _safe_str(x.get("sentiment")) == "negative"]
    assignments: list[dict[str, Any]] = []
    fallback_used = list(sentiment.get("fallback_used", []))

    for start in range(0, len(negative_records), 15):
        batch = [dict(x) for x in negative_records[start : start + 15]]
        mapped: dict[str, str] = {}
        if llm_client is not None and batch:
            payload = [{"id": _record_id(x, i), "content": _content(x)} for i, x in enumerate(batch, start=start + 1)]
            try:
                raw = _invoke_llm(
                    llm_client,
                    system="你是微博短评论自由分类助手。每条短评论只给1个topic。只输出JSON。",
                    user='输出格式：{"items":[{"id":"...","topic":"..."}]}\n' + json.dumps(payload, ensure_ascii=False),
                )
                parsed = _parse_json(raw)
                items = parsed.get("items", []) if isinstance(parsed, Mapping) else []
                for item in items:
                    if isinstance(item, Mapping):
                        rid = _safe_str(item.get("id"))
                        topic = _safe_str(item.get("topic"))
                        if rid and topic:
                            mapped[rid] = canonical_topic(topic)
            except Exception as exc:
                fallback_used.append(f"weibo_topic_llm_error:{type(exc).__name__}")
        elif batch:
            fallback_used.append("weibo_topic_llm_not_configured")

        for i, row in enumerate(batch, start=start + 1):
            rid = _record_id(row, i)
            text = _content(row)
            topic = mapped.get(rid) or fallback_topic(text)
            intensity = classify_intensity(text, _safe_str(row.get("sentiment")), float(row.get("sentiment_score", 0.0) or 0.0))
            assignments.append(
                {
                    "id": rid,
                    "topic": topic,
                    "content": text,
                    "intensity": intensity,
                    "date": _date_key(row),
                    "sentiment_score": row.get("sentiment_score", ""),
                }
            )

    topics: dict[str, Any] = {}
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in assignments:
        buckets[_safe_str(row.get("topic")) or "其他体验问题"].append(row)
    for topic, rows in buckets.items():
        intensity = Counter(_safe_str(x.get("intensity")) for x in rows)
        by_date = Counter(_safe_str(x.get("date")) for x in rows if _safe_str(x.get("date")))
        trend = "日期不足"
        if by_date:
            day, count = by_date.most_common(1)[0]
            trend = f"{day}激增" if count >= max(2, len(rows) * 0.4) else f"{day}最高"
        topics[topic] = {"count": len(rows), "intensity": dict(intensity), "trend": trend}
    return dict(sorted(topics.items(), key=lambda x: x[1]["count"], reverse=True)), assignments, {
        "input_total": len(records),
        "negative_total": len(negative_records),
        "sentiment": sentiment.get("stats", {}),
        "fallback_used": list(dict.fromkeys(fallback_used)),
    }


def fuzzy_match(issue: str, candidates: Sequence[str], *, threshold: float = 0.58) -> str | None:
    issue_topic = canonical_topic(issue)
    if issue_topic in candidates:
        return issue_topic
    best = None
    best_score = 0.0
    for candidate in candidates:
        score = SequenceMatcher(None, issue_topic, candidate).ratio()
        if score > best_score:
            best = candidate
            best_score = score
    return best if best and best_score >= threshold else None


def merge_sources(weibo_topics: Mapping[str, Any], taptap_issues: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for topic, data in weibo_topics.items():
        merged[topic] = {
            "weibo_count": _safe_int(data.get("count")),
            "intensity": dict(data.get("intensity", {})) if isinstance(data.get("intensity"), Mapping) else {},
            "trend": _safe_str(data.get("trend")),
            "taptap_count": 0,
            "quotes": [],
            "root_cause": None,
            "player_solution": None,
        }

    for issue, data in taptap_issues.items():
        matched = fuzzy_match(issue, list(merged.keys()))
        target = matched or issue
        if target not in merged:
            merged[target] = {
                "weibo_count": 0,
                "taptap_count": _safe_int(data.get("count")),
                "quotes": list(data.get("quotes", [])) if isinstance(data.get("quotes"), list) else [],
                "root_cause": data.get("root_cause"),
                "player_solution": data.get("player_solution"),
                "note": "深度玩家发现，微博尚未发酵",
            }
            continue
        merged[target]["taptap_count"] = _safe_int(data.get("count"))
        merged[target]["quotes"] = list(data.get("quotes", [])) if isinstance(data.get("quotes"), list) else []
        merged[target]["root_cause"] = data.get("root_cause")
        merged[target]["player_solution"] = data.get("player_solution")
    return dict(sorted(merged.items(), key=lambda x: (x[1].get("weibo_count", 0), x[1].get("taptap_count", 0)), reverse=True))


def render_report(product_name: str, merged: Mapping[str, Any], stats: Mapping[str, Any]) -> str:
    lines = [
        f"# 《{product_name or '产品'} 双源负面反馈报告》",
        "",
        "## 一. PIPELINE",
        "1. 微博短评论：清洗（LLM判断category）-> 本地情感识别 -> LLM每批15条自由分类 -> topic量/强度/趋势",
        "2. TapTap评测：逐条LLM结构化JSON -> 代码按topic合并count/quotes/root_cause/player_solution",
        "3. 报告前代码对齐：微博提供量，TapTap补充根因、原声和玩家解决建议；不使用LLM合并topic",
        "",
        "## 二. 数据概况",
        f"- 微博输入：{stats.get('weibo_input', 0)} 条；微博负面：{stats.get('weibo_negative', 0)} 条",
        f"- TapTap输入：{stats.get('taptap_input', 0)} 条；TapTap评测：{stats.get('taptap_reviews', 0)} 条",
        "",
        "## 三. 对齐后的核心问题",
    ]
    if not merged:
        lines.append("暂无可报告问题。")
    for idx, (topic, data) in enumerate(merged.items(), start=1):
        lines.extend(
            [
                "",
                f"### {idx}. {topic}",
                f"- 微博量：{data.get('weibo_count', 0)} 条",
                f"- TapTap深度评测：{data.get('taptap_count', 0)} 条",
                f"- 强度：{json.dumps(data.get('intensity', {}), ensure_ascii=False)}",
                f"- 趋势：{data.get('trend') or data.get('note') or '无'}",
            ]
        )
        if data.get("root_cause"):
            lines.append(f"- 根因：{data.get('root_cause')}")
        if data.get("player_solution"):
            lines.append(f"- 玩家解决建议：{data.get('player_solution')}")
        quotes = data.get("quotes", [])
        if isinstance(quotes, list) and quotes:
            lines.append(f"- 代表原声：{quotes[0]}")
    return "\n".join(lines)


def write_assignments_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = ["source", "id", "topic", "intensity", "date", "content"]
    with target.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    return str(target)


def run_dual_source_pipeline(
    records: Sequence[Mapping[str, Any]],
    *,
    product_name: str = "",
    llm_client: Any | None = None,
    report_output: str | Path = "report_engine/outputs/pipeline_report.md",
    assignments_output: str | Path = "data/topic_assignments.csv",
    merged_output: str | Path = "data/merged_sources.json",
) -> dict[str, Any]:
    weibo_raw, taptap_raw = split_sources(records)
    weibo_clean, weibo_clean_stats = clean_weibo_short_comments(weibo_raw, llm_client=llm_client)
    weibo_topics, weibo_assignments, weibo_topic_stats = extract_weibo_topics(weibo_clean, llm_client=llm_client)
    taptap_structures, taptap_stats = extract_taptap_structures(taptap_raw, llm_client=llm_client)
    taptap_issues = merge_taptap_issues(taptap_structures)
    merged = merge_sources(weibo_topics, taptap_issues)

    stats = {
        "weibo_input": len(weibo_raw),
        "weibo_clean": len(weibo_clean),
        "weibo_negative": weibo_topic_stats.get("negative_total", 0),
        "taptap_input": len(taptap_raw),
        "taptap_reviews": taptap_stats.get("review_total", 0),
        "weibo_clean_stats": weibo_clean_stats,
        "weibo_topic_stats": weibo_topic_stats,
        "taptap_stats": taptap_stats,
    }
    report_text = render_report(product_name, merged, stats)

    report_path = Path(report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8-sig")
    assignment_rows = [{**row, "source": "weibo"} for row in weibo_assignments]
    assignments_path = write_assignments_csv(assignment_rows, assignments_output)
    merged_path = Path(merged_output)
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    merged_path.write_text(
        json.dumps(
            {
                "weibo_topics": weibo_topics,
                "taptap_issues": taptap_issues,
                "merged": merged,
                "taptap_structures": taptap_structures,
                "stats": stats,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    fallback_used = []
    fallback_used.extend(weibo_clean_stats.get("fallback_used", []))
    fallback_used.extend(weibo_topic_stats.get("fallback_used", []))
    fallback_used.extend(taptap_stats.get("fallback_used", []))
    return {
        "report_text": report_text,
        "report_output": str(report_path),
        "assignments_output": assignments_path,
        "merged_output": str(merged_path),
        "weibo_topics": weibo_topics,
        "taptap_issues": taptap_issues,
        "merged": merged,
        "stats": stats,
        "fallback_used": list(dict.fromkeys(fallback_used)),
    }


__all__ = ["run_dual_source_pipeline", "merge_sources", "fuzzy_match"]
