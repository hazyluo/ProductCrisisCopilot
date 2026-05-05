from __future__ import annotations

from datetime import datetime, timezone
import html
from html.parser import HTMLParser
import json
import re
from typing import Any, Mapping
from urllib.parse import quote, urlencode, urljoin
from urllib.request import Request, urlopen

from schema.comment_schema import Comment, ContentType


REVIEW_URL_TEMPLATE = "https://www.taptap.cn/app/{app_id}/review"
REVIEW_DETAIL_API_URL = "https://www.taptap.cn/webapiv2/review/v2/detail"
REVIEW_COMMENT_API_URL = "https://www.taptap.cn/webapiv2/review-comment/v1/by-review"


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        return default


def _parse_datetime(value: Any) -> datetime | None:
    text = _safe_str(value)
    if not text:
        return None
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        number = float(text)
        seconds = number / 1000.0 if abs(number) >= 1e12 else number
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _walk_json(value: Any):
    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def _first_text(row: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = _safe_str(row.get(key))
        if value:
            return html.unescape(re.sub(r"<[^>]+>", "", value)).strip()
    return ""


def _extract_reviews_from_json(data: Any, *, app_id: str, source_url: str) -> list[Comment]:
    comments: list[Comment] = []
    seen: set[str] = set()
    for row in _walk_json(data):
        content = _first_text(row, ("content", "body", "text", "description", "message"))
        if len(content) < 2:
            continue
        if not any(key in row for key in ("rating", "score", "vote_count", "likes", "created_time", "createdAt", "author")):
            continue
        review_id = _safe_str(row.get("id") or row.get("review_id") or row.get("comment_id"))
        identity = review_id or content[:80]
        if identity in seen:
            continue
        seen.add(identity)
        rating = _safe_int(row.get("rating") or row.get("score") or row.get("star"))
        if rating and rating > 3:
            continue
        comments.append(
            Comment(
                id=review_id or None,
                platform_content_id=review_id or app_id,
                content=content,
                platform="taptap",
                content_type=ContentType.COMMENT,
                rating=rating or None,
                author_nickname=_author_name(row) or None,
                publish_time=_parse_datetime(
                    row.get("created_time")
                    or row.get("createdAt")
                    or row.get("created_at")
                    or row.get("update_time")
                ),
                crawl_time=datetime.now(tz=timezone.utc),
                likes=_safe_int(row.get("vote_count") or row.get("likes") or row.get("up")),
                comment_count=_safe_int(row.get("reply_count") or row.get("comments")),
                url=source_url,
                source_keyword=app_id,
                is_valid=True,
            )
        )
    return comments


def _extract_json_candidates(page: str) -> list[Any]:
    candidates: list[Any] = []
    next_match = re.search(
        r'<script[^>]+id=["\']__NEXT_DATA__["\'][^>]*>(?P<json>.*?)</script>',
        page,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if next_match:
        try:
            candidates.append(json.loads(html.unescape(next_match.group("json"))))
        except json.JSONDecodeError:
            pass

    for match in re.finditer(r'<script[^>]*type=["\']application/json["\'][^>]*>(.*?)</script>', page, re.DOTALL | re.IGNORECASE):
        try:
            candidates.append(json.loads(html.unescape(match.group(1))))
        except json.JSONDecodeError:
            continue
    return candidates


def _author_name(row: Mapping[str, Any]) -> str:
    author = row.get("author") if isinstance(row.get("author"), Mapping) else {}
    return _safe_str(
        row.get("nickname")
        or row.get("user_name")
        or row.get("username")
        or (author or {}).get("name")
        or (author or {}).get("nickname")
    )


def _extract_review_comments_from_json(data: Mapping[str, Any], *, review_id: str, source_url: str) -> list[Comment]:
    payload = data.get("data") if isinstance(data.get("data"), Mapping) else {}
    rows = payload.get("list") if isinstance(payload.get("list"), list) else []
    comments: list[Comment] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("is_official") is True:
            continue
        contents = row.get("contents") if isinstance(row.get("contents"), Mapping) else {}
        content = _safe_str(contents.get("raw_text") or contents.get("text") or row.get("content") or row.get("text"))
        if not content:
            continue
        comment_id = _safe_str(row.get("id") or row.get("comment_id"))
        comments.append(
            Comment(
                id=comment_id or None,
                platform_content_id=review_id,
                content=content,
                platform="taptap",
                content_type=ContentType.COMMENT,
                rating=None,
                author_nickname=_author_name(row) or None,
                publish_time=_parse_datetime(row.get("created_time") or row.get("createdAt") or row.get("created_at")),
                crawl_time=datetime.now(tz=timezone.utc),
                likes=_safe_int(row.get("ups") or row.get("likes") or row.get("vote_count")),
                comment_count=0,
                url=source_url,
                source_keyword=review_id,
                is_valid=True,
            )
        )
    return comments


def _extract_review_detail_from_json(data: Mapping[str, Any], *, review_id: str, source_url: str) -> Comment | None:
    payload = data.get("data") if isinstance(data.get("data"), Mapping) else {}
    review = payload.get("review") if isinstance(payload.get("review"), Mapping) else None
    moment = payload.get("moment") if isinstance(payload.get("moment"), Mapping) else {}
    if review is None and isinstance(moment.get("review"), Mapping):
        review = moment.get("review")
    if not isinstance(review, Mapping):
        return None

    contents = review.get("contents") if isinstance(review.get("contents"), Mapping) else {}
    content = _safe_str(contents.get("raw_text") or contents.get("text") or review.get("content") or review.get("text"))
    if not content:
        return None

    stat = review.get("stat") if isinstance(review.get("stat"), Mapping) else {}
    author = moment.get("author") if isinstance(moment.get("author"), Mapping) else {}
    user = author.get("user") if isinstance(author.get("user"), Mapping) else {}
    app = payload.get("app") if isinstance(payload.get("app"), Mapping) else {}
    app_id = _safe_str(app.get("id"))
    actual_review_id = _safe_str(review.get("id") or review_id)

    return Comment(
        id=actual_review_id or review_id,
        platform_content_id=app_id or actual_review_id or review_id,
        content=content,
        platform="taptap",
        content_type=ContentType.COMMENT,
        rating=_safe_int(review.get("score") or review.get("rating")) or None,
        author_nickname=_safe_str(user.get("name") or _author_name(review)) or None,
        publish_time=_parse_datetime(
            moment.get("publish_time")
            or moment.get("created_time")
            or review.get("created_time")
            or review.get("createdAt")
            or review.get("created_at")
        ),
        crawl_time=datetime.now(tz=timezone.utc),
        likes=_safe_int(stat.get("ups") or review.get("ups") or review.get("likes")),
        comment_count=_safe_int(stat.get("comments") or review.get("comments") or review.get("comment_count")),
        url=source_url,
        source_keyword=app_id or review_id,
        is_valid=True,
    )


def _taptap_xua(*, app_id: str | None = None, review_id: str | None = None) -> str:
    vid = _safe_str(app_id) or _safe_str(review_id)
    return urlencode(
        {
            "V": "1",
            "PN": "WebApp",
            "LANG": "zh_CN",
            "VN_CODE": "102",
            "LOC": "CN",
            "PLT": "PC",
            "DS": "Android",
            "UID": "00000000-0000-4000-8000-000000000000",
            "OS": "Windows",
            "OSV": "10",
            "VID": vid,
            "DT": "PC",
        }
    )


def _with_xua(url: str, xua: str) -> str:
    if "X-UA=" in url:
        return url
    joiner = "&" if "?" in url else "?"
    return f"{url}{joiner}X-UA={quote(xua, safe='')}"


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.lines: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = re.sub(r"\s+", " ", html.unescape(data)).strip()
        if text:
            self.lines.append(text)


_HTML_REVIEW_STOPWORDS: tuple[str, ...] = (
    "TapTap",
    "扫码",
    "隐私政策",
    "用户协议",
    "详细信息",
    "为游戏打个分",
    "写评价",
    "全部评价",
    "全部平台",
    "近期趋势",
    "论坛",
    "分享你的游戏感受",
    "官方入驻",
    "安卓",
    "iOS",
    "切换平台数据",
    "当前版本",
    "供应商",
    "开发者",
    "权限",
    "GameJam",
    "TapSight",
    "ICP",
    "备案",
    "网文",
    "增值电信",
    "广播电视",
    "许可证",
    "网信算备",
    "算法",
    "易玩",
    "公司地址",
    "注册地址",
    "投诉举报",
    "kefu@",
    "灵石路",
    "紫星路",
    "©",
)

_HTML_REVIEW_HINTS: tuple[str, ...] = (
    "游戏",
    "玩",
    "体验",
    "剧情",
    "任务",
    "版本",
    "更新",
    "登录",
    "下载",
    "服务器",
    "客服",
    "充值",
    "退款",
    "画质",
    "建模",
    "优化",
    "跑图",
    "寻路",
    "boss",
    "Boss",
    "副本",
    "抽卡",
    "角色",
    "装备",
    "技能",
    "不好",
    "差",
    "烂",
    "垃圾",
    "卡",
    "闪退",
    "bug",
    "Bug",
    "BUG",
    "氪",
    "肝",
    "难",
    "无聊",
    "劝退",
    "失望",
    "恶心",
    "问题",
)


def _chinese_char_count(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def _looks_like_review_text(text: str) -> bool:
    if len(text) < 8 or len(text) > 2000:
        return False
    if _chinese_char_count(text) < 8:
        return False
    if any(word in text for word in _HTML_REVIEW_STOPWORDS):
        return False
    if re.search(r"[\w.+-]+@[\w.-]+\.\w+", text):
        return False
    if re.search(r"(沪|京|粤|浙|苏|津|冀|豫|川|渝|闽|鲁|皖|湘|鄂|赣|陕|晋|辽|吉|黑|桂|琼|云|贵|甘|青|宁|新)\s*[A-Z]?\d", text):
        return False
    if re.search(r"(路|街|号|室).{0,8}(楼|室|座|号)", text) and not any(word in text for word in _HTML_REVIEW_HINTS):
        return False
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return False
    if re.fullmatch(r"\d{4}[/-]\d{1,2}[/-]\d{1,2}", text):
        return False
    if text.startswith("来自 ") or text.startswith("修改于 "):
        return False
    if not any(word in text for word in _HTML_REVIEW_HINTS):
        return False
    return True


def _extract_reviews_from_html(page: str, *, app_id: str, source_url: str) -> list[Comment]:
    parser = _VisibleTextParser()
    parser.feed(page)
    comments: list[Comment] = []
    seen: set[str] = set()
    for idx, line in enumerate(parser.lines, start=1):
        content = line.strip()
        if not _looks_like_review_text(content):
            continue
        key = content[:120]
        if key in seen:
            continue
        seen.add(key)
        comments.append(
            Comment(
                id=f"html_{idx}",
                platform_content_id=f"{app_id}_html_{idx}",
                content=content,
                platform="taptap",
                content_type=ContentType.COMMENT,
                rating=None,
                crawl_time=datetime.now(tz=timezone.utc),
                url=source_url,
                source_keyword=app_id,
                is_valid=True,
            )
        )
    return comments


class TapTapReviewClient:
    def __init__(self, *, timeout_seconds: int = 30, user_agent: str | None = None) -> None:
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent or (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )

    def review_url(self, app_id: str) -> str:
        app = _safe_str(app_id)
        if not app:
            raise ValueError("TapTap app_id is required")
        return REVIEW_URL_TEMPLATE.format(app_id=app)

    def fetch_reviews(self, app_id: str, *, limit: int = 200) -> tuple[list[Comment], dict[str, Any]]:
        url = self.review_url(app_id)
        request = Request(url, headers={"User-Agent": self.user_agent, "Accept": "text/html,application/xhtml+xml"})
        with urlopen(request, timeout=self.timeout_seconds) as response:
            raw = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
        page = raw.decode(charset, errors="replace")

        comments: list[Comment] = []
        parser_used = "embedded_json"
        for data in _extract_json_candidates(page):
            comments.extend(_extract_reviews_from_json(data, app_id=_safe_str(app_id), source_url=url))
            if len(comments) >= limit:
                break
        if not comments:
            comments = _extract_reviews_from_html(page, app_id=_safe_str(app_id), source_url=url)
            parser_used = "html_text"

        comments = comments[: max(0, int(limit))]
        stats = {
            "source": "taptap_review_page",
            "url": url,
            "returned": len(comments),
            "rating_filter": "1-3",
            "parser": parser_used,
        }
        return comments, stats

    def fetch_review_detail(
        self,
        review_id: str,
        *,
        app_id: str | None = None,
    ) -> tuple[list[Comment], dict[str, Any]]:
        review = _safe_str(review_id)
        if not review:
            raise ValueError("TapTap review_id is required")

        xua = _taptap_xua(app_id=app_id, review_id=review)
        query = urlencode({"id": review})
        url = _with_xua(f"{REVIEW_DETAIL_API_URL}?{query}", xua)
        request = Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json,text/plain,*/*",
                "Referer": f"https://www.taptap.cn/review/{review}",
            },
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            raw = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
        data = json.loads(raw.decode(charset, errors="replace"))
        comment = _extract_review_detail_from_json(data, review_id=review, source_url=url) if isinstance(data, Mapping) else None
        comments = [comment] if comment is not None else []
        stats = {
            "source": "taptap_review_detail_api",
            "review_id": review,
            "app_id": _safe_str(app_id) or (comments[0].platform_content_id if comments else None),
            "returned": len(comments),
            "rating_filter": "none; single review detail keeps its exposed score",
            "parser": "review_detail_api",
        }
        return comments, stats

    def fetch_review_comments(
        self,
        review_id: str,
        *,
        app_id: str | None = None,
        limit: int = 200,
    ) -> tuple[list[Comment], dict[str, Any]]:
        review = _safe_str(review_id)
        if not review:
            raise ValueError("TapTap review_id is required")

        xua = _taptap_xua(app_id=app_id, review_id=review)
        query = urlencode(
            {
                "review_id": review,
                "show_top": "true",
                "regulate_all": "false",
                "order": "asc",
            }
        )
        url = _with_xua(f"{REVIEW_COMMENT_API_URL}?{query}", xua)
        comments: list[Comment] = []
        pages = 0
        total: int | None = None

        while url and len(comments) < max(0, int(limit)):
            pages += 1
            request = Request(
                url,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "application/json,text/plain,*/*",
                    "Referer": "https://www.taptap.cn/",
                },
            )
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read()
                charset = response.headers.get_content_charset() or "utf-8"
            data = json.loads(raw.decode(charset, errors="replace"))
            if not isinstance(data, Mapping):
                break

            batch = _extract_review_comments_from_json(data, review_id=review, source_url=url)
            comments.extend(batch)
            payload = data.get("data") if isinstance(data.get("data"), Mapping) else {}
            total = _safe_int(payload.get("total"), default=0) or total
            next_page = _safe_str(payload.get("next_page"))
            if not next_page:
                break
            url = _with_xua(urljoin(REVIEW_COMMENT_API_URL, next_page), xua)

        comments = comments[: max(0, int(limit))]
        stats = {
            "source": "taptap_review_comment_api",
            "review_id": review,
            "app_id": _safe_str(app_id) or None,
            "returned": len(comments),
            "total": total,
            "pages": pages,
            "rating_filter": "none; review comments do not expose rating",
            "parser": "review_comment_api",
        }
        return comments, stats


def fetch_taptap_reviews(app_id: str, *, limit: int = 200) -> tuple[list[Comment], dict[str, Any]]:
    return TapTapReviewClient().fetch_reviews(app_id, limit=limit)
