"""arXiv Atom XML 解析（§2 Stage 1 元数据提取）。

必须处理的边界（§17）：标题含换行、作者列表、老式 ID、缺摘要、缺 comment、多分类。
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from xml.etree import ElementTree as ET

from .dedup import parse_arxiv_id

logger = logging.getLogger(__name__)

ATOM_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"
OPENSEARCH_NS = "http://a9.com/-/spec/opensearch/1.1/"

_ATOM = f"{{{ATOM_NS}}}"
_ARXIV = f"{{{ARXIV_NS}}}"
_OS = f"{{{OPENSEARCH_NS}}}"


class ParseError(Exception):
    """arXiv 返回格式变化或响应不是合法 Atom（§12：标记查询 FAILED，不覆盖历史数据）。"""


def fold_whitespace(text: str | None) -> str:
    """折叠内部换行与多余空格（arXiv 会在标题与摘要中插入换行）。"""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def to_utc_iso(text: str | None) -> str:
    """把 arXiv 的 ISO8601 时间转成 UTC `YYYY-MM-DDTHH:MM:SSZ`。"""
    if not text:
        return ""
    raw = text.strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        logger.warning("无法解析的时间字段：%r", text)
        return raw
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class PaperRecord:
    arxiv_id_base: str
    version: int
    title: str
    authors: list[str]
    abstract: str
    primary_category: str
    categories: list[str]
    submitted_date: str
    updated_date: str
    pdf_url: str
    abs_url: str
    comment: str | None = None
    source: str = "arxiv"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedFeed:
    entries: list[PaperRecord] = field(default_factory=list)
    total_results: int = 0
    start_index: int = 0
    items_per_page: int = 0


def _text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return fold_whitespace(element.text)


def _https(url: str) -> str:
    return url.replace("http://arxiv.org/", "https://arxiv.org/", 1) if url else ""


def parse_entry(entry: ET.Element) -> PaperRecord:
    raw_id = _text(entry.find(f"{_ATOM}id"))
    arxiv_id_base, version = parse_arxiv_id(raw_id)

    title = _text(entry.find(f"{_ATOM}title"))
    abstract = _text(entry.find(f"{_ATOM}summary"))

    authors = [
        fold_whitespace(name.text)
        for name in entry.findall(f"{_ATOM}author/{_ATOM}name")
        if fold_whitespace(name.text)
    ]

    categories = [
        term for term in (c.get("term") for c in entry.findall(f"{_ATOM}category")) if term
    ]
    primary_el = entry.find(f"{_ARXIV}primary_category")
    primary_category = (primary_el.get("term") if primary_el is not None else None) or (
        categories[0] if categories else ""
    )

    pdf_url = ""
    for link in entry.findall(f"{_ATOM}link"):
        if link.get("title") == "pdf":
            pdf_url = _https(link.get("href") or "")
            break
    if not pdf_url:
        # 防御性兜底：按 arXiv 约定构造
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id_base}"

    comment_el = entry.find(f"{_ARXIV}comment")
    comment = fold_whitespace(comment_el.text) if comment_el is not None else None

    return PaperRecord(
        arxiv_id_base=arxiv_id_base,
        version=version,
        title=title,
        authors=authors,
        abstract=abstract,
        primary_category=primary_category,
        categories=categories,
        submitted_date=to_utc_iso(_text(entry.find(f"{_ATOM}published"))),
        updated_date=to_utc_iso(_text(entry.find(f"{_ATOM}updated"))),
        pdf_url=pdf_url,
        abs_url=_https(raw_id),
        comment=comment or None,
    )


def parse_atom(xml_text: str) -> ParsedFeed:
    """解析 arXiv Atom 响应。格式异常抛 ParseError。"""
    if not xml_text or not xml_text.strip():
        raise ParseError("空响应")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ParseError(f"XML 解析失败：{exc}") from exc

    if root.tag != f"{_ATOM}feed":
        raise ParseError(f"根元素不是 Atom feed：{root.tag}")

    total_el = root.find(f"{_OS}totalResults")
    start_el = root.find(f"{_OS}startIndex")
    per_page_el = root.find(f"{_OS}itemsPerPage")

    def to_int(el: ET.Element | None, default: int = 0) -> int:
        if el is None or not (el.text or "").strip():
            return default
        try:
            return int(el.text.strip())
        except ValueError:
            return default

    feed = ParsedFeed(
        total_results=to_int(total_el),
        start_index=to_int(start_el),
        items_per_page=to_int(per_page_el),
    )

    entries = root.findall(f"{_ATOM}entry")
    for entry in entries:
        try:
            feed.entries.append(parse_entry(entry))
        except Exception as exc:  # 单条解析失败不应让整个查询失败
            logger.warning("跳过无法解析的 entry：%s", exc)

    if feed.total_results == 0 and not entries and total_el is None:
        raise ParseError("响应缺少 opensearch:totalResults，疑似 arXiv 返回格式变化")

    return feed
