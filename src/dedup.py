"""归一与合并（§2 Stage 2）。

arXiv 是唯一数据源，去重逻辑比多源场景简单，但必须处理三种重复：
1. 同一论文被多个查询命中 → 以 arxiv_id_base 为唯一键，命中多次只保留一条，
   matched_queries / matched_keywords 累积。
2. 同一论文的新版本（v1 → v2）→ 摘要 hash 变化则重新评分，未变则不重评、不重下。
3. 老式 ID 与新式 ID 混用 → 老式 ID 整体作为一个 arxiv_id_base，不做跨形式匹配，
   标题归一作为兜底键。
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Mapping

from .storage import Storage, json_dumps, json_loads

logger = logging.getLogger(__name__)

# 新式 ID：2401.12345 / 2401.12345v2
_NEW_ID_RE = re.compile(r"^(\d{4}\.\d{4,5})(?:v(\d+))?$")
# 老式 ID：cs/0101001 / cond-mat/0702661 / hep-ex/0307015v2
_OLD_ID_RE = re.compile(r"^([a-zA-Z][a-zA-Z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v(\d+))?$")

_ID_PREFIXES = (
    "http://arxiv.org/abs/",
    "https://arxiv.org/abs/",
    "http://arxiv.org/pdf/",
    "https://arxiv.org/pdf/",
    "arXiv:",
    "arxiv:",
)

TITLE_SIMILARITY_THRESHOLD = 0.7


def parse_arxiv_id(raw_id: str) -> tuple[str, int]:
    """把 arXiv ID 归一为 (arxiv_id_base, version)。

    - `arXiv:2401.12345v2` → ("2401.12345", 2)
    - `http://arxiv.org/abs/cs/0101001` → ("cs/0101001", 1)（无版本号记 1）
    - 无法解析时返回 (去前缀后的原文, 1)，由调用方记录警告。
    """
    text = (raw_id or "").strip()
    for prefix in _ID_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    text = text.strip().rstrip("/")
    if text.endswith(".pdf"):
        text = text[: -len(".pdf")]

    match = _NEW_ID_RE.match(text) or _OLD_ID_RE.match(text)
    if match:
        base = match.group(1)
        version = int(match.group(2)) if match.group(2) else 1
        return base, version
    logger.warning("无法解析的 arXiv ID：%r，按原样作为 arxiv_id_base", raw_id)
    return text, 1


def normalize_title(title: str) -> str:
    """标题归一化（§2 Stage 2）：转小写 → 去掉所有非字母数字字符 → 连续空白折叠 → 去首尾空白。

    实现说明：字母数字之外的分隔符（含连字符、标点）全部删除，空白保留为分隔符，
    否则"连续空白折叠"这一步没有意义。
    """
    lowered = (title or "").lower()
    alnum_only = re.sub(r"[^a-z0-9\s]", "", lowered)
    return re.sub(r"\s+", " ", alnum_only).strip()


def title_similarity(title_a: str, title_b: str) -> float:
    """两个标题归一化后的相似度（0～1），用于 §2 的"标题差异极大"判定。"""
    return SequenceMatcher(None, normalize_title(title_a), normalize_title(title_b)).ratio()


def abstract_hash(abstract: str) -> str:
    """摘要内容 hash（§8.1：用于判断内容是否变化）。空白已折叠，hash 稳定。"""
    folded = re.sub(r"\s+", " ", abstract or "").strip()
    return hashlib.sha256(folded.encode("utf-8")).hexdigest()


@dataclass
class MergeOutcome:
    paper_id: int
    is_new: bool
    version_updated: bool = False
    abstract_changed: bool = False
    title_conflict: bool = False
    matched_queries_added: tuple[str, ...] = ()

    @property
    def needs_rescore(self) -> bool:
        """摘要变化 → 需要重新评分；摘要未变 → 不重新评分、不重新下载。"""
        return self.is_new or self.abstract_changed


def merge_record(
    storage: Storage,
    record: Mapping[str, Any],
    run_id: str,
    query_ids: tuple[str, ...],
    keyword_hits: list[dict[str, Any]],
) -> MergeOutcome:
    """把一条抓取记录合并进数据库，返回合并结果。

    record 需要包含：arxiv_id_base, version, title, authors, abstract, primary_category,
    categories, submitted_date, updated_date, abs_url, pdf_url, comment。
    """
    arxiv_id_base = record["arxiv_id_base"]
    title = record["title"]
    normalized = normalize_title(title)
    new_hash = abstract_hash(record.get("abstract") or "")

    existing = storage.get_paper_by_arxiv_id(arxiv_id_base)

    if existing is None:
        # 标题归一作为兜底键：标题相同但 ID 不同 → 不做跨形式匹配，只警告
        same_title = storage.execute(
            "SELECT paper_id, arxiv_id_base, title FROM papers WHERE normalized_title = ?",
            (normalized,),
        ).fetchone()
        if same_title is not None:
            logger.warning(
                "标题归一命中但 arXiv ID 不同，保守处理不合并：已有 %s(%s) / 新抓取 %s",
                same_title["arxiv_id_base"],
                same_title["paper_id"],
                arxiv_id_base,
            )
            return MergeOutcome(
                paper_id=int(same_title["paper_id"]),
                is_new=False,
                title_conflict=True,
            )

        paper_id = storage.insert_paper(
            {
                "arxiv_id_base": arxiv_id_base,
                "version": record.get("version"),
                "title": title,
                "normalized_title": normalized,
                "authors": json_dumps(record.get("authors") or []),
                "abstract": record.get("abstract") or "",
                "abstract_hash": new_hash,
                "primary_category": record.get("primary_category"),
                "categories": json_dumps(record.get("categories") or []),
                "submitted_date": record.get("submitted_date"),
                "updated_date": record.get("updated_date"),
                "abs_url": record.get("abs_url"),
                "pdf_url": record.get("pdf_url"),
                "comment": record.get("comment"),
                "source": "arxiv",
                "discovered_run_id": run_id,
                "matched_queries": json_dumps(list(query_ids)),
                "matched_keywords": json_dumps(keyword_hits),
            }
        )
        return MergeOutcome(
            paper_id=paper_id,
            is_new=True,
            matched_queries_added=tuple(query_ids),
        )

    paper_id = int(existing["paper_id"])

    # §2 冲突处理：ID 命中但标题差异极大 → 不覆盖，只警告，交人工判断
    similarity = title_similarity(existing["title"], title)
    if similarity < TITLE_SIMILARITY_THRESHOLD:
        logger.warning(
            "arXiv ID %s 命中但标题差异极大（相似度 %.2f < %.1f），不覆盖已有记录，交人工判断。"
            "已有标题：%r；新抓取标题：%r",
            arxiv_id_base,
            similarity,
            TITLE_SIMILARITY_THRESHOLD,
            existing["title"],
            title,
        )
        return MergeOutcome(paper_id=paper_id, is_new=False, title_conflict=True)

    outcome = MergeOutcome(paper_id=paper_id, is_new=False)

    new_version = int(record.get("version") or 1)
    old_version = int(existing["version"] or 1)
    if new_version > old_version:
        outcome.version_updated = True
        fields: dict[str, Any] = {
            "version": new_version,
            "updated_date": record.get("updated_date"),
            "title": title,
            "normalized_title": normalized,
        }
        if new_hash != (existing["abstract_hash"] or ""):
            outcome.abstract_changed = True
            fields["abstract"] = record.get("abstract") or ""
            fields["abstract_hash"] = new_hash
            fields["authors"] = json_dumps(record.get("authors") or [])
            fields["primary_category"] = record.get("primary_category")
            fields["categories"] = json_dumps(record.get("categories") or [])
            fields["pdf_url"] = record.get("pdf_url")
            fields["comment"] = record.get("comment")
        storage.update_paper_fields(paper_id, fields)
        if outcome.abstract_changed:
            # 摘要变化 → 重新评分（旧分数保留在 scoring_history）；并提示人工复核
            storage.add_review_reason(paper_id, "abstract_changed")
            logger.info(
                "论文 %s 版本 v%d → v%d 且摘要变化，标记重新评分", arxiv_id_base, old_version, new_version
            )
        else:
            logger.info(
                "论文 %s 版本 v%d → v%d 但摘要未变，不重新评分、不重新下载",
                arxiv_id_base,
                old_version,
                new_version,
            )

    storage.merge_matched(paper_id, query_ids, keyword_hits)
    outcome.matched_queries_added = tuple(
        q for q in query_ids if q not in json_loads(existing["matched_queries"], [])
    )
    return outcome
