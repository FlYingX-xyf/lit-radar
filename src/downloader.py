"""PDF 下载（§9.1–§9.3）。

硬性约束：
- 单连接、不并发，间隔 ≥ 1 秒（走 arxiv_client 的 PdfFetcher，共用全局锁与冷却期）
- 下载到 `.part` 临时文件，**校验通过后才改名**
- 目标已存在且 SHA256 一致 → 跳过，标记 `SKIPPED_IDENTICAL`
- 目标已存在但 SHA256 不一致 → **不覆盖**，新文件追加 `_{paper_id}` 后缀
- 校验失败只删除**本次 run 自己生成的** `.part`（路径必须在 `01_Inbox/` 内且带本次 run_id 前缀）
- 失败时保留元数据与评分，标记 `DOWNLOAD_FAILED`，`attempt_count` 递增
"""

from __future__ import annotations

import logging
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from . import config as cfg
from .arxiv_client import PdfFetcher, PdfFetchError
from .fileops import relative_to_project, sha256_of
from .storage import Storage

logger = logging.getLogger(__name__)

STOPWORDS = frozenset(
    {"a", "an", "the", "of", "for", "and", "or", "in", "on", "with", "to", "from", "by"}
)
MAX_SURNAME_CHARS = 20
MAX_SHORT_TITLE_CHARS = 60
MAX_FILENAME_CHARS = 200
PDF_MAGIC = b"%PDF-"


class DownloadError(Exception):
    """下载阶段无法继续（如磁盘空间不足）。"""


@dataclass
class DownloadOutcome:
    status: str  # SUCCESS / FAILED / SKIPPED_IDENTICAL
    file_path: str | None = None
    sha256: str | None = None
    file_size: int = 0
    arxiv_version: int = 0
    attempt_count: int = 0
    duration_ms: int = 0
    error: str = ""


# ---------------------------------------------------------------- 文件命名（§9.2）


def _to_ascii(text: str) -> str:
    """转 ASCII：可转写的转写（如 é → e），无法转写的替换为 `_`。"""
    out: list[str] = []
    for char in text:
        if char.isascii():
            out.append(char)
            continue
        decomposed = unicodedata.normalize("NFKD", char)
        ascii_part = "".join(c for c in decomposed if c.isascii())
        out.append(ascii_part if ascii_part else "_")
    return "".join(out)


def _surname(authors: Any) -> str:
    if isinstance(authors, str):
        try:
            import json

            authors = json.loads(authors)
        except (ValueError, TypeError):
            authors = [authors]
    if not authors:
        return "Unknown"
    first = str(authors[0]).strip()
    if not first:
        return "Unknown"
    surname = _to_ascii(first.split()[-1])
    surname = re.sub(r"[^A-Za-z0-9]+", "_", surname).strip("_")
    if not surname:
        return "Unknown"
    return surname[:MAX_SURNAME_CHARS]


def _short_title(title: str, limit: int = MAX_SHORT_TITLE_CHARS) -> str:
    ascii_title = _to_ascii(title or "")
    tokens = [t for t in re.split(r"\s+", ascii_title.strip()) if t]
    kept = [t for t in tokens if t.lower() not in STOPWORDS]
    if not kept:
        kept = tokens
    joined = "_".join(kept)
    joined = re.sub(r"[^A-Za-z0-9_]+", "_", joined)
    joined = re.sub(r"_+", "_", joined).strip("_")
    if not joined:
        return "untitled"
    if len(joined) > limit:
        cut = joined[:limit]
        if "_" in cut:
            cut = cut[: cut.rfind("_")]  # 必须在词边界截断
        joined = cut.strip("_") or "untitled"
    return joined


def build_filename(paper: Mapping[str, Any], paper_id: int) -> str:
    """§9.2：`{年份}_{第一作者姓氏}_{短标题}_{arxiv_id_base}v{版本}.pdf`"""
    submitted = str(paper.get("submitted_date") or "")
    year = submitted[:4] if re.match(r"^\d{4}", submitted) else "0000"

    arxiv_id = str(paper.get("arxiv_id_base") or "").replace("/", "_")
    if not arxiv_id:
        arxiv_id = f"p{paper_id}"
        logger.warning("论文 %s 缺少 arXiv ID，文件名使用 p%s 代替", paper_id, paper_id)

    version = int(paper.get("version") or 1)
    surname = _surname(paper.get("authors"))
    suffix = f"_{arxiv_id}v{version}.pdf"
    fixed_len = len(f"{year}_{surname}_") + len(suffix)

    limit = MAX_SHORT_TITLE_CHARS
    while True:
        short = _short_title(paper.get("title") or "", limit)
        filename = f"{year}_{surname}_{short}{suffix}"
        if len(filename) <= MAX_FILENAME_CHARS or limit <= 10:
            return filename
        limit -= 10  # 文件名总长超限时缩短短标题部分


# ---------------------------------------------------------------- 校验（§9.3）


def validate_pdf_bytes(data: bytes, content_type: str) -> str:
    """返回空字符串表示通过，否则返回失败原因。"""
    if "pdf" not in (content_type or "").lower():
        return f"Content-Type 不含 pdf：{content_type!r}"
    if len(data) <= cfg.MIN_PDF_BYTES:
        return f"文件过小：{len(data)} 字节（要求 > {cfg.MIN_PDF_BYTES}）"
    if not data.startswith(PDF_MAGIC):
        return f"前 5 字节不是 %PDF-：{data[:5]!r}"

    try:
        import pymupdf

        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.page_count <= 0:
                return "PDF 页数为 0"
    except Exception as exc:  # pymupdf 抛的异常类型较杂，统一按损坏处理
        return f"pymupdf 无法打开：{exc}"

    return ""


def check_disk_space(inbox_dir: Path | None = None) -> None:
    """§12：剩余空间 < 500MB 则中止下载阶段。"""
    target = inbox_dir or cfg.DIR_INBOX
    target.mkdir(parents=True, exist_ok=True)
    free_mb = shutil.disk_usage(target).free / 1024 / 1024
    if free_mb < cfg.MIN_FREE_DISK_MB:
        raise DownloadError(
            f"磁盘剩余空间 {free_mb:.0f} MB < {cfg.MIN_FREE_DISK_MB} MB，中止下载阶段（保留元数据）"
        )


# ---------------------------------------------------------------- 下载器


class Downloader:
    def __init__(
        self,
        storage: Storage,
        run_id: str,
        fetcher: PdfFetcher,
        inbox_dir: Path | None = None,
    ) -> None:
        self.storage = storage
        self.run_id = run_id
        self.fetcher = fetcher
        self.inbox_dir = inbox_dir or cfg.DIR_INBOX

    def _safe_cleanup_part(self, part: Path) -> None:
        """只允许删除本次 run 在 01_Inbox/ 内生成的 .part（§9.3 / §12）。"""
        try:
            if part.parent.resolve() != self.inbox_dir.resolve():
                logger.error("拒绝清理非 Inbox 目录下的临时文件：%s", part)
                return
            if part.suffix != ".part" or not part.name.startswith(f"{self.run_id}_"):
                logger.error("拒绝清理非本次 run 的临时文件：%s", part)
                return
            part.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("清理临时文件失败：%s（%s）", part, exc)

    def download_paper(self, paper: Mapping[str, Any]) -> DownloadOutcome:
        paper_id = int(paper["paper_id"])
        version = int(paper.get("version") or 1)
        attempt = self.storage.download_attempt_count(paper_id) + 1
        started = time.time()

        filename = build_filename(paper, paper_id)
        target = self.inbox_dir / filename

        # §9.1：目标已存在且与已登记的 hash 一致 → 跳过
        if target.exists():
            try:
                existing_hash = sha256_of(target)
            except OSError as exc:
                existing_hash = ""
                logger.warning("读取已存在文件失败：%s（%s）", target, exc)
            registered = self.storage.latest_success_download(paper_id)
            if (
                registered is not None
                and registered["sha256"] == existing_hash
                and int(registered["arxiv_version"] or 0) == version
            ):
                logger.info("论文 %s 已存在且 SHA256 一致，跳过下载", paper["arxiv_id_base"])
                self.storage.record_download(
                    paper_id=paper_id,
                    run_id=self.run_id,
                    arxiv_version=version,
                    file_path=relative_to_project(target),
                    file_size=target.stat().st_size,
                    sha256=existing_hash,
                    status="SKIPPED_IDENTICAL",
                    attempt_count=attempt,
                    duration_ms=int((time.time() - started) * 1000),
                )
                self._mark_downloaded(paper_id)
                return DownloadOutcome(
                    status="SKIPPED_IDENTICAL",
                    file_path=relative_to_project(target),
                    sha256=existing_hash,
                    file_size=target.stat().st_size,
                    arxiv_version=version,
                    attempt_count=attempt,
                )
            # 目标已存在但 hash 不一致 → 不覆盖，下载后追加 _{paper_id}
            target = self.inbox_dir / f"{target.stem}_{paper_id}.pdf"
            logger.warning(
                "目标文件已存在但 SHA256 不一致，新文件将另存为 %s（不覆盖）", target.name
            )

        part = self.inbox_dir / f"{self.run_id}_{paper_id}.part"
        error = ""
        data = b""
        content_type = ""

        try:
            data, content_type = self.fetcher.fetch(paper["pdf_url"])
            error = validate_pdf_bytes(data, content_type)
            if not error:
                self.inbox_dir.mkdir(parents=True, exist_ok=True)
                part.write_bytes(data)
                # 写入后再读回校验一次，避免"内存里的字节"与"磁盘上的字节"不一致
                disk_error = validate_pdf_bytes(part.read_bytes(), content_type)
                if disk_error:
                    error = f"落盘后校验失败：{disk_error}"
        except PdfFetchError as exc:
            error = str(exc)
        except OSError as exc:
            error = f"写入临时文件失败：{exc}"

        duration_ms = int((time.time() - started) * 1000)

        if error:
            self._safe_cleanup_part(part)
            logger.error("论文 %s 下载失败：%s", paper.get("arxiv_id_base"), error)
            self.storage.record_download(
                paper_id=paper_id,
                run_id=self.run_id,
                arxiv_version=version,
                file_path=None,
                file_size=0,
                sha256=None,
                status="FAILED",
                attempt_count=attempt,
                last_error=error,
                duration_ms=duration_ms,
            )
            self._mark_failed(paper_id)
            return DownloadOutcome(
                status="FAILED",
                arxiv_version=version,
                attempt_count=attempt,
                duration_ms=duration_ms,
                error=error,
            )

        digest = sha256_of(part)
        part.rename(target)
        self.storage.record_download(
            paper_id=paper_id,
            run_id=self.run_id,
            arxiv_version=version,
            file_path=relative_to_project(target),
            file_size=target.stat().st_size,
            sha256=digest,
            status="SUCCESS",
            attempt_count=attempt,
            duration_ms=duration_ms,
        )
        self._mark_downloaded(paper_id)
        logger.info("论文 %s 下载成功：%s", paper.get("arxiv_id_base"), target.name)
        return DownloadOutcome(
            status="SUCCESS",
            file_path=relative_to_project(target),
            sha256=digest,
            file_size=target.stat().st_size,
            arxiv_version=version,
            attempt_count=attempt,
            duration_ms=duration_ms,
        )

    def _mark_downloaded(self, paper_id: int) -> None:
        paper = self.storage.get_paper(paper_id)
        if paper and paper["status"] == "QUEUED":
            self.storage.transition_status(paper_id, "DOWNLOADED")

    def _mark_failed(self, paper_id: int) -> None:
        paper = self.storage.get_paper(paper_id)
        if paper and paper["status"] == "QUEUED":
            self.storage.transition_status(paper_id, "DOWNLOAD_FAILED")
