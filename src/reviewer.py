"""人工审核闭环：import-review 与 restore（§10.2 / §9.4）。

import-review 的八条规则（§10.2）：
1. paper_id 必须为正整数且存在，否则跳过并记入报告（不中断整个导入）
2. decision 为空 → 跳过该行，**不修改任何已有决定**
3. decision 非法值 → 跳过该行并记入报告
4. 更新 human_decision / human_priority / user_notes / decided_at
5. 同一 paper_id 多次出现 → 以最后一行为准，记入警告
6. 导入完成后输出摘要
7. KEEP 一篇未下载的论文 → 自动触发下载
8. RESTORE → QUARANTINED 置为 QUEUED 并触发下载，记录 restored_at

另外按 §9.4：KEEP 的 PDF 移入 03_Reading/，REJECT 的移入 05_Quarantine/。
**本模块不做任何删除。**
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import config as cfg
from .downloader import Downloader
from .fileops import move_into, relative_to_project, resolve_project_path
from .storage import Storage

logger = logging.getLogger(__name__)

VALID_DECISIONS = ("KEEP", "REJECT", "RESTORE")


@dataclass
class ImportReport:
    csv_path: str = ""
    total_rows: int = 0
    keep: int = 0
    reject: int = 0
    restore: int = 0
    skipped_empty: int = 0
    skipped_invalid: int = 0
    skipped_missing: int = 0
    downloaded: int = 0
    moved: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def summary_lines(self) -> list[str]:
        lines = [
            f"导入文件：{self.csv_path}",
            f"总行数：{self.total_rows}",
            f"  KEEP    {self.keep}",
            f"  REJECT  {self.reject}",
            f"  RESTORE {self.restore}",
            f"跳过：decision 为空 {self.skipped_empty} 行，"
            f"非法值 {self.skipped_invalid} 行，paper_id 不存在 {self.skipped_missing} 行",
            f"触发下载 {self.downloaded} 篇，移动文件 {self.moved} 个",
        ]
        for warning in self.warnings:
            lines.append(f"  [警告] {warning}")
        for error in self.errors:
            lines.append(f"  [错误] {error}")
        return lines


def _normalize_decision(value: str | None) -> str | None:
    """返回大写的合法 decision；空值返回 ""；非法值返回 None。"""
    text = (value or "").strip()
    if not text:
        return ""
    upper = text.upper()
    return upper if upper in VALID_DECISIONS else None


def _normalize_priority(value: str | None) -> str | None:
    text = (value or "").strip()
    if not text:
        return None
    upper = text.upper()
    if upper not in cfg.HUMAN_PRIORITIES:
        return None
    return upper


def _move_pdf(
    storage: Storage,
    paper_id: int,
    dst_dir: Path,
    report: ImportReport,
) -> None:
    """把该论文当前生效的 PDF 移动到目标目录，并同步 downloads.file_path。"""
    download = storage.latest_success_download(paper_id)
    if download is None or not download["file_path"]:
        return
    src = resolve_project_path(download["file_path"])

    # 幂等：文件已经在目标目录里（重复导入同一份清单），无需移动也不必告警
    try:
        if src.parent.resolve() == dst_dir.resolve():
            return
    except OSError:
        pass

    result = move_into(src, dst_dir)
    if result.moved and result.new_path is not None:
        storage.update_download_path(
            paper_id, download["file_path"], relative_to_project(result.new_path)
        )
        report.moved += 1
    elif result.reason:
        report.warnings.append(f"paper_id={paper_id} 文件未移动：{result.reason}")


def _ensure_downloaded(
    storage: Storage,
    paper: Any,
    downloader: Downloader | None,
    report: ImportReport,
) -> bool:
    """确保论文已下载；返回是否已具备 PDF。

    只使用 §5.1 允许的转移：SCORED / DOWNLOAD_FAILED / QUARANTINED → QUEUED。
    """
    paper_id = int(paper["paper_id"])
    existing = storage.latest_success_download(paper_id)
    has_file = False
    if existing is not None and existing["file_path"]:
        has_file = resolve_project_path(existing["file_path"]).exists()

    if paper["status"] in ("READING", "ARCHIVED"):
        return True
    if paper["status"] == "DOWNLOADED":
        if not has_file:
            report.warnings.append(
                f"paper_id={paper_id} 状态为 DOWNLOADED 但 PDF 文件不存在，无法移动"
            )
        return True
    if has_file:
        return True

    if downloader is None:
        report.errors.append(
            f"paper_id={paper_id} 需要下载，但本命令未提供下载器（下载阶段不可用）"
        )
        return False

    if paper["status"] != "QUEUED":
        if paper["status"] not in ("SCORED", "DOWNLOAD_FAILED", "QUARANTINED"):
            report.errors.append(
                f"paper_id={paper_id} 当前状态 {paper['status']} 不能转为 QUEUED，"
                "无法触发下载（需先完成评分）"
            )
            return False
        storage.transition_status(paper_id, "QUEUED")

    outcome = downloader.download_paper(dict(paper))
    if outcome.status in ("SUCCESS", "SKIPPED_IDENTICAL"):
        report.downloaded += 1
        return True
    report.errors.append(f"paper_id={paper_id} 下载失败：{outcome.error}")
    return False


def import_review(
    storage: Storage,
    csv_path: Path,
    downloader_factory: Callable[[], Downloader] | None = None,
) -> ImportReport:
    """把用户填好的审核清单回填到数据库，并按决定移动 PDF。"""
    report = ImportReport(csv_path=str(csv_path))
    if not csv_path.is_file():
        report.errors.append(f"文件不存在：{csv_path}")
        return report

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    report.total_rows = len(rows)

    # §10.2 第 5 条：同一 paper_id 多次出现 → 以最后一行为准
    last_index: dict[int, int] = {}
    for index, row in enumerate(rows):
        try:
            paper_id = int(str(row.get("paper_id") or "").strip())
        except ValueError:
            continue
        if paper_id in last_index:
            report.warnings.append(
                f"paper_id={paper_id} 在文件中出现多次，以第 {index + 2} 行（最后一行）为准"
            )
        last_index[paper_id] = index

    downloader: Downloader | None = None

    for index, row in enumerate(rows):
        raw_id = str(row.get("paper_id") or "").strip()
        try:
            paper_id = int(raw_id)
        except ValueError:
            report.skipped_missing += 1
            report.errors.append(f"第 {index + 2} 行 paper_id 非法：{raw_id!r}")
            continue
        if paper_id <= 0:
            report.skipped_missing += 1
            report.errors.append(f"第 {index + 2} 行 paper_id 必须为正整数：{paper_id}")
            continue

        paper = storage.get_paper(paper_id)
        if paper is None:
            report.skipped_missing += 1
            report.errors.append(f"第 {index + 2} 行 paper_id={paper_id} 在数据库中不存在")
            continue

        if last_index.get(paper_id) != index:
            continue  # 重复行，只处理最后一行

        decision = _normalize_decision(row.get("decision"))
        if decision == "":
            # §10.2 第 2 条：空值不覆盖已有决定，整行跳过
            report.skipped_empty += 1
            continue
        if decision is None:
            report.skipped_invalid += 1
            report.errors.append(
                f"第 {index + 2} 行 decision 非法：{row.get('decision')!r}"
                f"（只能是 {'/'.join(VALID_DECISIONS)}）"
            )
            continue

        priority = _normalize_priority(row.get("human_priority"))
        raw_priority = (row.get("human_priority") or "").strip()
        if raw_priority and priority is None:
            report.warnings.append(
                f"paper_id={paper_id} 的 human_priority={raw_priority!r} 非法，已忽略该字段"
            )
        notes = row.get("user_notes")
        notes = notes if notes is not None else ""

        storage.set_human_decision(paper_id, decision, priority, notes)

        if decision == "KEEP":
            report.keep += 1
            if downloader_factory is not None and downloader is None:
                downloader = downloader_factory()
            has_pdf = _ensure_downloaded(storage, paper, downloader, report)
            if has_pdf:
                paper_now = storage.get_paper(paper_id)
                if paper_now and paper_now["status"] == "DOWNLOADED":
                    storage.transition_status(paper_id, "READING")
                _move_pdf(storage, paper_id, cfg.DIR_READING, report)

        elif decision == "REJECT":
            report.reject += 1
            paper_now = storage.get_paper(paper_id)
            if paper_now and paper_now["status"] == "DOWNLOADED":
                storage.transition_status(paper_id, "QUARANTINED")
                _move_pdf(storage, paper_id, cfg.DIR_QUARANTINE, report)
            elif paper_now and paper_now["status"] == "SCORED":
                storage.transition_status(paper_id, "QUARANTINED")
            elif paper_now and paper_now["status"] in ("QUEUED", "PENDING_SCORE", "DISCOVERED"):
                # §5.1 不允许这些状态直接转 QUARANTINED；保留状态，靠 human_decision 阻止后续下载
                report.warnings.append(
                    f"paper_id={paper_id} 当前为 {paper_now['status']}，按状态机不能直接转 "
                    "QUARANTINED，已记录 REJECT（下载阶段会跳过 human_decision=REJECT 的论文）"
                )

        elif decision == "RESTORE":
            report.restore += 1
            _restore_paper(storage, paper_id, downloader_factory, report)

    return report


def _restore_paper(
    storage: Storage,
    paper_id: int,
    downloader_factory: Callable[[], Downloader] | None,
    report: ImportReport,
) -> None:
    """§10.2 第 8 条：QUARANTINED → QUEUED 并触发下载，记录 restored_at。"""
    paper = storage.get_paper(paper_id)
    if paper is None:
        report.errors.append(f"paper_id={paper_id} 不存在")
        return

    if paper["status"] in ("DOWNLOADED", "READING", "ARCHIVED"):
        report.warnings.append(
            f"paper_id={paper_id} 当前状态为 {paper['status']}，无需 restore"
        )
        return

    if paper["status"] != "QUEUED":
        storage.transition_status(paper_id, "QUEUED")
    storage.set_restored(paper_id)

    if downloader_factory is None:
        report.warnings.append(f"paper_id={paper_id} 已置 QUEUED，但未提供下载器")
        return

    downloader = downloader_factory()
    paper = storage.get_paper(paper_id)
    outcome = downloader.download_paper(dict(paper))
    if outcome.status in ("SUCCESS", "SKIPPED_IDENTICAL"):
        report.downloaded += 1
        logger.info(
            "restore 完成：paper_id=%s，实际下载版本 v%s", paper_id, outcome.arxiv_version
        )
    else:
        report.errors.append(f"paper_id={paper_id} restore 下载失败：{outcome.error}")


def restore_papers(
    storage: Storage,
    paper_ids: list[int],
    downloader_factory: Callable[[], Downloader] | None = None,
) -> ImportReport:
    """`python main.py restore <paper_id> ...`（§11 / §18.2 验收 12）。"""
    report = ImportReport(csv_path="(restore 命令)")
    report.total_rows = len(paper_ids)
    for paper_id in paper_ids:
        paper = storage.get_paper(paper_id)
        if paper is None:
            report.skipped_missing += 1
            report.errors.append(f"paper_id={paper_id} 在数据库中不存在")
            continue
        storage.set_human_decision(paper_id, "RESTORE")
        report.restore += 1
        _restore_paper(storage, paper_id, downloader_factory, report)
    return report
