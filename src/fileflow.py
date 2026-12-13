"""文件流转（§9.4 / P4）：mark-read、sync-files、trash、clean-inbox。

**本模块只移动文件，从不删除。** 全项目唯一允许删除的两处是
`downloader.py` 的本次 `.part` 临时文件与 P5 的 `purge-trash`。

四个命令的共同原则：
- 幂等：重复执行不报错、不产生重复文件
- 目标已存在时**不覆盖、不删除源文件**，只报告（见 `fileops.move_into`）
- 状态转移只走 `storage.transition_status`（§5.1 单一入口）
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import config as cfg
from .fileops import move_into, relative_to_project, resolve_project_path
from .storage import Storage

logger = logging.getLogger(__name__)

# status → 该状态下 PDF 应该所在的目录（§5.1 文件位置表）。
# 必须按调用时读取 cfg，不能在 import 时快照，否则改配置或测试重定向都会失效。
def expected_dir_for(status: str) -> Path | None:
    return {
        "DOWNLOADED": cfg.DIR_INBOX,
        "READING": cfg.DIR_READING,
        "ARCHIVED": cfg.DIR_ARCHIVE,
        "QUARANTINED": cfg.DIR_QUARANTINE,
    }.get(status)

_INBOX_NAME_RE = re.compile(
    r"(\d{4}\.\d{4,5}|[a-zA-Z][a-zA-Z\-]*(?:\.[A-Z]{2})?/\d{7})v(\d+)\.pdf$"
)


@dataclass
class FlowReport:
    command: str = ""
    total: int = 0
    changed: int = 0
    moved: int = 0
    skipped: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)

    def summary_lines(self) -> list[str]:
        lines = [
            f"命令：{self.command}",
            f"处理 {self.total} 项，变更 {self.changed} 项，移动文件 {self.moved} 个，跳过 {self.skipped} 项",
        ]
        lines.extend(f"  {d}" for d in self.details)
        lines.extend(f"  [警告] {w}" for w in self.warnings)
        lines.extend(f"  [错误] {e}" for e in self.errors)
        return lines


def _current_pdf(storage: Storage, paper_id: int) -> tuple[Path | None, str | None]:
    """返回 (当前 PDF 路径, downloads.run_id)；没有生效下载记录时返回 (None, None)。"""
    record = storage.latest_success_download(paper_id)
    if record is None or not record["file_path"]:
        return None, None
    return resolve_project_path(record["file_path"]), record["run_id"]


def _move_pdf(storage: Storage, paper_id: int, dst_dir: Path, report: FlowReport) -> bool:
    """把论文当前 PDF 移到目标目录并同步 downloads.file_path；已在目标目录则静默跳过。"""
    src, _ = _current_pdf(storage, paper_id)
    if src is None:
        report.warnings.append(f"paper_id={paper_id} 没有生效的下载记录，无文件可移动")
        return False

    try:
        if src.parent.resolve() == dst_dir.resolve():
            return False  # 幂等：已经就位
    except OSError:
        pass

    if not src.exists():
        report.warnings.append(f"paper_id={paper_id} 文件不存在：{src}")
        return False

    old_path = relative_to_project(src)
    result = move_into(src, dst_dir)
    if result.moved and result.new_path is not None:
        storage.update_download_path(paper_id, old_path, relative_to_project(result.new_path))
        report.moved += 1
        report.details.append(f"paper_id={paper_id} → {dst_dir.name}/{result.new_path.name}")
        return True

    report.warnings.append(f"paper_id={paper_id} 文件未移动：{result.reason}")
    return False


# ---------------------------------------------------------------- mark-read


def mark_read(storage: Storage, paper_ids: list[int]) -> FlowReport:
    """读完归档：`03_Reading/` → `04_Archive/`，`READING` → `ARCHIVED`（§9.4）。"""
    report = FlowReport(command="mark-read", total=len(paper_ids))

    for paper_id in paper_ids:
        paper = storage.get_paper(paper_id)
        if paper is None:
            report.errors.append(f"paper_id={paper_id} 在数据库中不存在")
            continue

        status = paper["status"]
        if status == "ARCHIVED":
            report.skipped += 1
            report.details.append(f"paper_id={paper_id} 已是 ARCHIVED，跳过")
            continue
        if status != "READING":
            report.skipped += 1
            report.warnings.append(
                f"paper_id={paper_id} 当前状态为 {status}，只有 READING 能标记读完"
            )
            continue

        _move_pdf(storage, paper_id, cfg.DIR_ARCHIVE, report)
        storage.transition_status(paper_id, "ARCHIVED")
        report.changed += 1

    return report


# ---------------------------------------------------------------- sync-files


def sync_files(storage: Storage) -> FlowReport:
    """按 status 修复 PDF 位置（§9.4「补做上述移动」，幂等）。

    适用场景：文件被手工挪动过，或当初的移动失败。
    只移动文件，**不修改 status**——状态机转移是另一回事。
    """
    report = FlowReport(command="sync-files")

    candidates = storage.list_papers_by_status(
        ("DOWNLOADED", "READING", "ARCHIVED", "QUARANTINED")
    )
    report.total = len(candidates)

    for paper in candidates:
        paper_id = int(paper["paper_id"])
        expected = expected_dir_for(paper["status"])
        if expected is None:
            continue

        # 决策与状态不一致只提示，不改状态（§5.1 转移受限）
        decision = paper["human_decision"]
        if decision == "KEEP" and paper["status"] == "QUARANTINED":
            report.warnings.append(
                f"paper_id={paper_id} human_decision=KEEP 但 status=QUARANTINED，"
                "状态不一致，需人工处理（可用 restore 或重新 import-review）"
            )
        elif decision == "REJECT" and paper["status"] in ("READING", "ARCHIVED"):
            report.warnings.append(
                f"paper_id={paper_id} human_decision=REJECT 但 status={paper['status']}，"
                "状态不一致，需人工处理"
            )

        src, _ = _current_pdf(storage, paper_id)

        if src is None:
            report.warnings.append(f"paper_id={paper_id} 没有生效的下载记录")
            continue
        if not src.exists():
            report.warnings.append(f"paper_id={paper_id} 文件不存在：{src}")
            continue

        try:
            if src.parent.resolve() == expected.resolve():
                report.skipped += 1
                continue
        except OSError:
            pass

        if _move_pdf(storage, paper_id, expected, report):
            report.changed += 1

    return report


# ---------------------------------------------------------------- trash


def trash_papers(storage: Storage, paper_ids: list[int]) -> FlowReport:
    """移入待清理区：任意 → `06_Trash/`，置 `trashed_at`，**status 不变**（§9.4、§5.1）。"""
    report = FlowReport(command="trash", total=len(paper_ids))

    for paper_id in paper_ids:
        paper = storage.get_paper(paper_id)
        if paper is None:
            report.errors.append(f"paper_id={paper_id} 在数据库中不存在")
            continue

        if paper["trashed_at"]:
            report.skipped += 1
            report.details.append(f"paper_id={paper_id} 已在回收站（{paper['trashed_at']}），跳过")
            continue

        src, _ = _current_pdf(storage, paper_id)
        if src is None:
            report.errors.append(f"paper_id={paper_id} 没有生效的下载记录，无文件可移入回收站")
            continue
        if not src.exists():
            report.errors.append(f"paper_id={paper_id} 文件不存在：{src}")
            continue

        old_path = relative_to_project(src)
        result = move_into(src, cfg.DIR_TRASH)
        if not result.moved or result.new_path is None:
            report.warnings.append(f"paper_id={paper_id} 未移入回收站：{result.reason}")
            continue

        storage.update_download_path(paper_id, old_path, relative_to_project(result.new_path))
        storage.set_trashed(paper_id)
        report.moved += 1
        report.changed += 1
        report.details.append(
            f"paper_id={paper_id} → 06_Trash/{result.new_path.name}（status 保持 {paper['status']}）"
        )

    return report


# ---------------------------------------------------------------- clean-inbox


def find_inbox_leftovers(storage: Storage, inbox_dir: Path | None = None) -> list[dict[str, Any]]:
    """扫描 `01_Inbox/`，找出数据库中 `human_decision IS NULL` 的 PDF（§2 Stage 0）。

    这是 `run` 的 Stage 0 遗留检查与 `clean-inbox` 共用的判定逻辑。
    """
    inbox = inbox_dir or cfg.DIR_INBOX
    leftovers: list[dict[str, Any]] = []
    if not inbox.is_dir():
        return leftovers

    for pdf in sorted(inbox.glob("*.pdf")):
        match = _INBOX_NAME_RE.search(pdf.name)
        paper = None
        if match:
            paper = storage.get_paper_by_arxiv_id(match.group(1))
        if paper is None or paper["human_decision"] is None:
            leftovers.append(
                {
                    "file": pdf.name,
                    "path": pdf,
                    "paper_id": int(paper["paper_id"]) if paper is not None else None,
                    "title": paper["title"] if paper is not None else "(数据库中无匹配记录)",
                    "human_decision": paper["human_decision"] if paper is not None else None,
                }
            )
    return leftovers


def clean_inbox(
    storage: Storage,
    archive_leftovers: bool = False,
    inbox_dir: Path | None = None,
) -> FlowReport:
    """处理 Inbox 遗留 PDF。

    - 不带 `archive_leftovers`：**只列出清单，不移动任何文件**
    - 带 `archive_leftovers`：移动到 `04_Archive/leftover_{run_id}/`（移动，不是删除）
    """
    report = FlowReport(command="clean-inbox")
    leftovers = find_inbox_leftovers(storage, inbox_dir)
    report.total = len(leftovers)

    if not leftovers:
        report.details.append("01_Inbox/ 中没有遗留 PDF")
        return report

    if not archive_leftovers:
        report.details.append("仅列出遗留清单，未移动任何文件（加 --archive-leftovers 才移动）")
        for item in leftovers:
            report.details.append(
                f"  {item['file']}  paper_id={item['paper_id']}  {item['title'][:50]}"
            )
        return report

    for item in leftovers:
        src: Path = item["path"]
        paper_id = item["paper_id"]
        run_id = "unknown"
        if paper_id is not None:
            _, record_run_id = _current_pdf(storage, paper_id)
            run_id = record_run_id or "unknown"

        dst_dir = cfg.DIR_ARCHIVE / f"leftover_{run_id}"
        old_path = relative_to_project(src)
        result = move_into(src, dst_dir)
        if result.moved and result.new_path is not None:
            if paper_id is not None:
                storage.update_download_path(
                    paper_id, old_path, relative_to_project(result.new_path)
                )
            report.moved += 1
            report.changed += 1
            report.details.append(f"{src.name} → 04_Archive/{dst_dir.name}/")
        else:
            report.warnings.append(f"{src.name} 未移动：{result.reason}")

    return report
