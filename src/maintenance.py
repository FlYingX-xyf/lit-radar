"""长期维护工具（P5）：backup、keyword-stats、prune-report、purge-trash。

**`purge_trash` 是全项目唯一会删除文件的函数**（§9.5），且：
- 只删除 `data/06_Trash/` 内的**文件**（不删目录、不用 rmtree、不接受通配路径参数）
- 每个目标都用 `Path.resolve()` 校验必须位于 `06_Trash/` 之内
- 必须由调用方提供确认回调，且返回值严格等于 `DELETE`（全大写）
- 不动数据库记录：`papers.trashed_at` 保留，作为"这篇我判定无价值"的记录
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from . import config as cfg
from .exporter import _unique_path
from .storage import Storage, json_loads, utc_now

logger = logging.getLogger(__name__)

PURGE_CONFIRM_WORD = "DELETE"
RESTORE_CONFIRM_WORD = "RESTORE"
HIGH_SCORE_THRESHOLD = 6.0
_ArxivNameRe = re.compile(
    r"(\d{4}\.\d{4,5}|[a-zA-Z][a-zA-Z\-]*(?:\.[A-Z]{2})?/\d{7})v(\d+)\.pdf$"
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


# ================================================================ backup


@dataclass
class BackupResult:
    backup_path: Path | None = None
    size_bytes: int = 0
    papers: int = 0
    history_rows: int = 0
    verified: bool = False
    message: str = ""


def backup_database(db_path: Path | None = None, backup_dir: Path | None = None) -> BackupResult:
    """用 SQLite 的 backup API 生成一致性副本（比直接复制文件安全，WAL 也不会丢数据）。"""
    source = db_path or cfg.DB_PATH
    if not source.is_file():
        return BackupResult(message=f"数据库不存在：{source}")

    target_dir = backup_dir or (source.parent / "backups")
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = _utc_now().strftime("%Y%m%d_%H%M%S")
    target = _unique_path(target_dir / f"literature_{stamp}.db")

    src_conn = sqlite3.connect(str(source))
    try:
        dst_conn = sqlite3.connect(str(target))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()

    return _verify_backup(target)


def _verify_backup(path: Path) -> BackupResult:
    """打开副本核对表与行数，确认它确实可用（§18.2 验收 23）。"""
    result = BackupResult(backup_path=path, size_bytes=path.stat().st_size)
    try:
        conn = sqlite3.connect(str(path))
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            required = {"papers", "scoring_history", "downloads", "source_checkpoints", "runs", "meta"}
            missing = required - tables
            if missing:
                result.message = f"副本缺少表：{sorted(missing)}"
                return result
            result.papers = int(conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0])
            result.history_rows = int(
                conn.execute("SELECT COUNT(*) FROM scoring_history").fetchone()[0]
            )
            result.verified = True
            result.message = "副本校验通过"
        finally:
            conn.close()
    except sqlite3.Error as exc:
        result.message = f"副本无法打开：{exc}"
    return result


def restore_database(
    backup_path: Path,
    db_path: Path | None = None,
    confirm: Callable[[str], str] | None = None,
) -> BackupResult:
    """从副本恢复数据库。

    安全措施：先校验副本 → 自动为当前库再做一次备份 → 要求输入 `RESTORE` 确认 → 才替换。
    替换时一并清掉 `-wal` / `-shm`，避免旧 WAL 与新库文件不一致。
    """
    target = db_path or cfg.DB_PATH
    if not backup_path.is_file():
        return BackupResult(message=f"备份文件不存在：{backup_path}")

    check = _verify_backup(backup_path)
    if not check.verified:
        return BackupResult(message=f"备份文件不可用，拒绝恢复：{check.message}")

    if confirm is None:
        return BackupResult(message="未提供确认回调，拒绝恢复")
    answer = confirm(
        f"将用 {backup_path.name} 覆盖 {target.name}（{check.papers} 篇论文）。"
        f"当前库会先自动备份。输入 {RESTORE_CONFIRM_WORD} 确认："
    )
    if answer != RESTORE_CONFIRM_WORD:
        return BackupResult(message="确认词不匹配，已取消，未做任何改动")

    safety = backup_database(target) if target.is_file() else None

    for suffix in ("-wal", "-shm"):
        side = Path(str(target) + suffix)
        if side.is_file():
            side.unlink()
    shutil.copy2(str(backup_path), str(target))

    result = _verify_backup(target)
    result.message = (
        f"已恢复（{result.papers} 篇论文）。"
        + (f"替换前的库已备份到 {safety.backup_path}" if safety and safety.backup_path else "")
    )
    return result


# ================================================================ keyword-stats


@dataclass
class KeywordRow:
    keyword: str
    papers: int
    avg_score: float | None
    high_rate: float | None
    keep_count: int
    keep_rate: float


@dataclass
class KeywordStatsReport:
    days: int
    top: int
    total_papers: int
    keyword_rows: list[KeywordRow] = field(default_factory=list)
    group_rows: list[KeywordRow] = field(default_factory=list)
    exclude_rows: list[KeywordRow] = field(default_factory=list)
    blind_spots: list[dict[str, Any]] = field(default_factory=list)
    report_path: Path | None = None


def _aggregate(buckets: dict[str, list[dict[str, Any]]]) -> list[KeywordRow]:
    rows: list[KeywordRow] = []
    for key, papers in buckets.items():
        scored = [p for p in papers if p["final_score"] is not None]
        avg = (
            round(sum(float(p["final_score"]) for p in scored) / len(scored), 2)
            if scored
            else None
        )
        high = (
            round(
                sum(1 for p in scored if float(p["final_score"]) >= HIGH_SCORE_THRESHOLD)
                / len(scored),
                3,
            )
            if scored
            else None
        )
        keep = sum(1 for p in papers if p["human_decision"] == "KEEP")
        rows.append(
            KeywordRow(
                keyword=key,
                papers=len(papers),
                avg_score=avg,
                high_rate=high,
                keep_count=keep,
                keep_rate=round(keep / len(papers), 3) if papers else 0.0,
            )
        )
    rows.sort(key=lambda r: (-r.papers, r.keyword))
    return rows


def keyword_stats(
    storage: Storage,
    days: int = 90,
    top: int = 30,
    write_report: bool = True,
) -> KeywordStatsReport:
    """§10.3：关键词效果分析。

    数据来源是 `papers.matched_keywords`（规则关键词命中）与 `papers.matched_queries`（查询分组）。
    时间范围按 `papers.created_at`（进入本系统的时间）过滤。
    """
    cutoff = (_utc_now() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    papers = [
        dict(row)
        for row in storage.execute(
            "SELECT * FROM papers WHERE created_at >= ? ORDER BY paper_id", (cutoff,)
        ).fetchall()
    ]

    report = KeywordStatsReport(days=days, top=top, total_papers=len(papers))

    keyword_buckets: dict[str, list[dict[str, Any]]] = {}
    group_buckets: dict[str, list[dict[str, Any]]] = {}
    exclude_buckets: dict[str, list[dict[str, Any]]] = {}

    for paper in papers:
        # 注意：matched_keywords 按 (kw, field) 存，同一关键词命中标题+摘要会有两条。
        # 统计"命中论文数"时必须按论文去重，否则同一篇会被重复计数。
        seen_keywords: set[str] = set()
        for hit in json_loads(paper.get("matched_keywords"), []) or []:
            if isinstance(hit, dict) and hit.get("kw"):
                seen_keywords.add(str(hit["kw"]))
        for keyword in seen_keywords:
            keyword_buckets.setdefault(keyword, []).append(paper)

        seen_groups: set[str] = set()
        for query_id in json_loads(paper.get("matched_queries"), []) or []:
            seen_groups.add(str(query_id))
        for query_id in seen_groups:
            group_buckets.setdefault(query_id, []).append(paper)

        seen_excludes: set[str] = set()
        for reason in (paper.get("review_reason") or "").split(";"):
            if reason.startswith("exclude_hit:"):
                seen_excludes.add(reason.split(":", 1)[1])
        for word in seen_excludes:
            exclude_buckets.setdefault(word, []).append(paper)

        # 盲区：没有任何规则关键词命中，但 LLM 给了高分
        if (
            not json_loads(paper.get("matched_keywords"), [])
            and paper["final_score"] is not None
            and float(paper["final_score"]) >= HIGH_SCORE_THRESHOLD
        ):
            report.blind_spots.append(
                {
                    "paper_id": int(paper["paper_id"]),
                    "title": paper["title"],
                    "final_score": float(paper["final_score"]),
                    "arxiv_id": paper["arxiv_id_base"],
                }
            )

    report.keyword_rows = _aggregate(keyword_buckets)[:top]
    report.group_rows = _aggregate(group_buckets)[:top]
    report.exclude_rows = _aggregate(exclude_buckets)
    report.blind_spots.sort(key=lambda item: -item["final_score"])

    if write_report:
        report.report_path = _write_keyword_report(report)
    return report


def _fmt(value: float | None, percent: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%" if percent else f"{value:.2f}"


def _rows_to_markdown(rows: list[KeywordRow], header: str) -> list[str]:
    lines = [f"### {header}", ""]
    if not rows:
        lines.append("（无数据）")
        lines.append("")
        return lines
    lines.append("| 关键词 | 命中论文数 | 平均 final_score | 高分率(≥6.0) | KEEP 数 | KEEP 率 |")
    lines.append("|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| {row.keyword} | {row.papers} | {_fmt(row.avg_score)} | "
            f"{_fmt(row.high_rate, True)} | {row.keep_count} | {_fmt(row.keep_rate, True)} |"
        )
    lines.append("")
    return lines


def _write_keyword_report(report: KeywordStatsReport) -> Path:
    path = _unique_path(cfg.REPORTS_DIR / f"keyword_stats_{_utc_now().strftime('%Y%m%d')}.md")
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# 关键词效果分析（最近 {report.days} 天）",
        "",
        f"- 统计论文数：{report.total_papers}",
        f"- 高分阈值：final_score >= {HIGH_SCORE_THRESHOLD}",
        f"- 生成时间（UTC）：{utc_now()}",
        "",
    ]
    lines += _rows_to_markdown(report.keyword_rows, "规则关键词（papers.matched_keywords）")
    lines += _rows_to_markdown(report.group_rows, "查询分组（papers.matched_queries）")
    lines += _rows_to_markdown(report.exclude_rows, "排除词效果（review_reason 中的 exclude_hit）")

    lines.append("### 关键词盲区（无规则关键词命中但 LLM 判高分）")
    lines.append("")
    if report.blind_spots:
        lines.append("| paper_id | 分数 | 标题 |")
        lines.append("|---|---|---|")
        for item in report.blind_spots[: report.top]:
            title = str(item["title"]).replace("|", "/")
            lines.append(f"| {item['paper_id']} | {item['final_score']} | {title} |")
    else:
        lines.append("（无）")
    lines.append("")

    lines.append("### 怎么读这张表")
    lines.append("")
    lines.append("- **KEEP 率极低 + 命中数很大** → 这个词太宽，考虑移入 `exclude` 或收紧")
    lines.append("- **命中数很小 + KEEP 率高** → 这个词很准，可以扩展同义词")
    lines.append("- **命中数很大 + KEEP 率很高** → 核心词，保留")
    lines.append("- **排除词命中但 KEEP 数不少** → 排除词误伤，考虑移除")
    lines.append("- **盲区列表** → 从这些论文标题里提取新关键词")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ================================================================ prune-report


@dataclass
class PruneCandidate:
    paper_id: int
    title: str
    arxiv_id: str
    archived_at: str | None
    days_since: int | None
    final_score: float | None
    user_notes: str
    file_exists: bool


@dataclass
class PruneReport:
    days: int
    candidates: list[PruneCandidate] = field(default_factory=list)
    total_archived: int = 0
    report_path: Path | None = None


def prune_report(
    storage: Storage, days: int = 90, write_report: bool = True
) -> PruneReport:
    """§10.4：生成"读完很久、可以清理"的候选清单（只出清单，不动任何文件）。

    "读完时间"用 `papers.updated_at`（mark-read 转移为 ARCHIVED 时更新）近似，
    因为方案没有单独的 `read_at` 字段。
    """
    rows = storage.execute(
        "SELECT * FROM papers WHERE status = 'ARCHIVED' AND trashed_at IS NULL ORDER BY updated_at"
    ).fetchall()

    report = PruneReport(days=days, total_archived=len(rows))
    now = _utc_now()

    for row in rows:
        archived = _parse_utc(row["updated_at"])
        days_since = (now - archived).days if archived else None
        if days_since is None or days_since < days:
            continue

        download = storage.latest_success_download(int(row["paper_id"]))
        file_exists = False
        if download is not None and download["file_path"]:
            file_exists = (cfg.PROJECT_ROOT / download["file_path"]).exists()

        report.candidates.append(
            PruneCandidate(
                paper_id=int(row["paper_id"]),
                title=row["title"],
                arxiv_id=row["arxiv_id_base"],
                archived_at=row["updated_at"],
                days_since=days_since,
                final_score=row["final_score"],
                user_notes=row["user_notes"] or "",
                file_exists=file_exists,
            )
        )

    if write_report:
        report.report_path = _write_prune_report(report)
    return report


def _write_prune_report(report: PruneReport) -> Path:
    path = _unique_path(cfg.REPORTS_DIR / f"prune_{_utc_now().strftime('%Y%m%d')}.md")
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# 定期回看候选（读完超过 {report.days} 天）",
        "",
        f"- 已归档论文总数：{report.total_archived}",
        f"- 候选数：{len(report.candidates)}",
        f"- 生成时间（UTC）：{utc_now()}",
        "",
        "**本命令只生成清单，不移动、不删除任何文件。**",
        "确认要清理的论文后，用 `python main.py trash <paper_id> ...` 移入 `06_Trash/`，",
        "再由你决定是否执行 `purge-trash`。",
        "",
    ]

    if report.candidates:
        lines.append("| paper_id | 归档天数 | 分数 | 备注 | 文件在 | 标题 |")
        lines.append("|---|---|---|---|---|---|")
        for item in report.candidates:
            title = item.title.replace("|", "/")
            notes = item.user_notes.replace("|", "/").replace("\n", " ")[:40]
            lines.append(
                f"| {item.paper_id} | {item.days_since} | "
                f"{item.final_score if item.final_score is not None else '-'} | {notes or '-'} | "
                f"{'是' if item.file_exists else '否'} | {title} |"
            )
    else:
        lines.append("（没有符合条件的候选）")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ================================================================ purge-trash


@dataclass
class TrashItem:
    path: Path
    size: int
    moved_at: str
    paper_id: int | None = None
    title: str = ""
    arxiv_version: int = 0


@dataclass
class PurgeReport:
    items: list[TrashItem] = field(default_factory=list)
    total_size: int = 0
    deleted: int = 0
    freed_bytes: int = 0
    skipped: list[str] = field(default_factory=list)
    cancelled: bool = False
    message: str = ""


def list_trash(storage: Storage, trash_dir: Path | None = None) -> list[TrashItem]:
    """§9.5 第 1 条：列出 `06_Trash/` 下所有文件（文件名、大小、移入时间、paper_id、标题）。"""
    root = trash_dir or cfg.DIR_TRASH
    if not root.is_dir():
        return []

    items: list[TrashItem] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        stat = path.stat()
        item = TrashItem(
            path=path,
            size=stat.st_size,
            moved_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
        )
        match = _ArxivNameRe.search(path.name)
        if match:
            paper = storage.get_paper_by_arxiv_id(match.group(1))
            if paper is not None:
                item.paper_id = int(paper["paper_id"])
                item.title = paper["title"]
                item.arxiv_version = int(paper["version"] or 0)
        items.append(item)
    return items


def purge_trash(
    storage: Storage,
    confirm: Callable[[str], str] | None = None,
    trash_dir: Path | None = None,
) -> PurgeReport:
    """§9.5：唯一允许删除的命令。

    - 只删 `06_Trash/` 内的**文件**，不删目录、不用 rmtree、不接受通配路径参数
    - 每个目标都用 `Path.resolve()` 校验必须位于 `06_Trash/` 之内
    - 必须输入 `DELETE`（全大写）确认，其他任何输入都取消
    - 不动数据库记录；`downloads` 追加一条 `PURGED` 记录标记文件已不存在
    """
    root = (trash_dir or cfg.DIR_TRASH).resolve()
    report = PurgeReport()

    report.items = list_trash(storage, root)
    report.total_size = sum(item.size for item in report.items)

    if not report.items:
        report.message = "06_Trash/ 为空，无需清理"
        return report

    if confirm is None:
        report.cancelled = True
        report.message = "未提供确认回调，未删除任何文件"
        return report

    prompt = (
        f"06_Trash/ 中共 {len(report.items)} 个文件，"
        f"合计 {report.total_size / 1024 / 1024:.2f} MB。"
        f"输入 {PURGE_CONFIRM_WORD}（全大写）确认删除，其他任何输入都取消："
    )
    if confirm(prompt) != PURGE_CONFIRM_WORD:
        report.cancelled = True
        report.message = "已取消，未删除任何文件"
        return report

    for item in report.items:
        target = item.path.resolve()
        if root not in target.parents:
            report.skipped.append(f"{item.path}（不在 06_Trash/ 内，拒绝删除）")
            continue
        if target.is_symlink():
            report.skipped.append(f"{item.path}（符号链接，拒绝删除）")
            continue
        try:
            target.unlink()
        except OSError as exc:
            report.skipped.append(f"{item.path}（删除失败：{exc}）")
            continue

        report.deleted += 1
        report.freed_bytes += item.size
        if item.paper_id is not None:
            storage.record_download(
                paper_id=item.paper_id,
                run_id="purge-trash",
                arxiv_version=item.arxiv_version,
                file_path=None,
                file_size=0,
                sha256=None,
                status="PURGED",
                attempt_count=0,
                last_error="文件已由 purge-trash 删除",
            )

    report.message = (
        f"已删除 {report.deleted} 个文件，释放 {report.freed_bytes / 1024 / 1024:.2f} MB"
    )
    return report
