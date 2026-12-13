"""产物生成：打分日志（CSV + JSON）、人工审核清单、本轮报告。

§2 Stage 5：全部带 run_id，**永不覆盖**。
§2 / §10.1：导出 CSV 必须使用 utf-8-sig（带 BOM），否则 Windows Excel 打开会乱码。
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import config as cfg
from .storage import Storage, json_loads

logger = logging.getLogger(__name__)

# §7.7 评分日志字段
LOG_FIELDS = [
    "paper_id",
    "run_id",
    "title",
    "authors",
    "arxiv_id_base",
    "version",
    "source",
    "submitted_date",
    "primary_category",
    "categories",
    "matched_keywords",
    "category",
    "scoring_method",
    "prompt_version",
    "task_score",
    "cv_score",
    "method_score",
    "research_score",
    "final_score",
    "rule_score",
    "confidence",
    "score_reason",
    "matched_evidence",
    "uncertainty",
    "status",
    "review_required",
    "review_reason",
    "download_status",
    "file_path",
    "paper_url",
    "pdf_url",
]

# §10.1 人工审核清单字段
REVIEW_FIELDS = [
    "paper_id",
    "title",
    "authors",
    "arxiv_id",
    "final_score",
    "scoring_method",
    "confidence",
    "reading_mode",
    "score_reason",
    "uncertainty",
    "matched_keywords",
    "review_reason",
    "paper_url",
    "pdf_path",
    "decision",
    "human_priority",
    "user_notes",
]

_PRIORITY_ORDER = {"HIGH": 0, "NORMAL": 1, "LOW": 2, None: 3, "": 3}


def _unique_path(path: Path) -> Path:
    """永不覆盖：目标已存在时追加序号。"""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for i in range(1, 1000):
        candidate = path.with_name(f"{stem}.dup{i}{suffix}")
        if not candidate.exists():
            logger.warning("目标文件已存在，改写到 %s（永不覆盖历史产物）", candidate)
            return candidate
    raise RuntimeError(f"无法为 {path} 找到不冲突的文件名")


def _join_authors(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(a) for a in value)
    return str(value or "")


def _join_keywords(value: Any) -> str:
    if not isinstance(value, list):
        return str(value or "")
    parts = []
    for item in value:
        if isinstance(item, dict):
            parts.append(f"{item.get('kw')}({item.get('field')})")
        else:
            parts.append(str(item))
    return "; ".join(parts)


def _join_evidence(value: Any) -> str:
    if not isinstance(value, list):
        return str(value or "")
    return " | ".join(str(v) for v in value)


def build_log_rows(storage: Storage, papers: Iterable[Any], run_id: str) -> list[dict[str, Any]]:
    """按 §7.7 组装日志行（维度分与理由来自最近一次 scoring_history）。"""
    rows: list[dict[str, Any]] = []
    for paper in papers:
        history = storage.latest_history(int(paper["paper_id"]))
        download = storage.execute(
            "SELECT status, file_path FROM downloads WHERE paper_id = ? ORDER BY id DESC LIMIT 1",
            (paper["paper_id"],),
        ).fetchone()

        rows.append(
            {
                "paper_id": paper["paper_id"],
                "run_id": run_id,
                "title": paper["title"],
                "authors": _join_authors(json_loads(paper["authors"], [])),
                "arxiv_id_base": paper["arxiv_id_base"],
                "version": paper["version"],
                "source": paper["source"],
                "submitted_date": paper["submitted_date"],
                "primary_category": paper["primary_category"],
                "categories": ", ".join(json_loads(paper["categories"], []) or []),
                "matched_keywords": _join_keywords(json_loads(paper["matched_keywords"], [])),
                "category": paper["category"],
                "scoring_method": paper["scoring_method"],
                "prompt_version": history["prompt_version"] if history else None,
                "task_score": history["task_score"] if history else None,
                "cv_score": history["cv_score"] if history else None,
                "method_score": history["method_score"] if history else None,
                "research_score": history["research_score"] if history else None,
                "final_score": paper["final_score"],
                "rule_score": paper["rule_score"],
                "confidence": paper["confidence"],
                "score_reason": history["score_reason"] if history else None,
                "matched_evidence": _join_evidence(
                    json_loads(history["matched_evidence"], []) if history else []
                ),
                "uncertainty": history["uncertainty"] if history else None,
                "status": paper["status"],
                "review_required": paper["review_required"],
                "review_reason": paper["review_reason"],
                # 以下字段不在 §7.7 的 CSV 字段表中，但审核清单（§10.1）或 JSON 日志需要
                "reading_mode": paper["reading_mode"],
                "human_priority": paper["human_priority"],
                "llm_matched_keywords": (
                    "、".join(json_loads(history["matched_keywords"], []) or [])
                    if history and paper["scoring_method"] == "LLM"
                    else ""
                ),
                "model_name": history["model_name"] if history else None,
                "download_status": download["status"] if download else None,
                "file_path": download["file_path"] if download else None,
                "paper_url": paper["abs_url"],
                "pdf_url": paper["pdf_url"],
            }
        )
    return rows


def write_scoring_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path = _unique_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_scoring_json(rows: list[dict[str, Any]], path: Path) -> Path:
    path = _unique_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_review_rows(log_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """§10.1 排序：review_required=1 优先，其次 human_priority，再按 final_score 降序。"""
    rows: list[dict[str, Any]] = []
    for row in log_rows:
        reason = row.get("score_reason") or ""
        rows.append(
            {
                "paper_id": row["paper_id"],
                "title": row["title"],
                "authors": row["authors"],
                "arxiv_id": row["arxiv_id_base"],
                "final_score": row["final_score"],
                "scoring_method": row["scoring_method"],
                "confidence": row["confidence"],
                "reading_mode": row.get("reading_mode"),
                "score_reason": reason[:300],  # §10.1：截断到 300 字
                "uncertainty": row.get("uncertainty") or "",
                "matched_keywords": row["matched_keywords"],
                "review_reason": row["review_reason"] or "",
                "paper_url": row["paper_url"],
                "pdf_path": row["file_path"] or "",
                "decision": "",  # 用户填写
                "human_priority": "",
                "user_notes": "",
            }
        )
    return rows


def sort_review_rows(rows: list[dict[str, Any]], priorities: dict[int, str]) -> list[dict[str, Any]]:
    def key(row: dict[str, Any]) -> tuple:
        pid = int(row["paper_id"])
        score = row.get("final_score")
        return (
            0 if row.get("review_required") else 1,
            _PRIORITY_ORDER.get(priorities.get(pid), 3),
            -(float(score) if score is not None else -1.0),
            pid,
        )

    return sorted(rows, key=key)


def write_review_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path = _unique_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_report(
    path: Path,
    run_id: str,
    summary: dict[str, Any],
    log_rows: list[dict[str, Any]],
    query_results: list[dict[str, Any]],
    notes: list[str],
) -> Path:
    """生成本轮报告（§6.1：同时显示 UTC 和本地时间）。"""
    path = _unique_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    local_tz = datetime.now(timezone.utc).astimezone().tzinfo
    lines: list[str] = []
    lines.append(f"# 本轮报告 {run_id}")
    lines.append("")
    lines.append("## 轮次信息")
    lines.append("")
    lines.append(f"- run_id：`{run_id}`")
    lines.append(f"- 状态：{summary.get('status')}")
    lines.append(
        f"- 时间窗（UTC）：{summary.get('window_from')} ~ {summary.get('window_to')}"
    )
    lines.append(
        f"- 时间窗（本地 {local_tz}）：{summary.get('window_from_local')} ~ {summary.get('window_to_local')}"
    )
    lines.append(f"- 手动指定时间窗：{'是（不读写检查点）' if summary.get('manual_window') else '否（增量）'}")
    lines.append(f"- 参数：`{json.dumps(summary.get('params', {}), ensure_ascii=False)}`")
    lines.append(f"- 评分方法：{summary.get('scoring_method_note')}")
    lines.append("")

    lines.append("## 统计")
    lines.append("")
    lines.append("| 指标 | 数量 |")
    lines.append("|---|---|")
    lines.append(f"| 本轮抓取记录（去重前） | {summary.get('fetched_records', 0)} |")
    lines.append(f"| 新增论文 | {summary.get('papers_new', 0)} |")
    lines.append(f"| 本轮评分 | {summary.get('papers_scored', 0)} |")
    lines.append(f"| 需要人工复核 | {summary.get('review_required', 0)} |")
    lines.append(f"| arXiv 实际请求数 | {summary.get('requests_made', 0)} |")
    lines.append(f"| 缓存命中数 | {summary.get('cache_hits', 0)} |")
    lines.append("")

    lines.append("### 分数档位分布")
    lines.append("")
    lines.append("| 档位 | 数量 |")
    lines.append("|---|---|")
    for name, count in summary.get("band_counts", {}).items():
        lines.append(f"| {name} | {count} |")
    lines.append("")

    lines.append("### 评分方法分布（§4：不同方法的分数不可互相比较）")
    lines.append("")
    lines.append("| 方法 | 数量 |")
    lines.append("|---|---|")
    for method, count in summary.get("method_counts", {}).items():
        lines.append(f"| {method} | {count} |")
    lines.append("")

    lines.append("## 查询与检查点")
    lines.append("")
    lines.append("| 查询 ID | 命中总数 | 页数 | 请求 | 缓存 | 窗内记录 | 状态 | 备注 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for q in query_results:
        lines.append(
            f"| {q['query_id']} | {q['total_results']} | {q['pages']} | {q['requests']} | "
            f"{q['cache_hits']} | {q['records']} | {q['status']} | {q.get('note', '')} |"
        )
    lines.append("")

    lines.append("## 分数最高的论文（Top 20）")
    lines.append("")
    scored = [r for r in log_rows if r.get("final_score") is not None]
    scored.sort(key=lambda r: -(float(r["final_score"]) or 0.0))
    if scored:
        lines.append("| 分数 | 方法 | 置信度 | 子方向 | 标题 |")
        lines.append("|---|---|---|---|---|")
        for row in scored[:20]:
            title = (row["title"] or "").replace("|", "/")
            lines.append(
                f"| {row['final_score']} | {row['scoring_method']} | {row['confidence']} | "
                f"{row['category'] or ''} | {title} |"
            )
    else:
        lines.append("本轮没有产生评分结果。")
    lines.append("")

    lines.append("## 异常与待人工确认项")
    lines.append("")
    if notes:
        for note in notes:
            lines.append(f"- {note}")
    else:
        lines.append("- 无")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
