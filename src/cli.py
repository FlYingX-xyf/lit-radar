"""命令行接口（§11）。

当前实现：run（Stage 0–5，含 LLM 评分，不含下载）、status、review（只读查看审核清单）。
其余命令按 §16 的 Phase 划分在后续阶段实现。
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import config as cfg
from .arxiv_client import ArxivClient, ArxivError, PdfFetcher
from .config import Config, ConfigError, QueryGroup
from .dedup import merge_record
from .downloader import DownloadError, Downloader, check_disk_space
from .exporter import (
    build_log_rows,
    build_review_rows,
    sort_review_rows,
    write_report,
    write_review_csv,
    write_scoring_csv,
    write_scoring_json,
)
from .fileflow import clean_inbox, find_inbox_leftovers, mark_read, sync_files, trash_papers
from .maintenance import (
    backup_database,
    keyword_stats,
    list_trash,
    prune_report,
    purge_trash,
    restore_database,
)
from .reviewer import import_review, restore_papers
from .scorer import score_papers
from .scorer_rule import collect_hits
from .storage import SchemaVersionError, Storage, json_loads

logger = logging.getLogger("litdiscovery")

EXIT_OK = 0
EXIT_ABORTED = 1
EXIT_CONFIG_ERROR = 2
EXIT_SCHEMA_ERROR = 3


# ---------------------------------------------------------------- 时间窗


def parse_date_start(value: str) -> datetime:
    """`--since 2026-12-01` → 2026-12-01T00:00:00Z（§6.1：按 UTC 解释）。"""
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def parse_date_end(value: str) -> datetime:
    """`--until 2026-12-08` → 2026-12-08T23:59:59Z。"""
    return datetime.strptime(value, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, tzinfo=timezone.utc
    )


def start_of_day(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def end_of_day(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc).replace(hour=23, minute=59, second=59, microsecond=0)


def query_window(
    storage: Storage,
    config: Config,
    group: QueryGroup,
    now: datetime,
    manual_from: datetime | None,
    manual_to: datetime | None,
) -> tuple[datetime, datetime]:
    """§6.1 时间窗。

    - 显式 --since/--until：手动窗口，不读写检查点。
    - 首次运行：最近 first_run_days 天。
    - 后续运行：从该查询上次成功覆盖的窗口末端向前回溯 lookback_days 天，到今天为止。
      （取 last_window_to 而非 last_success_at：失败后重跑时也不会漏覆盖。）
    - **同日重复运行：复用上次窗口**。§6.1 的回溯规则会让同日第二轮的窗口变窄，
      从而生成不同的 URL、绕过缓存重新请求 arXiv，与 §18.2 验收 2
      "同一天重复运行不产生重复的 arXiv 请求"冲突。复用上次窗口后 URL 完全相同、
      全部命中缓存，且覆盖范围只会更宽不会更窄（最保守）。
    """
    to = manual_to or end_of_day(now)
    if manual_from is not None:
        return manual_from, to

    checkpoint = storage.get_checkpoint(group.id)
    if checkpoint is not None and (checkpoint["last_window_to"] or checkpoint["last_success_at"]):
        raw_to = checkpoint["last_window_to"] or checkpoint["last_success_at"]
        raw_from = checkpoint["last_window_from"]
        try:
            base = datetime.strptime(raw_to, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            last_from = (
                datetime.strptime(raw_from, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                if raw_from
                else None
            )
        except ValueError:
            base = now
            last_from = None

        if last_from is not None and base.date() == now.astimezone(timezone.utc).date():
            return last_from, base

        return start_of_day(base - timedelta(days=config.window.lookback_days)), to

    return start_of_day(now - timedelta(days=config.window.first_run_days)), to


# ---------------------------------------------------------------- Stage 0


def setup_logging(run_id: str | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if run_id:
        cfg.RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(cfg.RUN_LOG_DIR / f"{run_id}.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


# ---------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace) -> int:
    try:
        config = cfg.load_config()
    except ConfigError as exc:
        print(f"[配置校验失败] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    cfg.ensure_dirs()

    try:
        storage = Storage()
        storage.init_schema()
    except SchemaVersionError as exc:
        print(f"[schema 版本不匹配]\n{exc}", file=sys.stderr)
        return EXIT_SCHEMA_ERROR

    with storage:
        abandoned = storage.abandon_running_runs()
        if abandoned:
            logger.warning("发现未完成的轮次 %s，已标记 ABANDONED；本轮幂等重跑覆盖", abandoned)

        run_id = storage.next_run_id()
        setup_logging(run_id)
        logger.info("轮次 %s 开始", run_id)

        if config.contact_email_missing:
            logger.warning(
                "环境变量 ARXIV_CONTACT_EMAIL 未配置，arXiv User-Agent 使用占位邮箱。"
                "建议在 .env 里填写真实邮箱以符合 arXiv 使用条款。"
            )

        # ---- Stage 0：Inbox 遗留检查（系统绝不自动删除 Inbox 中的任何文件）
        leftovers = find_inbox_leftovers(storage)
        if leftovers and not args.force:
            print("\n[中止] 01_Inbox/ 中存在上一轮下载但尚未审核的 PDF：\n")
            for item in leftovers:
                print(f"  - {item['file']}  paper_id={item['paper_id']}  {item['title'][:60]}")
            print("\n请三选一：")
            print("  1) 先跑 import-review 把上一轮审完（P3 实现）")
            print("  2) 跑 clean-inbox --archive-leftovers 把遗留 PDF 移动到 04_Archive/（P4 实现）")
            print("  3) 加 --force 跳过检查（本轮新 PDF 与遗留 PDF 共存，日志标注 mixed_inbox）")
            logger.error("Inbox 遗留检查未通过，流程中止（未创建轮次记录）")
            return EXIT_ABORTED

        mixed_inbox = bool(leftovers)

        now = datetime.now(timezone.utc)
        manual_from = parse_date_start(args.since) if args.since else None
        manual_to = parse_date_end(args.until) if args.until else None
        manual_window = manual_from is not None or manual_to is not None

        params = {
            "since": args.since,
            "until": args.until,
            "limit": args.limit,
            "dry_run": args.dry_run,
            "no_llm": args.no_llm,
            "force": args.force,
            "retry_failed": args.retry_failed,
            "mixed_inbox": mixed_inbox,
        }

        # 先算出各查询时间窗，用于记录轮次信息
        windows = {
            g.id: query_window(storage, config, g, now, manual_from, manual_to)
            for g in config.groups
        }
        window_from = min(w[0] for w in windows.values())
        window_to = max(w[1] for w in windows.values())

        storage.create_run(
            run_id,
            window_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
            window_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
            manual_window,
            params,
        )

        if args.no_llm:
            logger.info("--no-llm：本轮全部使用规则评分 RULE_BASED")

        notes: list[str] = []
        if mixed_inbox:
            notes.append("mixed_inbox: true —— Inbox 中存在遗留 PDF，本轮新 PDF 与其共存。")
        if manual_window:
            notes.append("manual_window: true —— 显式指定时间窗，未读写检查点。")
        notes.append("P3 已实现下载与审核回填；Stage 6（import-review）与 Stage 7（文件流转）需手动触发。")

        # ---- Stage 1 + 2：抓取与去重
        client = ArxivClient(user_agent=config.user_agent)
        query_results: list[dict[str, Any]] = []
        fetched_records = 0
        papers_new = 0
        requests_made = 0
        cache_hits = 0
        title_conflicts = 0

        for group in config.groups:
            frm, to = windows[group.id]
            logger.info(
                "查询 %s：窗口 %s ~ %s",
                group.id,
                frm.strftime("%Y-%m-%dT%H:%M:%SZ"),
                to.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            try:
                result = client.fetch_group(group, frm, to)
            except ArxivError as exc:
                logger.error("查询 %s 失败：%s（不推进检查点）", group.id, exc)
                if not manual_window:
                    storage.upsert_checkpoint(group.id, "FAILED", run_id, error=str(exc))
                query_results.append(
                    {
                        "query_id": group.id,
                        "total_results": 0,
                        "pages": 0,
                        "requests": 0,
                        "cache_hits": 0,
                        "records": 0,
                        "status": "FAILED",
                        "note": str(exc)[:120],
                    }
                )
                notes.append(f"查询 {group.id} 失败：{exc}")
                continue

            fetched_records += len(result.records)
            requests_made += result.requests_made
            cache_hits += result.cache_hits

            for record in result.records:
                hits = collect_hits(record.title, record.abstract, config)
                outcome = merge_record(
                    storage, record.to_dict(), run_id, (group.id,), hits
                )
                if outcome.is_new:
                    papers_new += 1
                if outcome.title_conflict:
                    title_conflicts += 1

            if result.truncated:
                notes.append(
                    f"查询 {group.id} 命中 {result.total_results} 条，超过单轮可取上限，未取全。"
                )
            if result.dropped_out_of_window:
                logger.info(
                    "查询 %s：客户端按 published 过滤掉 %d 条窗口外记录",
                    group.id,
                    result.dropped_out_of_window,
                )

            if not manual_window:
                storage.upsert_checkpoint(
                    group.id,
                    "OK",
                    run_id,
                    window_from=frm.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    window_to=to.strftime("%Y-%m-%dT%H:%M:%SZ"),
                )

            query_results.append(
                {
                    "query_id": group.id,
                    "total_results": result.total_results,
                    "pages": result.pages_fetched,
                    "requests": result.requests_made,
                    "cache_hits": result.cache_hits,
                    "records": len(result.records),
                    "status": "OK",
                    "note": "截断" if result.truncated else "",
                }
            )
            logger.info(
                "查询 %s 完成：命中 %d，窗内 %d 条，请求 %d，缓存命中 %d",
                group.id,
                result.total_results,
                len(result.records),
                result.requests_made,
                result.cache_hits,
            )

        if title_conflicts:
            notes.append(f"标题差异极大或标题归一冲突 {title_conflicts} 次，见日志警告，需人工判断。")

        # ---- Stage 3：评分（规则预筛 → 预算控制 → LLM 或规则降级）
        use_llm = not args.no_llm and config.llm.enabled
        scoring_stats = score_papers(
            storage,
            config,
            run_id,
            use_llm=use_llm,
            limit=args.limit,
        )
        notes.extend(scoring_stats.notes)
        papers_scored = scoring_stats.llm_scored + scoring_stats.rule_scored

        if scoring_stats.llm_used:
            logger.info(
                "评分完成：LLM %d 篇，规则 %d 篇，失败 %d 篇，预算待补评 %d 篇；"
                "LLM 调用 %d 次，token %d（输入 %d / 输出 %d）",
                scoring_stats.llm_scored,
                scoring_stats.rule_scored,
                scoring_stats.llm_failed,
                scoring_stats.pending_budget,
                scoring_stats.llm_calls,
                scoring_stats.llm_tokens,
                scoring_stats.llm_prompt_tokens,
                scoring_stats.llm_completion_tokens,
            )
        else:
            logger.info("评分完成：%d 篇（规则评分 RULE_BASED）", papers_scored)

        # ---- Stage 4：下载（§9.1–§9.3）
        papers_downloaded = 0
        papers_download_failed = 0
        papers_quarantined = 0

        if args.retry_failed:
            retried = 0
            for paper in storage.list_papers_by_status(("DOWNLOAD_FAILED",)):
                storage.transition_status(int(paper["paper_id"]), "QUEUED")
                retried += 1
            if retried:
                logger.info("--retry-failed：%d 篇 DOWNLOAD_FAILED 已重新置为 QUEUED", retried)
                notes.append(f"retry_failed: {retried} 篇重新排队下载。")

        if args.dry_run:
            logger.info("--dry-run：跳过下载阶段")
            notes.append("dry_run: true —— 未下载任何 PDF。")
        else:
            try:
                check_disk_space()
            except DownloadError as exc:
                logger.error("%s", exc)
                notes.append(f"下载阶段中止：{exc}")
            else:
                downloader = Downloader(
                    storage,
                    run_id,
                    PdfFetcher(user_agent=config.user_agent),
                )
                # 只处理本轮刚评分完、尚未决定去留的论文
                for paper in storage.list_papers_by_status(("SCORED", "QUEUED")):
                    paper_id = int(paper["paper_id"])
                    if paper["human_decision"] == "REJECT":
                        continue  # 人已明确拒绝，不再下载
                    score = paper["final_score"]
                    should_download = (
                        config.download.mode == "all"
                        or (score is not None and float(score) >= config.download.threshold)
                    )
                    if not should_download:
                        if paper["status"] == "SCORED":
                            storage.transition_status(paper_id, "QUARANTINED")
                            papers_quarantined += 1
                        continue

                    if paper["status"] == "SCORED":
                        storage.transition_status(paper_id, "QUEUED")
                    outcome = downloader.download_paper(dict(paper))
                    if outcome.status in ("SUCCESS", "SKIPPED_IDENTICAL"):
                        papers_downloaded += 1
                    else:
                        papers_download_failed += 1

                logger.info(
                    "下载阶段完成：成功 %d，失败 %d，低于门槛转 QUARANTINED %d",
                    papers_downloaded,
                    papers_download_failed,
                    papers_quarantined,
                )
                if papers_download_failed:
                    notes.append(
                        f"{papers_download_failed} 篇下载失败，已标记 DOWNLOAD_FAILED（可加 "
                        "--retry-failed 重试）。"
                    )

        # ---- Stage 5：产物
        papers = storage.papers_for_run(run_id)
        log_rows = build_log_rows(storage, papers, run_id)
        priorities = {
            int(p["paper_id"]): p["human_priority"] for p in papers if p["human_priority"]
        }

        band_counts: dict[str, int] = {}
        method_counts: dict[str, int] = {}
        for row in log_rows:
            if row["final_score"] is not None:
                band = config.scoring.band_for(float(row["final_score"]))
                band_counts[band.name] = band_counts.get(band.name, 0) + 1
            method = row["scoring_method"] or "未评分"
            method_counts[method] = method_counts.get(method, 0) + 1

        stats = {
            "papers_discovered": fetched_records,
            "papers_new": papers_new,
            "papers_scored": papers_scored,
            "papers_downloaded": papers_downloaded,
            "papers_failed": scoring_stats.llm_failed + papers_download_failed,
            "llm_calls": scoring_stats.llm_calls,
        }

        if args.dry_run:
            logger.info("--dry-run：跳过产物生成（数据库已照常写入）")
            notes.append("dry_run: true —— 未生成 exports/ 与 reports/ 产物。")
        else:
            csv_path = write_scoring_csv(
                log_rows, cfg.DIR_LOGS / f"{run_id}_scoring.csv"
            )
            json_path = write_scoring_json(
                log_rows, cfg.DIR_LOGS / f"{run_id}_scoring.json"
            )
            review_rows = sort_review_rows(build_review_rows(log_rows), priorities)
            review_path = write_review_csv(
                review_rows, cfg.EXPORTS_DIR / f"{run_id}_human_review.csv"
            )
            report_path = write_report(
                cfg.REPORTS_DIR / f"{run_id}_report.md",
                run_id,
                {
                    "status": "DONE",
                    "window_from": window_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "window_to": window_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "window_from_local": window_from.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                    "window_to_local": window_to.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                    "manual_window": manual_window,
                    "params": params,
                    "scoring_method_note": (
                        f"LLM {scoring_stats.llm_scored} 篇 / 规则 {scoring_stats.rule_scored} 篇"
                        + (
                            f"；LLM 调用 {scoring_stats.llm_calls} 次，token {scoring_stats.llm_tokens}"
                            f"（输入 {scoring_stats.llm_prompt_tokens} / 输出 "
                            f"{scoring_stats.llm_completion_tokens}）"
                            if scoring_stats.llm_used
                            else "（本轮未使用 LLM）"
                        )
                    ),
                    "fetched_records": fetched_records,
                    "papers_new": papers_new,
                    "papers_scored": papers_scored,
                    "papers_downloaded": papers_downloaded,
                    "papers_quarantined": papers_quarantined,
                    "review_required": sum(1 for r in log_rows if r["review_required"]),
                    "requests_made": requests_made,
                    "cache_hits": cache_hits,
                    "band_counts": band_counts,
                    "method_counts": method_counts,
                },
                log_rows,
                query_results,
                notes,
            )
            logger.info("产物：%s", csv_path)
            logger.info("产物：%s", json_path)
            logger.info("产物：%s", review_path)
            logger.info("产物：%s", report_path)

        storage.finish_run(run_id, "DONE", stats, notes="; ".join(notes))
        logger.info(
            "轮次 %s 完成：抓取 %d 条，新增 %d 篇，评分 %d 篇，arXiv 请求 %d 次，缓存命中 %d 次",
            run_id,
            fetched_records,
            papers_new,
            papers_scored,
            requests_made,
            cache_hits,
        )
        return EXIT_OK


# ---------------------------------------------------------------- status


def cmd_status(args: argparse.Namespace) -> int:
    try:
        config = cfg.load_config()
    except ConfigError as exc:
        print(f"[配置校验失败] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    cfg.ensure_dirs()
    setup_logging(None)

    with Storage() as storage:
        storage.init_schema()
        print("=" * 60)
        print("低视角小目标检测论文发现与筛选系统 —— 状态")
        print("=" * 60)
        print(f"数据库：{storage.db_path}")
        print(f"论文总数：{storage.count_papers()}")

        last = storage.last_run()
        if last is not None:
            print(f"\n最近一轮：{last['run_id']}（{last['status']}）")
            print(f"  开始：{last['started_at']}  结束：{last['finished_at'] or '未结束'}")
            print(f"  时间窗：{last['window_from']} ~ {last['window_to']}")
            print(
                f"  抓取 {last['papers_discovered']} / 新增 {last['papers_new']} / "
                f"评分 {last['papers_scored']} / 下载 {last['papers_downloaded']} / "
                f"失败 {last['papers_failed']}"
            )
            print(f"  LLM 调用：{last['llm_calls']} / 预算 {config.llm.max_calls_per_run}")
        else:
            print("\n最近一轮：（尚无运行记录）")

        print("\n各 status 计数：")
        counts = storage.count_by_status()
        for status in cfg.STATUSES:
            print(f"  {status:<18} {counts.get(status, 0)}")
        unknown = set(counts) - set(cfg.STATUSES)
        for status in sorted(unknown):
            print(f"  {status:<18} {counts[status]}  (非枚举值)")

        print(f"\n待人工复核（review_required=1）：{storage.count_review_required()}")
        print(f"待评分（PENDING_SCORE）：{counts.get('PENDING_SCORE', 0)}")

        print("\n查询检查点：")
        checkpoints = {row["query_id"]: row for row in storage.list_checkpoints()}
        for group in config.groups:
            cp = checkpoints.get(group.id)
            if cp is None:
                print(f"  {group.id:<20} NEVER_RUN")
            else:
                print(
                    f"  {group.id:<20} {cp['status']:<9} last_success={cp['last_success_at'] or '-'} "
                    f"window={cp['last_window_from'] or '-'}~{cp['last_window_to'] or '-'}"
                    + (f" error={cp['last_error'][:60]}" if cp["last_error"] else "")
                )

        trash_files = (
            [f for f in cfg.DIR_TRASH.rglob("*") if f.is_file()]
            if cfg.DIR_TRASH.is_dir()
            else []
        )
        trash_size = sum(f.stat().st_size for f in trash_files)
        print(
            f"\n06_Trash/ 待清理：{len(trash_files)} 个文件，"
            f"{trash_size / 1024 / 1024:.2f} MB（仅 purge-trash 可删除）"
        )

        inbox_files = list(cfg.DIR_INBOX.glob("*.pdf")) if cfg.DIR_INBOX.is_dir() else []
        print(f"01_Inbox/ 当前 PDF：{len(inbox_files)} 个")

    return EXIT_OK


# ---------------------------------------------------------------- review


def cmd_review(args: argparse.Namespace) -> int:
    """只读查看某轮的人工审核清单（不重新生成、不覆盖已填内容）。"""
    cfg.ensure_dirs()
    setup_logging(None)

    run_id = args.run_id
    if not run_id:
        with Storage() as storage:
            storage.init_schema()
            last = storage.last_run()
            if last is None:
                print("尚无运行记录，请先执行 python main.py run", file=sys.stderr)
                return EXIT_ABORTED
            run_id = last["run_id"]

    path = cfg.EXPORTS_DIR / f"{run_id}_human_review.csv"
    if not path.is_file():
        print(f"未找到审核清单：{path}", file=sys.stderr)
        print("该轮可能使用了 --dry-run（不生成产物）。", file=sys.stderr)
        return EXIT_ABORTED

    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    filled = sum(1 for r in rows if (r.get("decision") or "").strip())
    print(f"审核清单：{path}")
    print(f"轮次：{run_id}    条目：{len(rows)}    已填 decision：{filled}")
    print("-" * 100)
    print(f"{'paper_id':>8}  {'分数':>5}  {'置信':<6} {'阅读':<4} {'decision':<8} 标题")
    print("-" * 100)
    for row in rows[: args.top]:
        title = (row.get("title") or "").replace("\n", " ")
        if len(title) > 52:
            title = title[:49] + "..."
        decision = (row.get("decision") or "").strip() or "-"
        print(
            f"{row.get('paper_id', ''):>8}  {row.get('final_score') or '-':>5}  "
            f"{(row.get('confidence') or '-'):<6} {(row.get('reading_mode') or '-'):<4} "
            f"{decision:<8} {title}"
        )
    if len(rows) > args.top:
        print(f"... 其余 {len(rows) - args.top} 条请用 Excel 打开该 CSV 查看")
    print("-" * 100)
    print("填写 decision / human_priority / user_notes 后保存，再执行：")
    print(f"  python main.py import-review {path}   （P3 实现）")
    return EXIT_OK


# ---------------------------------------------------------------- import-review / restore


def _make_downloader_factory(config: Config, storage: Storage, run_id: str):
    def factory() -> Downloader:
        return Downloader(storage, run_id, PdfFetcher(user_agent=config.user_agent))

    return factory


def cmd_import_review(args: argparse.Namespace) -> int:
    """把填好的审核清单回填数据库，并按决定移动 PDF（§10.2）。"""
    try:
        config = cfg.load_config()
    except ConfigError as exc:
        print(f"[配置校验失败] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    cfg.ensure_dirs()
    setup_logging(None)

    csv_path = Path(args.csv_path).expanduser()
    if not csv_path.is_absolute():
        csv_path = (Path.cwd() / csv_path).resolve()

    with Storage() as storage:
        storage.init_schema()
        run_id = storage.get_meta("last_run_id") or "import_review"
        report = import_review(
            storage,
            csv_path,
            downloader_factory=_make_downloader_factory(config, storage, run_id),
        )
        for line in report.summary_lines():
            print(line)
        if report.errors:
            print("\n注意：以上错误行已被跳过，不影响其余行的导入。")
    return EXIT_OK


def cmd_restore(args: argparse.Namespace) -> int:
    """把低分/已拒绝的论文补下载（§11 / §18.2 验收 12）。"""
    try:
        config = cfg.load_config()
    except ConfigError as exc:
        print(f"[配置校验失败] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    cfg.ensure_dirs()
    setup_logging(None)

    with Storage() as storage:
        storage.init_schema()
        run_id = storage.get_meta("last_run_id") or "restore"
        report = restore_papers(
            storage,
            [int(pid) for pid in args.paper_ids],
            downloader_factory=_make_downloader_factory(config, storage, run_id),
        )
        for line in report.summary_lines():
            print(line)
    return EXIT_OK


# ---------------------------------------------------------------- 文件流转（P4）


def _flow_command(func, *args, **kwargs) -> int:
    try:
        cfg.load_config()
    except ConfigError as exc:
        print(f"[配置校验失败] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    cfg.ensure_dirs()
    setup_logging(None)

    with Storage() as storage:
        storage.init_schema()
        report = func(storage, *args, **kwargs)
        for line in report.summary_lines():
            print(line)
    return EXIT_OK


def cmd_mark_read(args: argparse.Namespace) -> int:
    return _flow_command(mark_read, [int(pid) for pid in args.paper_ids])


def cmd_sync_files(args: argparse.Namespace) -> int:
    return _flow_command(sync_files)


def cmd_trash(args: argparse.Namespace) -> int:
    return _flow_command(trash_papers, [int(pid) for pid in args.paper_ids])


def cmd_clean_inbox(args: argparse.Namespace) -> int:
    return _flow_command(clean_inbox, archive_leftovers=args.archive_leftovers)


# ---------------------------------------------------------------- 长期维护（P5）


def cmd_backup(args: argparse.Namespace) -> int:
    """生成数据库一致性副本；`--restore` 从副本恢复（§18.2 验收 23）。"""
    cfg.ensure_dirs()
    setup_logging(None)

    if args.restore:
        backup_path = Path(args.restore).expanduser()
        if not backup_path.is_absolute():
            backup_path = (Path.cwd() / backup_path).resolve()
        result = restore_database(backup_path, confirm=input)
        print(result.message)
        return EXIT_OK if result.verified else EXIT_ABORTED

    result = backup_database()
    if result.backup_path is None:
        print(result.message, file=sys.stderr)
        return EXIT_ABORTED
    print(f"备份：{result.backup_path}")
    print(f"大小：{result.size_bytes / 1024 / 1024:.2f} MB")
    print(f"论文 {result.papers} 篇，评分历史 {result.history_rows} 条")
    print(f"校验：{result.message}")
    return EXIT_OK if result.verified else EXIT_ABORTED


def cmd_keyword_stats(args: argparse.Namespace) -> int:
    try:
        cfg.load_config()
    except ConfigError as exc:
        print(f"[配置校验失败] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    cfg.ensure_dirs()
    setup_logging(None)

    with Storage() as storage:
        storage.init_schema()
        report = keyword_stats(storage, days=args.days, top=args.top)

        def render(title: str, rows) -> None:
            print(f"\n{title}")
            if not rows:
                print("  （无数据）")
                return
            print(f"  {'关键词':<28} {'命中':>6} {'均分':>6} {'高分率':>7} {'KEEP':>5} {'KEEP率':>7}")
            for row in rows:
                avg = "-" if row.avg_score is None else f"{row.avg_score:.2f}"
                high = "-" if row.high_rate is None else f"{row.high_rate * 100:.0f}%"
                print(
                    f"  {row.keyword:<28} {row.papers:>6} {avg:>6} {high:>7} "
                    f"{row.keep_count:>5} {row.keep_rate * 100:>6.0f}%"
                )

        print(f"统计范围：最近 {report.days} 天，论文 {report.total_papers} 篇")
        render("规则关键词", report.keyword_rows)
        render("查询分组", report.group_rows)
        render("排除词", report.exclude_rows)
        print(f"\n关键词盲区（无规则关键词命中但 LLM 判高分）：{len(report.blind_spots)} 篇")
        for item in report.blind_spots[: report.top]:
            print(f"  {item['final_score']:.1f}  {item['title'][:70]}")
        if report.report_path:
            print(f"\n报告：{report.report_path}")
    return EXIT_OK


def cmd_prune_report(args: argparse.Namespace) -> int:
    try:
        cfg.load_config()
    except ConfigError as exc:
        print(f"[配置校验失败] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    cfg.ensure_dirs()
    setup_logging(None)

    with Storage() as storage:
        storage.init_schema()
        report = prune_report(storage, days=args.days)
        print(f"已归档论文 {report.total_archived} 篇，读完超过 {report.days} 天的候选 {len(report.candidates)} 篇")
        for item in report.candidates:
            notes = (item.user_notes or "")[:30]
            print(
                f"  paper_id={item.paper_id:<5} {item.days_since:>4} 天  "
                f"{item.final_score if item.final_score is not None else '-':>5}  "
                f"{'文件在' if item.file_exists else '文件缺'}  {item.title[:50]}  {notes}"
            )
        if report.report_path:
            print(f"\n报告：{report.report_path}")
        print("\n本命令只生成清单，不移动、不删除任何文件。")
    return EXIT_OK


def cmd_purge_trash(args: argparse.Namespace) -> int:
    """唯一允许删除的命令（§9.5）。必须手动输入 DELETE。"""
    try:
        cfg.load_config()
    except ConfigError as exc:
        print(f"[配置校验失败] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    cfg.ensure_dirs()
    setup_logging(None)

    with Storage() as storage:
        storage.init_schema()
        items = list_trash(storage)
        if not items:
            print("06_Trash/ 为空，无需清理")
            return EXIT_OK

        print(f"06_Trash/ 中共 {len(items)} 个文件：\n")
        for item in items:
            paper = f"paper_id={item.paper_id}" if item.paper_id else "（无关联记录）"
            print(
                f"  {item.size / 1024 / 1024:>8.2f} MB  {item.moved_at}  {paper:<16} "
                f"{item.path.name[:52]}"
            )
        total = sum(item.size for item in items)
        print(f"\n合计 {total / 1024 / 1024:.2f} MB")
        print("注意：数据库记录不会被删除（trashed_at 保留）。")

        report = purge_trash(storage, confirm=input)
        print(f"\n{report.message}")
        for skipped in report.skipped:
            print(f"  [跳过] {skipped}")
    return EXIT_OK


# ---------------------------------------------------------------- 解析器


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="低视角小目标检测论文发现与筛选系统（P5：全流程 + 长期维护工具）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="执行 Stage 0–5：抓取 → 去重 → 评分 → 产物")
    run.add_argument("--since", help="起始日期 YYYY-MM-DD（UTC），显式指定时不读写检查点")
    run.add_argument("--until", help="结束日期 YYYY-MM-DD（UTC）")
    run.add_argument("--limit", type=int, help="本轮最多处理的论文数（规则预筛后按 rule_score 降序截断）")
    run.add_argument("--dry-run", action="store_true", help="跳过下载与产物生成，数据库照常写入")
    run.add_argument("--no-llm", action="store_true", help="强制使用规则评分，不调用 LLM")
    run.add_argument("--force", action="store_true", help="跳过 Inbox 遗留检查")
    run.add_argument("--retry-failed", action="store_true", help="把 DOWNLOAD_FAILED 重新置为 QUEUED")
    run.set_defaults(func=cmd_run)

    status = sub.add_parser("status", help="查看数据库与轮次状态")
    status.set_defaults(func=cmd_status)

    review = sub.add_parser("review", help="只读查看某轮的人工审核清单")
    review.add_argument("--run-id", help="指定 run_id，默认最近一轮")
    review.add_argument("--top", type=int, default=30, help="终端显示前 N 条（默认 30）")
    review.set_defaults(func=cmd_review)

    imp = sub.add_parser("import-review", help="把填好的审核清单回填数据库并移动 PDF")
    imp.add_argument("csv_path", help="审核清单 CSV 路径")
    imp.set_defaults(func=cmd_import_review)

    res = sub.add_parser("restore", help="把低分或已拒绝的论文补下载")
    res.add_argument("paper_ids", nargs="+", help="一个或多个 paper_id")
    res.set_defaults(func=cmd_restore)

    mr = sub.add_parser("mark-read", help="读完归档：03_Reading → 04_Archive")
    mr.add_argument("paper_ids", nargs="+", help="一个或多个 paper_id")
    mr.set_defaults(func=cmd_mark_read)

    sf = sub.add_parser("sync-files", help="按 status 修复 PDF 位置（幂等）")
    sf.set_defaults(func=cmd_sync_files)

    tr = sub.add_parser("trash", help="把 PDF 移入 06_Trash（不删除）")
    tr.add_argument("paper_ids", nargs="+", help="一个或多个 paper_id")
    tr.set_defaults(func=cmd_trash)

    ci = sub.add_parser("clean-inbox", help="处理 Inbox 遗留 PDF")
    ci.add_argument(
        "--archive-leftovers",
        action="store_true",
        help="把遗留 PDF 移动到 04_Archive/leftover_{run_id}/（不加则只列出清单）",
    )
    ci.set_defaults(func=cmd_clean_inbox)

    bk = sub.add_parser("backup", help="生成数据库一致性副本")
    bk.add_argument("--restore", help="从指定备份文件恢复（会先自动备份当前库，并要求输入 RESTORE）")
    bk.set_defaults(func=cmd_backup)

    ks = sub.add_parser("keyword-stats", help="关键词效果分析（调关键词表的依据）")
    ks.add_argument("--days", type=int, default=90, help="统计最近 N 天（默认 90）")
    ks.add_argument("--top", type=int, default=30, help="每张表最多显示 N 行（默认 30）")
    ks.set_defaults(func=cmd_keyword_stats)

    pr = sub.add_parser("prune-report", help="生成「读完很久、可以清理」的候选清单")
    pr.add_argument("--days", type=int, default=90, help="读完超过 N 天（默认 90）")
    pr.set_defaults(func=cmd_prune_report)

    pt = sub.add_parser("purge-trash", help="删除 06_Trash/ 内的文件（需输入 DELETE 确认）")
    pt.set_defaults(func=cmd_purge_trash)

    return parser


def main(argv: list[str] | None = None) -> int:
    # API key 只从环境变量读取（§13.4）；.env 已被 .gitignore 覆盖
    try:
        from dotenv import load_dotenv

        load_dotenv(cfg.PROJECT_ROOT / ".env")
    except ImportError:
        logger.warning("python-dotenv 未安装，无法自动加载 .env")

    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
