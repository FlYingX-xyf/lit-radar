"""SQLite 访问层。

§5.1 硬性要求：**状态转移必须通过本模块的 transition_status 完成**，
禁止在别处直接 UPDATE papers SET status。

§8：启动时设置 PRAGMA journal_mode=WAL / foreign_keys=ON / busy_timeout=5000。
schema 版本管理为自用简化版：版本不匹配直接报错退出并打印差异，由用户手动改表。
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import config as cfg

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id_base       TEXT    NOT NULL UNIQUE,
    version             INTEGER,
    title               TEXT    NOT NULL,
    normalized_title    TEXT,
    authors             TEXT,
    abstract            TEXT,
    abstract_hash       TEXT,
    primary_category    TEXT,
    categories          TEXT,
    submitted_date      TEXT,
    updated_date        TEXT,
    abs_url             TEXT,
    pdf_url             TEXT,
    comment             TEXT,
    source              TEXT    NOT NULL DEFAULT 'arxiv',
    discovered_run_id   TEXT,
    matched_queries     TEXT,
    matched_keywords    TEXT,
    category            TEXT,
    rule_score          REAL,
    final_score         REAL,
    scoring_method      TEXT,
    confidence          TEXT,
    status              TEXT    NOT NULL,
    review_required     INTEGER NOT NULL DEFAULT 0,
    review_reason       TEXT,
    human_decision      TEXT,
    human_priority      TEXT,
    user_notes          TEXT,
    decided_at          TEXT,
    reading_mode        TEXT,
    exported_at         TEXT,
    trashed_at          TEXT,
    restored_at         TEXT,
    created_at          TEXT    NOT NULL,
    updated_at          TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_papers_normalized_title ON papers(normalized_title);
CREATE INDEX IF NOT EXISTS idx_papers_status           ON papers(status);
CREATE INDEX IF NOT EXISTS idx_papers_final_score      ON papers(final_score);
CREATE INDEX IF NOT EXISTS idx_papers_review_required  ON papers(review_required);
CREATE INDEX IF NOT EXISTS idx_papers_submitted_date   ON papers(submitted_date);

CREATE TABLE IF NOT EXISTS scoring_history (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id           INTEGER NOT NULL REFERENCES papers(paper_id),
    run_id             TEXT,
    scoring_method     TEXT,
    model_name         TEXT,
    prompt_version     TEXT,
    abstract_hash      TEXT,
    task_score         REAL,
    cv_score           REAL,
    method_score       REAL,
    research_score     REAL,
    final_score        REAL,
    confidence         TEXT,
    score_reason       TEXT,
    matched_evidence   TEXT,
    matched_keywords   TEXT,
    uncertainty        TEXT,
    created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_paper ON scoring_history(paper_id);
CREATE INDEX IF NOT EXISTS idx_history_run   ON scoring_history(run_id);

CREATE TABLE IF NOT EXISTS downloads (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id      INTEGER NOT NULL REFERENCES papers(paper_id),
    run_id        TEXT,
    arxiv_version INTEGER,
    file_path     TEXT,
    file_size     INTEGER,
    sha256        TEXT,
    status        TEXT,
    attempt_count INTEGER,
    last_error    TEXT,
    duration_ms   INTEGER,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_downloads_paper ON downloads(paper_id);

CREATE TABLE IF NOT EXISTS source_checkpoints (
    query_id        TEXT PRIMARY KEY,
    last_success_at TEXT,
    last_window_from TEXT,
    last_window_to  TEXT,
    last_run_id     TEXT,
    status          TEXT,
    last_error      TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id            TEXT PRIMARY KEY,
    started_at        TEXT,
    finished_at       TEXT,
    status            TEXT,
    window_from       TEXT,
    window_to         TEXT,
    manual_window     INTEGER,
    params            TEXT,
    papers_discovered INTEGER,
    papers_new        INTEGER,
    papers_scored     INTEGER,
    papers_downloaded INTEGER,
    papers_failed     INTEGER,
    llm_calls         INTEGER,
    notes             TEXT
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


class SchemaVersionError(Exception):
    """schema 版本不匹配（§12：报错退出并打印差异，手动改表后更新 meta.schema_version）。"""


class StorageError(Exception):
    """数据库访问层错误。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False)


def json_loads(value: str | None, default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


class Storage:
    """SQLite 访问层。所有写操作都在事务内完成。"""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else cfg.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self._apply_pragmas()

    def _apply_pragmas(self) -> None:
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Storage":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------ 基础设施

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        """带锁重试的执行入口（§12：数据库锁定有限重试，绝不删除或重建数据库）。"""
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                return self.conn.execute(sql, tuple(params))
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower():
                    raise
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
        raise StorageError(f"数据库锁定，重试 3 次后仍失败：{last_exc}")

    def commit(self) -> None:
        self.conn.commit()

    # ------------------------------------------------------------ schema

    def init_schema(self) -> None:
        """建表 + schema 版本校验。"""
        self.conn.executescript(SCHEMA_DDL)
        self.conn.commit()

        row = self.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            now = utc_now()
            self.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?)", (str(cfg.SCHEMA_VERSION),)
            )
            self.execute("INSERT INTO meta(key, value) VALUES ('created_at', ?)", (now,))
            self.commit()
            return

        db_version = int(row["value"])
        if db_version == cfg.SCHEMA_VERSION:
            return
        if db_version < cfg.SCHEMA_VERSION:
            message = (
                f"数据库 schema 版本 {db_version} 低于代码版本 {cfg.SCHEMA_VERSION}。\n"
                "本项目不实现自动迁移链。请手动执行需要的 ALTER TABLE 改动，"
                "然后更新 meta.schema_version：\n"
                f"  sqlite3 {self.db_path} \"UPDATE meta SET value='{cfg.SCHEMA_VERSION}' "
                f"WHERE key='schema_version';\"\n"
                "差异说明：代码期望的字段见 src/storage.py 的 SCHEMA_DDL。"
            )
        else:
            message = (
                f"数据库 schema 版本 {db_version} 高于代码版本 {cfg.SCHEMA_VERSION}，"
                "说明代码被回退到了旧版本。请恢复对应版本的代码，或备份数据库后重建。"
            )
        raise SchemaVersionError(message)

    def set_meta(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self.commit()

    def get_meta(self, key: str) -> str | None:
        row = self.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    # ------------------------------------------------------------ runs

    def next_run_id(self, now: datetime | None = None) -> str:
        """生成 run_id，格式 YYYYMMDD_NNN，序号按当天已有轮次递增（§2 Stage 0）。"""
        now = now or datetime.now(timezone.utc)
        prefix = now.strftime("%Y%m%d")
        row = self.execute(
            "SELECT COUNT(*) AS n FROM runs WHERE run_id LIKE ?", (f"{prefix}_%",)
        ).fetchone()
        seq = int(row["n"]) + 1
        return f"{prefix}_{seq:03d}"

    def create_run(
        self,
        run_id: str,
        window_from: str,
        window_to: str,
        manual_window: bool,
        params: dict[str, Any],
    ) -> None:
        self.execute(
            "INSERT INTO runs(run_id, started_at, status, window_from, window_to, manual_window, params) "
            "VALUES (?, ?, 'RUNNING', ?, ?, ?, ?)",
            (run_id, utc_now(), window_from, window_to, int(manual_window), json_dumps(params)),
        )
        self.commit()

    def abandon_running_runs(self) -> list[str]:
        """§6.3：存在 status=RUNNING 的轮次时标记为 ABANDONED（不做半恢复）。"""
        rows = self.execute("SELECT run_id FROM runs WHERE status = 'RUNNING'").fetchall()
        run_ids = [r["run_id"] for r in rows]
        if run_ids:
            self.execute(
                "UPDATE runs SET status = 'ABANDONED', finished_at = ?, "
                "notes = COALESCE(notes, '') || ' 标记 ABANDONED：程序中途终止，幂等重跑覆盖。' "
                "WHERE status = 'RUNNING'",
                (utc_now(),),
            )
            self.commit()
        return run_ids

    def finish_run(self, run_id: str, status: str, stats: dict[str, Any], notes: str = "") -> None:
        self.execute(
            "UPDATE runs SET finished_at = ?, status = ?, papers_discovered = ?, papers_new = ?, "
            "papers_scored = ?, papers_downloaded = ?, papers_failed = ?, llm_calls = ?, notes = ? "
            "WHERE run_id = ?",
            (
                utc_now(),
                status,
                stats.get("papers_discovered", 0),
                stats.get("papers_new", 0),
                stats.get("papers_scored", 0),
                stats.get("papers_downloaded", 0),
                stats.get("papers_failed", 0),
                stats.get("llm_calls", 0),
                notes,
                run_id,
            ),
        )
        self.set_meta("last_run_id", run_id)

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        return self.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()

    def last_run(self) -> sqlite3.Row | None:
        return self.execute(
            "SELECT * FROM runs ORDER BY started_at DESC, run_id DESC LIMIT 1"
        ).fetchone()

    def list_runs(self) -> list[sqlite3.Row]:
        return self.execute("SELECT * FROM runs ORDER BY run_id").fetchall()

    # ------------------------------------------------------------ papers

    JSON_COLUMNS = frozenset(
        {"authors", "categories", "matched_queries", "matched_keywords"}
    )

    @classmethod
    def _encode(cls, column: str, value: Any) -> Any:
        """JSON 列接受 list/dict 或已序列化的字符串。"""
        if column in cls.JSON_COLUMNS and isinstance(value, (list, dict)):
            return json_dumps(value)
        return value

    def get_paper_by_arxiv_id(self, arxiv_id_base: str) -> sqlite3.Row | None:
        return self.execute(
            "SELECT * FROM papers WHERE arxiv_id_base = ?", (arxiv_id_base,)
        ).fetchone()

    def get_paper(self, paper_id: int) -> sqlite3.Row | None:
        return self.execute("SELECT * FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()

    def insert_paper(self, record: dict[str, Any]) -> int:
        """插入新论文记录，status 固定为 DISCOVERED。"""
        now = utc_now()
        cols = [
            "arxiv_id_base",
            "version",
            "title",
            "normalized_title",
            "authors",
            "abstract",
            "abstract_hash",
            "primary_category",
            "categories",
            "submitted_date",
            "updated_date",
            "abs_url",
            "pdf_url",
            "comment",
            "source",
            "discovered_run_id",
            "matched_queries",
            "matched_keywords",
            "status",
            "created_at",
            "updated_at",
        ]
        values = [self._encode(c, record.get(c)) for c in cols]
        values[cols.index("source")] = record.get("source") or cfg.SOURCE_ARXIV
        values[cols.index("status")] = "DISCOVERED"
        values[cols.index("created_at")] = now
        values[cols.index("updated_at")] = now
        placeholders = ", ".join("?" for _ in cols)
        cur = self.execute(
            f"INSERT INTO papers({', '.join(cols)}) VALUES ({placeholders})", values
        )
        self.commit()
        return int(cur.lastrowid)

    def update_paper_fields(self, paper_id: int, fields: dict[str, Any]) -> None:
        """更新 papers 的非 status 字段。status 只能走 transition_status。"""
        if "status" in fields:
            raise StorageError("status 只能通过 transition_status 修改")
        if not fields:
            return
        assignments = ", ".join(f"{k} = ?" for k in fields)
        values = [self._encode(k, v) for k, v in fields.items()] + [utc_now(), paper_id]
        self.execute(
            f"UPDATE papers SET {assignments}, updated_at = ? WHERE paper_id = ?", values
        )
        self.commit()

    def merge_matched(
        self,
        paper_id: int,
        queries: Iterable[str],
        keywords: Iterable[dict[str, Any]],
    ) -> None:
        """累积 matched_queries 与 matched_keywords（§2 Stage 2：命中多次只保留一条）。"""
        row = self.execute(
            "SELECT matched_queries, matched_keywords FROM papers WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()
        if row is None:
            raise StorageError(f"paper_id 不存在：{paper_id}")

        existing_queries = json_loads(row["matched_queries"], [])
        merged_queries = list(existing_queries)
        for q in queries:
            if q not in merged_queries:
                merged_queries.append(q)

        existing_kw = json_loads(row["matched_keywords"], [])
        merged_kw = [dict(k) for k in existing_kw if isinstance(k, dict)]
        index = {(k.get("kw"), k.get("field")): i for i, k in enumerate(merged_kw)}
        for item in keywords:
            key = (item.get("kw"), item.get("field"))
            if key in index:
                pos = index[key]
                if float(item.get("w", 0)) > float(merged_kw[pos].get("w", 0)):
                    merged_kw[pos] = dict(item)
            else:
                index[key] = len(merged_kw)
                merged_kw.append(dict(item))

        self.update_paper_fields(
            paper_id,
            {
                "matched_queries": json_dumps(merged_queries),
                "matched_keywords": json_dumps(merged_kw),
            },
        )

    def add_review_reason(self, paper_id: int, reason: str) -> None:
        """置 review_required = 1 并追加原因（原因去重、分号分隔）。"""
        row = self.execute(
            "SELECT review_reason FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if row is None:
            raise StorageError(f"paper_id 不存在：{paper_id}")
        reasons = [r for r in (row["review_reason"] or "").split(";") if r]
        if reason not in reasons:
            reasons.append(reason)
        self.update_paper_fields(
            paper_id,
            {"review_required": 1, "review_reason": ";".join(reasons)},
        )

    def transition_status(self, paper_id: int, new_status: str) -> bool:
        """状态转移的唯一入口（§5.1）。非法转移抛 StorageError；同状态为幂等空操作。"""
        if new_status not in cfg.STATUSES:
            raise StorageError(f"非法状态：{new_status}")
        row = self.execute(
            "SELECT status FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if row is None:
            raise StorageError(f"paper_id 不存在：{paper_id}")
        current = row["status"]
        if current == new_status:
            return False
        allowed = cfg.ALLOWED_TRANSITIONS.get(current, frozenset())
        if new_status not in allowed:
            raise StorageError(
                f"非法状态转移：paper_id={paper_id} {current} -> {new_status}"
                f"（允许：{sorted(allowed) or '无'}）"
            )
        self.execute(
            "UPDATE papers SET status = ?, updated_at = ? WHERE paper_id = ?",
            (new_status, utc_now(), paper_id),
        )
        self.commit()
        return True

    def papers_needing_score(self) -> list[sqlite3.Row]:
        """需要评分的论文：从未评分，或当前 abstract_hash 与最近一次评分时不同。

        §6.3 幂等：按 paper_id + abstract_hash 判断是否已评，已评则跳过。
        （P2 接入 LLM 后还需叠加 prompt_version 判定，届时在 scorer.py 中处理。）
        用 IS 而非 = 做比较，避免 abstract_hash 为 NULL 时比较结果为 NULL。
        """
        return self.execute(
            """
            SELECT p.* FROM papers p
            WHERE p.status IN ('DISCOVERED', 'PENDING_SCORE')
               OR NOT EXISTS (
                    SELECT 1 FROM scoring_history h
                    WHERE h.paper_id = p.paper_id
                      AND h.abstract_hash IS p.abstract_hash
                      AND h.scoring_method IS p.scoring_method
               )
            ORDER BY p.paper_id
            """
        ).fetchall()

    def save_score(
        self,
        paper_id: int,
        run_id: str,
        score: dict[str, Any],
        target_status: str = "SCORED",
    ) -> None:
        """写入评分：更新 papers 当前生效分 + 追加 scoring_history（永不覆盖）。

        target_status:
        - "SCORED"：评分完成（默认）
        - "PENDING_SCORE"：预算不足，用规则分作为当前生效分，等下一轮 LLM 补评（§7.6）
        """
        paper = self.get_paper(paper_id)
        if paper is None:
            raise StorageError(f"paper_id 不存在：{paper_id}")

        self.execute(
            "UPDATE papers SET rule_score = ?, final_score = ?, scoring_method = ?, "
            "confidence = ?, category = ?, reading_mode = ?, updated_at = ? WHERE paper_id = ?",
            (
                score.get("rule_score"),
                score.get("final_score"),
                score.get("scoring_method"),
                score.get("confidence"),
                score.get("category"),
                score.get("reading_mode"),
                utc_now(),
                paper_id,
            ),
        )
        self.execute(
            "INSERT INTO scoring_history(paper_id, run_id, scoring_method, model_name, "
            "prompt_version, abstract_hash, task_score, cv_score, method_score, "
            "research_score, final_score, confidence, score_reason, matched_evidence, "
            "matched_keywords, uncertainty, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                paper_id,
                run_id,
                score.get("scoring_method"),
                score.get("model_name"),
                score.get("prompt_version"),
                paper["abstract_hash"],
                score.get("task_score"),
                score.get("cv_score"),
                score.get("method_score"),
                score.get("research_score"),
                score.get("final_score"),
                score.get("confidence"),
                score.get("score_reason"),
                json_dumps(score.get("matched_evidence") or []),
                json_dumps(score.get("matched_keywords") or []),
                score.get("uncertainty"),
                utc_now(),
            ),
        )
        self.commit()

        if target_status == "SCORED":
            if paper["status"] in ("DISCOVERED", "PENDING_SCORE"):
                self.transition_status(paper_id, "SCORED")
        elif target_status == "PENDING_SCORE":
            if paper["status"] == "DISCOVERED":
                self.transition_status(paper_id, "PENDING_SCORE")

    def mark_pending_score(self, paper_id: int, rule_score: float | None, reason: str) -> None:
        """LLM 评分失败的论文（§7.6）：**不写入 scoring_history**，只置 PENDING_SCORE + 复核。

        papers.rule_score 仍记录规则预筛分（用于排序与日志），但 final_score 保持为空，
        避免把失败当成一次有效评分。
        """
        paper = self.get_paper(paper_id)
        if paper is None:
            raise StorageError(f"paper_id 不存在：{paper_id}")
        self.update_paper_fields(paper_id, {"rule_score": rule_score})
        if paper["status"] == "DISCOVERED":
            self.transition_status(paper_id, "PENDING_SCORE")
        self.add_review_reason(paper_id, reason)

    def latest_history(self, paper_id: int) -> sqlite3.Row | None:
        return self.execute(
            "SELECT * FROM scoring_history WHERE paper_id = ? ORDER BY id DESC LIMIT 1",
            (paper_id,),
        ).fetchone()

    # ------------------------------------------------------------ downloads

    def record_download(
        self,
        paper_id: int,
        run_id: str,
        arxiv_version: int,
        file_path: str | None,
        file_size: int,
        sha256: str | None,
        status: str,
        attempt_count: int,
        last_error: str | None = None,
        duration_ms: int = 0,
    ) -> int:
        """追加一条下载记录（§8.3：同一 paper_id 可以有多行）。"""
        cur = self.execute(
            "INSERT INTO downloads(paper_id, run_id, arxiv_version, file_path, file_size, "
            "sha256, status, attempt_count, last_error, duration_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                paper_id,
                run_id,
                arxiv_version,
                file_path,
                file_size,
                sha256,
                status,
                attempt_count,
                last_error,
                duration_ms,
                utc_now(),
            ),
        )
        self.commit()
        return int(cur.lastrowid)

    def download_attempt_count(self, paper_id: int) -> int:
        row = self.execute(
            "SELECT COUNT(*) AS n FROM downloads WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        return int(row["n"])

    def latest_success_download(self, paper_id: int) -> sqlite3.Row | None:
        """当前生效的下载记录 = 最近一次 status = SUCCESS。"""
        return self.execute(
            "SELECT * FROM downloads WHERE paper_id = ? AND status = 'SUCCESS' "
            "ORDER BY id DESC LIMIT 1",
            (paper_id,),
        ).fetchone()

    def update_download_path(self, paper_id: int, old_path: str, new_path: str) -> None:
        """文件被移动后同步 downloads.file_path（保留历史行，只改最近一次 SUCCESS）。"""
        self.execute(
            "UPDATE downloads SET file_path = ? WHERE paper_id = ? AND file_path = ? "
            "AND status = 'SUCCESS'",
            (new_path, paper_id, old_path),
        )
        self.commit()

    # ------------------------------------------------------------ 人工决定

    def set_human_decision(
        self,
        paper_id: int,
        decision: str,
        priority: str | None = None,
        notes: str | None = None,
    ) -> None:
        """§10.2 第 4 条：更新 human_decision / human_priority / user_notes / decided_at。

        decision 必须已由调用方校验为 KEEP / REJECT / RESTORE。
        """
        if decision not in cfg.HUMAN_DECISIONS:
            raise StorageError(f"非法 human_decision：{decision}")
        if priority is not None and priority not in cfg.HUMAN_PRIORITIES:
            raise StorageError(f"非法 human_priority：{priority}")
        fields: dict[str, Any] = {
            "human_decision": decision,
            "decided_at": utc_now(),
        }
        if priority is not None:
            fields["human_priority"] = priority
        if notes is not None:
            fields["user_notes"] = notes
        self.update_paper_fields(paper_id, fields)

    def set_restored(self, paper_id: int) -> None:
        """§10.2 第 8 条：restore 触发下载时记录 restored_at。"""
        self.update_paper_fields(paper_id, {"restored_at": utc_now()})

    def set_trashed(self, paper_id: int) -> None:
        """§5.1：文件移入 `06_Trash/` 后 status 不变，只置 trashed_at 时间戳。"""
        self.update_paper_fields(paper_id, {"trashed_at": utc_now()})

    def list_papers_by_status(self, statuses: tuple[str, ...]) -> list[sqlite3.Row]:
        placeholders = ", ".join("?" for _ in statuses)
        return self.execute(
            f"SELECT * FROM papers WHERE status IN ({placeholders}) ORDER BY paper_id",
            statuses,
        ).fetchall()

    def papers_for_run(self, run_id: str) -> list[sqlite3.Row]:
        """本轮涉及的论文：首次发现于本轮，或本轮产生过评分记录。"""
        return self.execute(
            """
            SELECT p.* FROM papers p
            WHERE p.discovered_run_id = ?
               OR p.paper_id IN (SELECT paper_id FROM scoring_history WHERE run_id = ?)
            ORDER BY p.final_score DESC, p.paper_id ASC
            """,
            (run_id, run_id),
        ).fetchall()

    def count_papers(self) -> int:
        row = self.execute("SELECT COUNT(*) AS n FROM papers").fetchone()
        return int(row["n"])

    def count_by_status(self) -> dict[str, int]:
        rows = self.execute("SELECT status, COUNT(*) AS n FROM papers GROUP BY status").fetchall()
        return {r["status"]: int(r["n"]) for r in rows}

    def count_review_required(self) -> int:
        row = self.execute("SELECT COUNT(*) AS n FROM papers WHERE review_required = 1").fetchone()
        return int(row["n"])

    def list_papers(self, where: str = "", params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        sql = "SELECT * FROM papers"
        if where:
            sql += f" WHERE {where}"
        sql += " ORDER BY paper_id"
        return self.execute(sql, params).fetchall()

    # ------------------------------------------------------------ checkpoints

    def get_checkpoint(self, query_id: str) -> sqlite3.Row | None:
        return self.execute(
            "SELECT * FROM source_checkpoints WHERE query_id = ?", (query_id,)
        ).fetchone()

    def list_checkpoints(self) -> list[sqlite3.Row]:
        return self.execute("SELECT * FROM source_checkpoints ORDER BY query_id").fetchall()

    def upsert_checkpoint(
        self,
        query_id: str,
        status: str,
        run_id: str,
        window_from: str | None = None,
        window_to: str | None = None,
        error: str | None = None,
    ) -> None:
        """§6.2：成功才推进检查点；失败只更新状态与错误，不推进时间窗。"""
        if status == "OK":
            self.execute(
                "INSERT INTO source_checkpoints(query_id, last_success_at, last_window_from, "
                "last_window_to, last_run_id, status, last_error) VALUES (?, ?, ?, ?, ?, 'OK', NULL) "
                "ON CONFLICT(query_id) DO UPDATE SET last_success_at = excluded.last_success_at, "
                "last_window_from = excluded.last_window_from, "
                "last_window_to = excluded.last_window_to, last_run_id = excluded.last_run_id, "
                "status = 'OK', last_error = NULL",
                (query_id, utc_now(), window_from, window_to, run_id),
            )
        else:
            self.execute(
                "INSERT INTO source_checkpoints(query_id, last_run_id, status, last_error) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(query_id) DO UPDATE SET "
                "last_run_id = excluded.last_run_id, status = excluded.status, "
                "last_error = excluded.last_error",
                (query_id, run_id, status, error),
            )
        self.commit()
