"""P5 维护工具测试（§18.2 验收 22、23）。

**purge-trash 的测试全部在临时目录里跑**，绝不碰真实的 `data/06_Trash/`。
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from src import config as cfg
from src.maintenance import (
    PURGE_CONFIRM_WORD,
    RESTORE_CONFIRM_WORD,
    backup_database,
    keyword_stats,
    list_trash,
    prune_report,
    purge_trash,
    restore_database,
)
from src.storage import Storage


class MaintenanceTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

        self.trash = self.root / "06_Trash"
        self.reports = self.root / "reports"
        self.trash.mkdir(parents=True)
        self.reports.mkdir(parents=True)

        for name, value in (
            ("PROJECT_ROOT", self.root),
            ("DIR_TRASH", self.trash),
            ("REPORTS_DIR", self.reports),
        ):
            patcher = mock.patch.object(cfg, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.db_path = self.root / "literature.db"
        self.storage = Storage(self.db_path)
        self.addCleanup(self.storage.close)
        self.storage.init_schema()

    def _insert(self, arxiv_id: str, **overrides) -> int:
        record = {
            "arxiv_id_base": arxiv_id,
            "version": 1,
            "title": f"Paper {arxiv_id}",
            "authors": ["Wei Zhang"],
            "abstract": "abstract",
            "abstract_hash": "hash",
            "primary_category": "cs.CV",
            "categories": ["cs.CV"],
            "submitted_date": "2026-12-07T09:30:00Z",
            "updated_date": "2026-12-08T00:00:00Z",
            "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
            "source": "arxiv",
            "discovered_run_id": "run1",
            "matched_queries": '["vlm_core"]',
            "matched_keywords": '[{"kw": "multimodal", "field": "title", "w": 2.0}]',
        }
        record.update(overrides)
        return self.storage.insert_paper(record)


class TestBackup(MaintenanceTestBase):
    def test_backup_creates_verified_copy(self) -> None:
        self._insert("2401.00001")
        result = backup_database(self.db_path)

        self.assertIsNotNone(result.backup_path)
        self.assertTrue(result.backup_path.exists())
        self.assertTrue(result.verified)
        self.assertEqual(result.papers, 1)
        self.assertGreater(result.size_bytes, 0)

    def test_backup_does_not_modify_source(self) -> None:
        self._insert("2401.00002")
        before = self.db_path.stat().st_size
        backup_database(self.db_path)
        self.assertEqual(self.db_path.stat().st_size, before)

    def test_backup_missing_db(self) -> None:
        result = backup_database(self.root / "nope.db")
        self.assertIsNone(result.backup_path)
        self.assertIn("不存在", result.message)

    def test_restore_roundtrip(self) -> None:
        paper_id = self._insert("2401.00003")
        backup = backup_database(self.db_path)

        # 备份之后改动数据库
        self.storage.set_human_decision(paper_id, "KEEP", "HIGH", "note")
        self.assertEqual(self.storage.count_papers(), 1)

        self.storage.close()
        result = restore_database(
            backup.backup_path, self.db_path, confirm=lambda _prompt: RESTORE_CONFIRM_WORD
        )
        self.assertTrue(result.verified, result.message)

        conn = sqlite3.connect(str(self.db_path))
        try:
            row = conn.execute(
                "SELECT human_decision FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            self.assertIsNone(row[0], "恢复后应回到备份时的状态（未填 decision）")
        finally:
            conn.close()

    def test_restore_wrong_confirm_does_nothing(self) -> None:
        self._insert("2401.00004")
        backup = backup_database(self.db_path)
        before = self.db_path.read_bytes()

        result = restore_database(backup.backup_path, self.db_path, confirm=lambda _p: "yes")
        self.assertIn("取消", result.message)
        self.assertEqual(self.db_path.read_bytes(), before)

    def test_restore_rejects_invalid_backup(self) -> None:
        self._insert("2401.00005")
        fake = self.root / "fake.db"
        fake.write_bytes(b"not a sqlite database")

        result = restore_database(
            fake, self.db_path, confirm=lambda _p: RESTORE_CONFIRM_WORD
        )
        self.assertFalse(result.verified)
        self.assertIn("拒绝恢复", result.message)

    def test_restore_auto_backups_current_db(self) -> None:
        self._insert("2401.00006")
        backup = backup_database(self.db_path)
        self.storage.set_human_decision(self.storage.count_papers() and 1, "KEEP")
        self.storage.close()

        result = restore_database(
            backup.backup_path, self.db_path, confirm=lambda _p: RESTORE_CONFIRM_WORD
        )
        self.assertIn("已备份", result.message)
        backups = list((self.db_path.parent / "backups").glob("*.db"))
        self.assertGreaterEqual(len(backups), 2)  # 原始备份 + 替换前自动备份


class TestPurgeTrash(MaintenanceTestBase):
    def _make_trash_file(self, name: str = "2026_Zhang_Paper_2401.00010v1.pdf") -> Path:
        path = self.trash / name
        path.write_bytes(b"%PDF-1.7 fake")
        return path

    def test_empty_trash(self) -> None:
        report = purge_trash(self.storage, confirm=lambda _p: PURGE_CONFIRM_WORD)
        self.assertEqual(report.deleted, 0)
        self.assertIn("为空", report.message)

    def test_wrong_confirmation_deletes_nothing(self) -> None:
        path = self._make_trash_file()
        for answer in ("delete", "yes", "", "DELETE "):
            report = purge_trash(self.storage, confirm=lambda _p, a=answer: a)
            self.assertTrue(report.cancelled)
            self.assertEqual(report.deleted, 0)
            self.assertTrue(path.exists(), f"输入 {answer!r} 时不得删除任何文件")

    def test_no_confirm_callback_deletes_nothing(self) -> None:
        path = self._make_trash_file()
        report = purge_trash(self.storage, confirm=None)
        self.assertTrue(report.cancelled)
        self.assertTrue(path.exists())

    def test_correct_confirmation_deletes_only_trash(self) -> None:
        path = self._make_trash_file()
        outside = self.root / "important.pdf"
        outside.write_bytes(b"must survive")

        report = purge_trash(self.storage, confirm=lambda _p: PURGE_CONFIRM_WORD)

        self.assertEqual(report.deleted, 1)
        self.assertFalse(path.exists())
        self.assertTrue(outside.exists(), "06_Trash/ 之外的文件绝不能删")

    def test_database_records_untouched(self) -> None:
        paper_id = self._insert("2401.00010")
        self.storage.set_trashed(paper_id)
        self._make_trash_file()

        purge_trash(self.storage, confirm=lambda _p: PURGE_CONFIRM_WORD)

        paper = self.storage.get_paper(paper_id)
        self.assertIsNotNone(paper, "数据库记录必须保留")
        self.assertIsNotNone(paper["trashed_at"], "trashed_at 必须保留")

        rows = self.storage.execute(
            "SELECT status FROM downloads WHERE paper_id = ? ORDER BY id", (paper_id,)
        ).fetchall()
        self.assertEqual(rows[-1]["status"], "PURGED")

    def test_subdirectory_files_are_deleted(self) -> None:
        sub = self.trash / "leftover_run1"
        sub.mkdir()
        (sub / "a.pdf").write_bytes(b"x")
        report = purge_trash(self.storage, confirm=lambda _p: PURGE_CONFIRM_WORD)
        self.assertEqual(report.deleted, 1)
        self.assertTrue(sub.is_dir(), "只删文件，不删目录")

    def test_list_trash_reports_paper(self) -> None:
        paper_id = self._insert("2401.00011")
        self._make_trash_file("2026_Zhang_Paper_2401.00011v1.pdf")
        items = list_trash(self.storage)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].paper_id, paper_id)
        self.assertIn("Paper 2401.00011", items[0].title)

    def test_unknown_file_listed_without_paper(self) -> None:
        (self.trash / "mystery.bin").write_bytes(b"x")
        items = list_trash(self.storage)
        self.assertEqual(len(items), 1)
        self.assertIsNone(items[0].paper_id)


class TestKeywordStats(MaintenanceTestBase):
    def test_empty_database(self) -> None:
        report = keyword_stats(self.storage, days=90, write_report=False)
        self.assertEqual(report.total_papers, 0)
        self.assertEqual(report.keyword_rows, [])

    def test_aggregates_keywords(self) -> None:
        p1 = self._insert("2401.00020")
        p2 = self._insert("2401.00021")
        self.storage.save_score(
            p1, "run1", {"final_score": 8.0, "scoring_method": "LLM", "confidence": "HIGH"}
        )
        self.storage.save_score(
            p2, "run1", {"final_score": 4.0, "scoring_method": "LLM", "confidence": "LOW"}
        )
        self.storage.set_human_decision(p1, "KEEP")

        report = keyword_stats(self.storage, days=90, write_report=False)
        rows = {r.keyword: r for r in report.keyword_rows}

        self.assertIn("multimodal", rows)
        row = rows["multimodal"]
        self.assertEqual(row.papers, 2)
        self.assertEqual(row.avg_score, 6.0)
        self.assertEqual(row.high_rate, 0.5)
        self.assertEqual(row.keep_count, 1)
        self.assertEqual(row.keep_rate, 0.5)

    def test_same_keyword_in_title_and_abstract_counted_once(self) -> None:
        """matched_keywords 按 (kw, field) 存，同一关键词命中两处不得重复计数。"""
        paper_id = self._insert(
            "2401.00027",
            matched_keywords=(
                '[{"kw": "multimodal", "field": "title", "w": 2.0},'
                ' {"kw": "multimodal", "field": "abstract", "w": 1.0}]'
            ),
        )
        self.storage.set_human_decision(paper_id, "KEEP")

        report = keyword_stats(self.storage, days=90, write_report=False)
        row = next(r for r in report.keyword_rows if r.keyword == "multimodal")
        self.assertEqual(row.papers, 1, "同一篇论文只能计一次")
        self.assertEqual(row.keep_count, 1)

    def test_group_rows_from_matched_queries(self) -> None:
        self._insert("2401.00022")
        report = keyword_stats(self.storage, days=90, write_report=False)
        self.assertEqual([r.keyword for r in report.group_rows], ["vlm_core"])

    def test_exclude_words_from_review_reason(self) -> None:
        paper_id = self._insert("2401.00023")
        self.storage.add_review_reason(paper_id, "exclude_hit:survey")
        report = keyword_stats(self.storage, days=90, write_report=False)
        self.assertEqual([r.keyword for r in report.exclude_rows], ["survey"])

    def test_blind_spot_detected(self) -> None:
        paper_id = self._insert("2401.00024", matched_keywords="[]")
        self.storage.save_score(
            paper_id, "run1", {"final_score": 7.5, "scoring_method": "LLM", "confidence": "HIGH"}
        )
        report = keyword_stats(self.storage, days=90, write_report=False)
        self.assertEqual(len(report.blind_spots), 1)
        self.assertEqual(report.blind_spots[0]["paper_id"], paper_id)

    def test_days_filter(self) -> None:
        self._insert("2401.00025")
        old = (datetime.now(timezone.utc) - timedelta(days=200)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.storage.execute(
            "UPDATE papers SET created_at = ? WHERE arxiv_id_base = '2401.00025'", (old,)
        )
        self.storage.commit()

        self.assertEqual(keyword_stats(self.storage, days=90, write_report=False).total_papers, 0)
        self.assertEqual(keyword_stats(self.storage, days=365, write_report=False).total_papers, 1)

    def test_writes_report_file(self) -> None:
        self._insert("2401.00026")
        report = keyword_stats(self.storage, days=90, write_report=True)
        self.assertIsNotNone(report.report_path)
        content = report.report_path.read_text(encoding="utf-8")
        self.assertIn("关键词效果分析", content)
        self.assertIn("multimodal", content)


class TestPruneReport(MaintenanceTestBase):
    def _archive(self, arxiv_id: str, days_ago: int) -> int:
        paper_id = self._insert(arxiv_id)
        self.storage.transition_status(paper_id, "SCORED")
        self.storage.transition_status(paper_id, "QUEUED")
        self.storage.transition_status(paper_id, "DOWNLOADED")
        self.storage.transition_status(paper_id, "READING")
        self.storage.transition_status(paper_id, "ARCHIVED")
        stamp = (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        self.storage.execute(
            "UPDATE papers SET updated_at = ? WHERE paper_id = ?", (stamp, paper_id)
        )
        self.storage.commit()
        return paper_id

    def test_only_old_archived_papers(self) -> None:
        old_id = self._archive("2401.00030", 120)
        self._archive("2401.00031", 10)

        report = prune_report(self.storage, days=90, write_report=False)
        self.assertEqual(report.total_archived, 2)
        self.assertEqual([c.paper_id for c in report.candidates], [old_id])

    def test_trashed_papers_excluded(self) -> None:
        paper_id = self._archive("2401.00032", 120)
        self.storage.set_trashed(paper_id)

        report = prune_report(self.storage, days=90, write_report=False)
        self.assertEqual(report.candidates, [])

    def test_moves_nothing(self) -> None:
        paper_id = self._archive("2401.00033", 120)
        pdf = self.root / "03_Reading" / "x.pdf"
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(b"%PDF")
        self.storage.record_download(
            paper_id=paper_id,
            run_id="run1",
            arxiv_version=1,
            file_path="03_Reading/x.pdf",
            file_size=5,
            sha256="sha",
            status="SUCCESS",
            attempt_count=1,
        )

        report = prune_report(self.storage, days=90, write_report=False)
        self.assertEqual(len(report.candidates), 1)
        self.assertTrue(pdf.exists(), "prune-report 绝不能移动或删除文件")
        self.assertTrue(report.candidates[0].file_exists)

    def test_writes_report(self) -> None:
        self._archive("2401.00034", 120)
        report = prune_report(self.storage, days=90, write_report=True)
        self.assertIsNotNone(report.report_path)
        self.assertIn("定期回看候选", report.report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
