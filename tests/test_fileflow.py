"""文件流转测试（P4 验收 14–17）。

**不发起任何网络请求**，全部使用临时目录与伪造的下载登记。
重点验证：只移动不删除、幂等、status 与文件位置一致。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import config as cfg
from src.fileflow import (
    clean_inbox,
    find_inbox_leftovers,
    mark_read,
    sync_files,
    trash_papers,
)
from src.fileops import relative_to_project
from src.storage import Storage


class FileFlowTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

        self.inbox = self.root / "01_Inbox"
        self.reading = self.root / "03_Reading"
        self.archive = self.root / "04_Archive"
        self.quarantine = self.root / "05_Quarantine"
        self.trash = self.root / "06_Trash"
        for path in (self.inbox, self.reading, self.archive, self.quarantine, self.trash):
            path.mkdir(parents=True, exist_ok=True)

        for name, value in (
            ("PROJECT_ROOT", self.root),
            ("DIR_INBOX", self.inbox),
            ("DIR_READING", self.reading),
            ("DIR_ARCHIVE", self.archive),
            ("DIR_QUARANTINE", self.quarantine),
            ("DIR_TRASH", self.trash),
        ):
            patcher = mock.patch.object(cfg, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.storage = Storage(self.root / "test.db")
        self.addCleanup(self.storage.close)
        self.storage.init_schema()

    def _insert(self, arxiv_id: str, status: str) -> int:
        paper_id = self.storage.insert_paper(
            {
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
            }
        )
        self.storage.transition_status(paper_id, "SCORED")
        if status == "QUARANTINED":
            # §5.1：SCORED → QUARANTINED 是允许的；QUEUED → QUARANTINED 不允许
            self.storage.transition_status(paper_id, "QUARANTINED")
            return paper_id
        if status in ("QUEUED", "DOWNLOADED", "READING", "ARCHIVED"):
            self.storage.transition_status(paper_id, "QUEUED")
        if status in ("DOWNLOADED", "READING", "ARCHIVED"):
            self.storage.transition_status(paper_id, "DOWNLOADED")
        if status in ("READING", "ARCHIVED"):
            self.storage.transition_status(paper_id, "READING")
        if status == "ARCHIVED":
            self.storage.transition_status(paper_id, "ARCHIVED")
        return paper_id

    def _register_pdf(self, paper_id: int, arxiv_id: str, directory: Path) -> Path:
        target = directory / f"2026_Zhang_Paper_{arxiv_id}v1.pdf"
        target.write_bytes(b"%PDF-1.7 fake")
        self.storage.record_download(
            paper_id=paper_id,
            run_id="run1",
            arxiv_version=1,
            file_path=relative_to_project(target),
            file_size=target.stat().st_size,
            sha256="fakesha",
            status="SUCCESS",
            attempt_count=1,
        )
        return target

    def _all_pdfs(self) -> list[Path]:
        found: list[Path] = []
        for directory in (self.inbox, self.reading, self.archive, self.quarantine, self.trash):
            found.extend(directory.rglob("*.pdf"))
        return found


class TestMarkRead(FileFlowTestBase):
    def test_moves_to_archive_and_sets_status(self) -> None:
        paper_id = self._insert("2401.10001", "READING")
        pdf = self._register_pdf(paper_id, "2401.10001", self.reading)

        report = mark_read(self.storage, [paper_id])

        self.assertEqual(report.changed, 1)
        self.assertEqual(report.moved, 1)
        self.assertEqual(self.storage.get_paper(paper_id)["status"], "ARCHIVED")
        self.assertTrue((self.archive / pdf.name).exists())
        self.assertFalse(pdf.exists())
        self.assertIn("04_Archive", self.storage.latest_success_download(paper_id)["file_path"])

    def test_idempotent(self) -> None:
        paper_id = self._insert("2401.10002", "READING")
        self._register_pdf(paper_id, "2401.10002", self.reading)
        mark_read(self.storage, [paper_id])

        report = mark_read(self.storage, [paper_id])
        self.assertEqual(report.changed, 0)
        self.assertEqual(report.skipped, 1)
        self.assertEqual(len(self._all_pdfs()), 1)  # 不产生重复文件

    def test_wrong_status_skipped(self) -> None:
        paper_id = self._insert("2401.10003", "DOWNLOADED")
        self._register_pdf(paper_id, "2401.10003", self.inbox)

        report = mark_read(self.storage, [paper_id])
        self.assertEqual(report.changed, 0)
        self.assertTrue(any("只有 READING" in w for w in report.warnings))
        self.assertEqual(self.storage.get_paper(paper_id)["status"], "DOWNLOADED")

    def test_missing_paper(self) -> None:
        report = mark_read(self.storage, [999999])
        self.assertTrue(any("不存在" in e for e in report.errors))

    def test_no_file_deleted(self) -> None:
        paper_id = self._insert("2401.10004", "READING")
        self._register_pdf(paper_id, "2401.10004", self.reading)
        before = len(self._all_pdfs())
        mark_read(self.storage, [paper_id])
        self.assertEqual(len(self._all_pdfs()), before)


class TestSyncFiles(FileFlowTestBase):
    def test_repairs_misplaced_file(self) -> None:
        paper_id = self._insert("2401.20001", "READING")
        # 文件被手工挪到了 Inbox，但 status 仍是 READING
        pdf = self._register_pdf(paper_id, "2401.20001", self.inbox)

        report = sync_files(self.storage)

        self.assertEqual(report.changed, 1)
        self.assertTrue((self.reading / pdf.name).exists())
        self.assertFalse(pdf.exists())
        self.assertEqual(len(self._all_pdfs()), 1)

    def test_noop_when_all_correct(self) -> None:
        paper_id = self._insert("2401.20002", "READING")
        self._register_pdf(paper_id, "2401.20002", self.reading)

        report = sync_files(self.storage)
        self.assertEqual(report.changed, 0)
        self.assertEqual(report.moved, 0)

    def test_does_not_change_status(self) -> None:
        paper_id = self._insert("2401.20003", "ARCHIVED")
        self._register_pdf(paper_id, "2401.20003", self.reading)

        sync_files(self.storage)
        self.assertEqual(self.storage.get_paper(paper_id)["status"], "ARCHIVED")
        self.assertTrue((self.archive / "2026_Zhang_Paper_2401.20003v1.pdf").exists())

    def test_warns_on_decision_status_mismatch(self) -> None:
        paper_id = self._insert("2401.20004", "QUARANTINED")
        self._register_pdf(paper_id, "2401.20004", self.quarantine)
        self.storage.set_human_decision(paper_id, "KEEP")

        report = sync_files(self.storage)
        self.assertTrue(any("状态不一致" in w for w in report.warnings))

    def test_missing_file_warns(self) -> None:
        paper_id = self._insert("2401.20005", "READING")
        self._register_pdf(paper_id, "2401.20005", self.reading)
        (self.reading / "2026_Zhang_Paper_2401.20005v1.pdf").unlink()

        report = sync_files(self.storage)
        self.assertTrue(any("文件不存在" in w for w in report.warnings))


class TestTrash(FileFlowTestBase):
    def test_moves_to_trash_and_keeps_status(self) -> None:
        paper_id = self._insert("2401.30001", "ARCHIVED")
        pdf = self._register_pdf(paper_id, "2401.30001", self.archive)

        report = trash_papers(self.storage, [paper_id])

        self.assertEqual(report.moved, 1)
        self.assertTrue((self.trash / pdf.name).exists())
        self.assertFalse(pdf.exists())
        paper = self.storage.get_paper(paper_id)
        self.assertEqual(paper["status"], "ARCHIVED")  # status 不变（§5.1）
        self.assertIsNotNone(paper["trashed_at"])

    def test_idempotent(self) -> None:
        paper_id = self._insert("2401.30002", "ARCHIVED")
        self._register_pdf(paper_id, "2401.30002", self.archive)
        trash_papers(self.storage, [paper_id])

        report = trash_papers(self.storage, [paper_id])
        self.assertEqual(report.skipped, 1)
        self.assertEqual(report.moved, 0)
        self.assertEqual(len(self._all_pdfs()), 1)

    def test_nothing_deleted(self) -> None:
        paper_id = self._insert("2401.30003", "ARCHIVED")
        self._register_pdf(paper_id, "2401.30003", self.archive)
        before = len(self._all_pdfs())
        trash_papers(self.storage, [paper_id])
        self.assertEqual(len(self._all_pdfs()), before)

    def test_no_download_record(self) -> None:
        paper_id = self._insert("2401.30004", "SCORED")
        report = trash_papers(self.storage, [paper_id])
        self.assertTrue(any("没有生效的下载记录" in e for e in report.errors))


class TestCleanInbox(FileFlowTestBase):
    def test_lists_only_without_flag(self) -> None:
        paper_id = self._insert("2401.40001", "DOWNLOADED")
        pdf = self._register_pdf(paper_id, "2401.40001", self.inbox)

        report = clean_inbox(self.storage, archive_leftovers=False)

        self.assertEqual(report.total, 1)
        self.assertEqual(report.moved, 0)
        self.assertTrue(pdf.exists(), "不带 --archive-leftovers 时不得移动文件")
        self.assertTrue(any("未移动任何文件" in d for d in report.details))

    def test_archives_leftovers_with_flag(self) -> None:
        paper_id = self._insert("2401.40002", "DOWNLOADED")
        pdf = self._register_pdf(paper_id, "2401.40002", self.inbox)

        report = clean_inbox(self.storage, archive_leftovers=True)

        self.assertEqual(report.moved, 1)
        self.assertFalse(pdf.exists())
        moved = list((self.archive / "leftover_run1").glob("*.pdf"))
        self.assertEqual(len(moved), 1)
        self.assertIn("leftover_run1", self.storage.latest_success_download(paper_id)["file_path"])

    def test_reviewed_paper_is_not_leftover(self) -> None:
        paper_id = self._insert("2401.40003", "DOWNLOADED")
        self._register_pdf(paper_id, "2401.40003", self.inbox)
        self.storage.set_human_decision(paper_id, "KEEP")

        self.assertEqual(find_inbox_leftovers(self.storage), [])
        report = clean_inbox(self.storage, archive_leftovers=True)
        self.assertEqual(report.moved, 0)

    def test_unknown_file_is_leftover(self) -> None:
        (self.inbox / "mystery.pdf").write_bytes(b"%PDF-1.7 unknown")
        leftovers = find_inbox_leftovers(self.storage)
        self.assertEqual(len(leftovers), 1)
        self.assertIsNone(leftovers[0]["paper_id"])

        report = clean_inbox(self.storage, archive_leftovers=True)
        self.assertEqual(report.moved, 1)  # 无法关联数据库也照样归档，不删除

    def test_empty_inbox(self) -> None:
        report = clean_inbox(self.storage, archive_leftovers=True)
        self.assertEqual(report.total, 0)
        self.assertTrue(any("没有遗留" in d for d in report.details))

    def test_nothing_deleted(self) -> None:
        paper_id = self._insert("2401.40004", "DOWNLOADED")
        self._register_pdf(paper_id, "2401.40004", self.inbox)
        (self.inbox / "mystery.pdf").write_bytes(b"%PDF-1.7 unknown")
        before = len(self._all_pdfs())

        clean_inbox(self.storage, archive_leftovers=True)
        self.assertEqual(len(self._all_pdfs()), before)


if __name__ == "__main__":
    unittest.main()
