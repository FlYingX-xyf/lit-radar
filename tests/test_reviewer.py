"""审核回填测试（§17：空 decision 不覆盖、非法值、paper_id 不存在、KEEP 未下载触发下载）。

**这是防丢数据的底线**，因此重点验证：任何情况下都不会删除文件、不会冲掉已有决定。
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import config as cfg
from src.fileops import FileOpError, move_into, relative_to_project
from src.reviewer import import_review, restore_papers
from src.storage import Storage


def write_review_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    fields = [
        "paper_id",
        "title",
        "arxiv_id",
        "final_score",
        "decision",
        "human_priority",
        "user_notes",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    return path


class FakeOutcome:
    def __init__(self, status: str = "SUCCESS", error: str = "") -> None:
        self.status = status
        self.error = error
        self.arxiv_version = 2


class FakeDownloader:
    """不发起网络请求，直接在 Inbox 造一个文件并登记。"""

    def __init__(self, storage: Storage, inbox: Path) -> None:
        self.storage = storage
        self.inbox = inbox
        self.calls = 0

    def download_paper(self, paper: dict) -> FakeOutcome:
        self.calls += 1
        paper_id = int(paper["paper_id"])
        target = self.inbox / f"2026_Zhang_Test_{paper['arxiv_id_base']}v2.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"%PDF-1.7 fake")
        self.storage.record_download(
            paper_id=paper_id,
            run_id="test",
            arxiv_version=2,
            file_path=relative_to_project(target),
            file_size=target.stat().st_size,
            sha256="fakesha",
            status="SUCCESS",
            attempt_count=1,
        )
        if self.storage.get_paper(paper_id)["status"] == "QUEUED":
            self.storage.transition_status(paper_id, "DOWNLOADED")
        return FakeOutcome()


class ReviewerTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

        # 把项目目录常量重定向到临时目录，避免测试污染真实 data/ 目录
        self.inbox = self.root / "01_Inbox"
        self.reading = self.root / "03_Reading"
        self.quarantine = self.root / "05_Quarantine"
        for path in (self.inbox, self.reading, self.quarantine):
            path.mkdir(parents=True, exist_ok=True)

        for name, value in (
            ("PROJECT_ROOT", self.root),
            ("DIR_INBOX", self.inbox),
            ("DIR_READING", self.reading),
            ("DIR_QUARANTINE", self.quarantine),
        ):
            patcher = mock.patch.object(cfg, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.storage = Storage(self.root / "test.db")
        self.addCleanup(self.storage.close)
        self.storage.init_schema()
        self.downloader = FakeDownloader(self.storage, self.inbox)

    def _insert(self, arxiv_id: str, status: str = "SCORED") -> int:
        paper_id = self.storage.insert_paper(
            {
                "arxiv_id_base": arxiv_id,
                "version": 2,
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
        if status != "DISCOVERED":
            self.storage.transition_status(paper_id, "SCORED")
        if status in ("QUEUED", "DOWNLOADED"):
            self.storage.transition_status(paper_id, "QUEUED")
        if status == "DOWNLOADED":
            self.storage.transition_status(paper_id, "DOWNLOADED")
        return paper_id

    def _make_downloaded(self, paper_id: int, arxiv_id: str) -> Path:
        """让论文处于 DOWNLOADED 且 Inbox 里有文件。"""
        target = self.inbox / f"2026_Zhang_Test_{arxiv_id}v2.pdf"
        target.write_bytes(b"%PDF-1.7 fake")
        self.storage.record_download(
            paper_id=paper_id,
            run_id="test",
            arxiv_version=2,
            file_path=relative_to_project(target),
            file_size=target.stat().st_size,
            sha256="fakesha",
            status="SUCCESS",
            attempt_count=1,
        )
        return target


class TestImportReview(ReviewerTestBase):
    def test_empty_decision_does_not_overwrite(self) -> None:
        paper_id = self._insert("2401.00001")
        self.storage.set_human_decision(paper_id, "KEEP", "HIGH", "之前的笔记")

        csv_path = write_review_csv(
            self.root / "review.csv",
            [{"paper_id": str(paper_id), "decision": "", "user_notes": "新笔记"}],
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)

        self.assertEqual(report.skipped_empty, 1)
        paper = self.storage.get_paper(paper_id)
        self.assertEqual(paper["human_decision"], "KEEP")
        self.assertEqual(paper["human_priority"], "HIGH")
        self.assertEqual(paper["user_notes"], "之前的笔记")  # 笔记也不能被冲掉
        self.assertEqual(self.downloader.calls, 0)

    def test_invalid_decision_skipped(self) -> None:
        paper_id = self._insert("2401.00002")
        csv_path = write_review_csv(
            self.root / "review.csv",
            [{"paper_id": str(paper_id), "decision": "MAYBE"}],
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)
        self.assertEqual(report.skipped_invalid, 1)
        self.assertIsNone(self.storage.get_paper(paper_id)["human_decision"])
        self.assertTrue(any("非法" in e for e in report.errors))

    def test_missing_paper_id_skipped_without_abort(self) -> None:
        good = self._insert("2401.00003")
        csv_path = write_review_csv(
            self.root / "review.csv",
            [
                {"paper_id": "999999", "decision": "KEEP"},
                {"paper_id": "not-an-int", "decision": "KEEP"},
                {"paper_id": str(good), "decision": "KEEP"},
            ],
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)
        self.assertEqual(report.skipped_missing, 2)
        self.assertEqual(report.keep, 1)  # 其余行照常导入
        self.assertEqual(self.storage.get_paper(good)["human_decision"], "KEEP")

    def test_decision_is_case_insensitive(self) -> None:
        paper_id = self._insert("2401.00004")
        csv_path = write_review_csv(
            self.root / "review.csv", [{"paper_id": str(paper_id), "decision": "keep"}]
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)
        self.assertEqual(report.keep, 1)
        self.assertEqual(self.storage.get_paper(paper_id)["human_decision"], "KEEP")

    def test_duplicate_paper_id_last_wins(self) -> None:
        paper_id = self._insert("2401.00005")
        csv_path = write_review_csv(
            self.root / "review.csv",
            [
                {"paper_id": str(paper_id), "decision": "KEEP"},
                {"paper_id": str(paper_id), "decision": "REJECT"},
            ],
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)
        self.assertEqual(self.storage.get_paper(paper_id)["human_decision"], "REJECT")
        self.assertTrue(any("出现多次" in w for w in report.warnings))

    def test_keep_moves_pdf_to_reading(self) -> None:
        paper_id = self._insert("2401.00006", status="DOWNLOADED")
        pdf = self._make_downloaded(paper_id, "2401.00006")
        csv_path = write_review_csv(
            self.root / "review.csv",
            [
                {
                    "paper_id": str(paper_id),
                    "decision": "KEEP",
                    "human_priority": "HIGH",
                    "user_notes": "值得精读",
                }
            ],
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)

        self.assertEqual(report.keep, 1)
        self.assertEqual(report.moved, 1)
        paper = self.storage.get_paper(paper_id)
        self.assertEqual(paper["status"], "READING")
        self.assertEqual(paper["human_priority"], "HIGH")
        self.assertEqual(paper["user_notes"], "值得精读")
        self.assertIsNotNone(paper["decided_at"])

        moved = self.reading / pdf.name
        self.assertTrue(moved.exists(), "PDF 应被移动到 03_Reading/")
        self.assertFalse(pdf.exists(), "Inbox 中不应再有该文件")
        # downloads 表的路径同步更新
        record = self.storage.latest_success_download(paper_id)
        self.assertIn("03_Reading", record["file_path"])

    def test_reject_moves_pdf_to_quarantine(self) -> None:
        paper_id = self._insert("2401.00007", status="DOWNLOADED")
        pdf = self._make_downloaded(paper_id, "2401.00007")
        csv_path = write_review_csv(
            self.root / "review.csv", [{"paper_id": str(paper_id), "decision": "REJECT"}]
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)

        self.assertEqual(report.reject, 1)
        self.assertEqual(self.storage.get_paper(paper_id)["status"], "QUARANTINED")
        self.assertTrue((self.quarantine / pdf.name).exists())
        self.assertFalse(pdf.exists())

    def test_no_file_is_deleted(self) -> None:
        keep_id = self._insert("2401.00008", status="DOWNLOADED")
        reject_id = self._insert("2401.00009", status="DOWNLOADED")
        keep_pdf = self._make_downloaded(keep_id, "2401.00008")
        reject_pdf = self._make_downloaded(reject_id, "2401.00009")
        csv_path = write_review_csv(
            self.root / "review.csv",
            [
                {"paper_id": str(keep_id), "decision": "KEEP"},
                {"paper_id": str(reject_id), "decision": "REJECT"},
            ],
        )
        import_review(self.storage, csv_path, lambda: self.downloader)

        self.assertTrue((self.reading / keep_pdf.name).exists())
        self.assertTrue((self.quarantine / reject_pdf.name).exists())
        # 文件总数不变：只移动，不删除
        total = (
            len(list(self.reading.glob("*.pdf")))
            + len(list(self.quarantine.glob("*.pdf")))
            + len(list(self.inbox.glob("*.pdf")))
        )
        self.assertEqual(total, 2)

    def test_keep_undownloaded_triggers_download(self) -> None:
        paper_id = self._insert("2401.00010", status="SCORED")
        csv_path = write_review_csv(
            self.root / "review.csv", [{"paper_id": str(paper_id), "decision": "KEEP"}]
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)

        self.assertEqual(self.downloader.calls, 1)
        self.assertEqual(report.downloaded, 1)
        self.assertEqual(self.storage.get_paper(paper_id)["status"], "READING")

    def test_restore_decision_queues_and_downloads(self) -> None:
        paper_id = self._insert("2401.00011", status="SCORED")
        self.storage.transition_status(paper_id, "QUARANTINED")
        csv_path = write_review_csv(
            self.root / "review.csv", [{"paper_id": str(paper_id), "decision": "RESTORE"}]
        )
        report = import_review(self.storage, csv_path, lambda: self.downloader)

        self.assertEqual(report.restore, 1)
        self.assertEqual(self.downloader.calls, 1)
        paper = self.storage.get_paper(paper_id)
        self.assertEqual(paper["human_decision"], "RESTORE")
        self.assertIsNotNone(paper["restored_at"])

    def test_missing_csv_reports_error(self) -> None:
        report = import_review(self.storage, self.root / "nope.csv")
        self.assertTrue(any("文件不存在" in e for e in report.errors))

    def test_reimport_is_idempotent(self) -> None:
        paper_id = self._insert("2401.00012", status="DOWNLOADED")
        self._make_downloaded(paper_id, "2401.00012")
        csv_path = write_review_csv(
            self.root / "review.csv", [{"paper_id": str(paper_id), "decision": "KEEP"}]
        )
        import_review(self.storage, csv_path, lambda: self.downloader)
        first_path = self.storage.latest_success_download(paper_id)["file_path"]

        # 第二次导入同一份 CSV：源文件已不在 Inbox，不应报错也不应重复下载
        report = import_review(self.storage, csv_path, lambda: self.downloader)
        self.assertEqual(report.keep, 1)
        self.assertEqual(self.downloader.calls, 0)
        self.assertEqual(
            self.storage.latest_success_download(paper_id)["file_path"], first_path
        )


class TestRestoreCommand(ReviewerTestBase):
    def test_restore_low_score_paper(self) -> None:
        paper_id = self._insert("2401.00020", status="SCORED")
        self.storage.transition_status(paper_id, "QUARANTINED")

        report = restore_papers(self.storage, [paper_id], lambda: self.downloader)

        self.assertEqual(report.restore, 1)
        self.assertEqual(self.downloader.calls, 1)
        paper = self.storage.get_paper(paper_id)
        self.assertEqual(paper["human_decision"], "RESTORE")
        self.assertIsNotNone(paper["restored_at"])
        self.assertEqual(paper["status"], "DOWNLOADED")

    def test_restore_missing_paper(self) -> None:
        report = restore_papers(self.storage, [999999], lambda: self.downloader)
        self.assertEqual(report.skipped_missing, 1)
        self.assertTrue(any("不存在" in e for e in report.errors))

    def test_restore_already_downloaded_is_noop(self) -> None:
        paper_id = self._insert("2401.00021", status="DOWNLOADED")
        self._make_downloaded(paper_id, "2401.00021")
        report = restore_papers(self.storage, [paper_id], lambda: self.downloader)
        self.assertEqual(self.downloader.calls, 0)
        self.assertTrue(any("无需 restore" in w for w in report.warnings))


class TestFileOps(unittest.TestCase):
    def test_move_refuses_outside_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "a"
            dst_dir = root / "b"
            src_dir.mkdir()
            dst_dir.mkdir()
            src = src_dir / "same.pdf"
            src.write_bytes(b"source")
            (dst_dir / "same.pdf").write_bytes(b"target")

            # 目标目录在项目外，必须拒绝（§13.3）
            with self.assertRaises(FileOpError):
                move_into(src, dst_dir)
            self.assertTrue(src.exists())

    def test_move_does_not_overwrite_existing_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "b").mkdir()
            src = root / "a" / "same.pdf"
            src.write_bytes(b"source")
            (root / "b" / "same.pdf").write_bytes(b"target")

            with mock.patch.object(cfg, "PROJECT_ROOT", root):
                result = move_into(src, root / "b")

            self.assertFalse(result.moved)
            self.assertIn("目标已存在", result.reason)
            self.assertTrue(src.exists(), "源文件不得被删除")
            self.assertEqual((root / "b" / "same.pdf").read_bytes(), b"target")

    def test_move_missing_source_is_noop(self) -> None:
        result = move_into(cfg.DIR_INBOX / "does_not_exist.pdf", cfg.DIR_READING)
        self.assertFalse(result.moved)
        self.assertIn("源文件不存在", result.reason)


if __name__ == "__main__":
    unittest.main()
