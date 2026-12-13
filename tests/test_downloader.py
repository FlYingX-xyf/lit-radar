"""下载器测试（§17：非 %PDF- 开头、文件过小、目标已存在且 hash 一致/不同、文件命名）。

**不发起任何真实网络请求**：用假 fetcher 与临时目录。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src import config as cfg
from src.downloader import (
    Downloader,
    build_filename,
    check_disk_space,
    validate_pdf_bytes,
)
from src.storage import Storage


def make_pdf_bytes(pages: int = 1, filler: bytes = b"x", min_size: int = 12000) -> bytes:
    """用 pymupdf 生成一个真实可打开、且大于 10KB 的 PDF。

    最小 PDF 只有约 500 字节，达不到 §9.3 的 10KB 下限，
    因此在 %%EOF 之后追加注释字节把体积撑起来（pymupdf 仍可正常打开）。
    """
    import pymupdf

    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    data = doc.tobytes()
    doc.close()
    if len(data) < min_size:
        data += b"\n%" + filler * (min_size - len(data))
    return data


class FakeFetcher:
    def __init__(self, data: bytes, content_type: str = "application/pdf") -> None:
        self.data = data
        self.content_type = content_type
        self.calls = 0

    def fetch(self, url: str) -> tuple[bytes, str]:
        self.calls += 1
        return self.data, self.content_type


class FailingFetcher:
    def fetch(self, url: str) -> tuple[bytes, str]:
        from src.arxiv_client import PdfFetchError

        raise PdfFetchError("网络错误：模拟失败")


PAPER = {
    "paper_id": 1,
    "arxiv_id_base": "2401.12345",
    "version": 2,
    "title": "Vision-Language Pretraining for Grounding",
    "authors": ["Wei Zhang"],
    "submitted_date": "2026-12-07T09:30:00Z",
    "updated_date": "2026-12-08T10:00:00Z",
    "pdf_url": "https://arxiv.org/pdf/2401.12345v2",
}


class TestBuildFilename(unittest.TestCase):
    def test_normal(self) -> None:
        name = build_filename(PAPER, 1)
        self.assertEqual(
            name, "2026_Zhang_Vision_Language_Pretraining_Grounding_2401.12345v2.pdf"
        )

    def test_stopwords_removed(self) -> None:
        paper = {**PAPER, "title": "A Survey of the Methods for Vision"}
        name = build_filename(paper, 1)
        self.assertNotIn("_of_", name)
        self.assertNotIn("_the_", name)
        self.assertIn("Survey", name)

    def test_old_style_id_slash_replaced(self) -> None:
        paper = {**PAPER, "arxiv_id_base": "cs/0101001", "version": 1}
        name = build_filename(paper, 1)
        self.assertIn("cs_0101001v1.pdf", name)
        self.assertNotIn("/", name)

    def test_long_title_truncated_at_word_boundary(self) -> None:
        paper = {
            **PAPER,
            "title": " ".join(["Extremely"] * 40),
        }
        name = build_filename(paper, 1)
        self.assertLessEqual(len(name), 200)
        # 截断必须落在词边界：短标题部分不应出现半个词
        stem = name[len("2026_Zhang_") : -len("_2401.12345v2.pdf")]
        self.assertTrue(
            all(part == "Extremely" for part in stem.split("_") if part),
            f"出现被截断的词：{stem}",
        )

    def test_non_ascii_author_and_title(self) -> None:
        paper = {**PAPER, "authors": ["张伟"], "title": "多模态学习"}
        name = build_filename(paper, 1)
        self.assertTrue(name.endswith("_2401.12345v2.pdf"))
        self.assertNotIn("张", name)

    def test_accented_author_transliterated(self) -> None:
        paper = {**PAPER, "authors": ["José García"]}
        name = build_filename(paper, 1)
        self.assertIn("Garcia", name)

    def test_missing_arxiv_id_fallback(self) -> None:
        paper = {**PAPER, "arxiv_id_base": ""}
        name = build_filename(paper, 42)
        self.assertIn("p42", name)

    def test_no_authors(self) -> None:
        paper = {**PAPER, "authors": []}
        self.assertIn("Unknown", build_filename(paper, 1))

    def test_authors_as_json_string(self) -> None:
        paper = {**PAPER, "authors": '["Wei Zhang"]'}
        self.assertIn("Zhang", build_filename(paper, 1))


class TestValidatePdf(unittest.TestCase):
    def test_valid_pdf(self) -> None:
        self.assertEqual(validate_pdf_bytes(make_pdf_bytes(), "application/pdf"), "")

    def test_not_pdf_magic(self) -> None:
        data = b"<html>not a pdf</html>" + b"x" * 20000
        self.assertIn("%PDF-", validate_pdf_bytes(data, "application/pdf"))

    def test_too_small(self) -> None:
        self.assertIn("文件过小", validate_pdf_bytes(b"%PDF-1.4 tiny", "application/pdf"))

    def test_wrong_content_type(self) -> None:
        self.assertIn(
            "Content-Type", validate_pdf_bytes(make_pdf_bytes(), "text/html")
        )

    def test_corrupted_pdf(self) -> None:
        data = b"%PDF-1.4" + b"\x00" * 30000  # 头部正确但内容损坏
        self.assertIn("pymupdf", validate_pdf_bytes(data, "application/pdf"))


class TestDownloader(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.inbox = self.root / "01_Inbox"
        self.inbox.mkdir(parents=True)
        self.storage = Storage(self.root / "test.db")
        self.addCleanup(self.storage.close)
        self.storage.init_schema()
        self.pdf = make_pdf_bytes()
        self.paper_id = self.storage.insert_paper(
            {
                "arxiv_id_base": PAPER["arxiv_id_base"],
                "version": PAPER["version"],
                "title": PAPER["title"],
                "authors": PAPER["authors"],
                "abstract": "abstract",
                "abstract_hash": "hash",
                "primary_category": "cs.CV",
                "categories": ["cs.CV"],
                "submitted_date": PAPER["submitted_date"],
                "updated_date": PAPER["updated_date"],
                "abs_url": "https://arxiv.org/abs/2401.12345v2",
                "pdf_url": PAPER["pdf_url"],
                "source": "arxiv",
                "discovered_run_id": "run1",
            }
        )
        self.storage.transition_status(self.paper_id, "SCORED")
        self.storage.transition_status(self.paper_id, "QUEUED")

    def _downloader(self, fetcher) -> Downloader:
        return Downloader(self.storage, "20261209_001", fetcher, inbox_dir=self.inbox)

    def test_success(self) -> None:
        downloader = self._downloader(FakeFetcher(self.pdf))
        outcome = downloader.download_paper(PAPER)
        self.assertEqual(outcome.status, "SUCCESS")
        self.assertEqual(outcome.attempt_count, 1)
        self.assertIsNotNone(outcome.sha256)

        files = list(self.inbox.glob("*.pdf"))
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].name.endswith("_2401.12345v2.pdf"))
        self.assertEqual(self.storage.get_paper(self.paper_id)["status"], "DOWNLOADED")

        record = self.storage.latest_success_download(self.paper_id)
        self.assertEqual(record["sha256"], outcome.sha256)
        self.assertEqual(record["arxiv_version"], 2)
        self.assertEqual(record["status"], "SUCCESS")

    def test_no_part_file_left_behind(self) -> None:
        self._downloader(FakeFetcher(self.pdf)).download_paper(PAPER)
        self.assertEqual(list(self.inbox.glob("*.part")), [])

    def test_identical_target_skipped(self) -> None:
        self._downloader(FakeFetcher(self.pdf)).download_paper(PAPER)
        fetcher = FakeFetcher(self.pdf)
        outcome = self._downloader(fetcher).download_paper(PAPER)
        self.assertEqual(outcome.status, "SKIPPED_IDENTICAL")
        self.assertEqual(fetcher.calls, 0)  # 不应再次请求网络
        self.assertEqual(len(list(self.inbox.glob("*.pdf"))), 1)

    def test_different_target_not_overwritten(self) -> None:
        """§9.1：目标已存在但 SHA256 与登记不一致 → 不覆盖，新文件追加 _{paper_id}。"""
        self._downloader(FakeFetcher(self.pdf)).download_paper(PAPER)
        existing = next(self.inbox.glob("*.pdf"))
        tampered = existing.read_bytes() + b"\n% externally modified"
        existing.write_bytes(tampered)  # 模拟文件被外部改动，hash 与登记值不一致

        outcome = self._downloader(
            FakeFetcher(make_pdf_bytes(pages=3, filler=b"y"))
        ).download_paper(PAPER)
        self.assertEqual(outcome.status, "SUCCESS")

        files = sorted(p.name for p in self.inbox.glob("*.pdf"))
        self.assertEqual(len(files), 2)
        self.assertTrue(any(f.endswith(f"_{self.paper_id}.pdf") for f in files))
        # 原文件必须保持原样（不覆盖）
        self.assertEqual(existing.read_bytes(), tampered)

    def test_invalid_pdf_fails_and_cleans_part(self) -> None:
        downloader = self._downloader(FakeFetcher(b"<html>" + b"x" * 20000))
        outcome = downloader.download_paper(PAPER)
        self.assertEqual(outcome.status, "FAILED")
        self.assertIn("%PDF-", outcome.error)
        self.assertEqual(list(self.inbox.glob("*.part")), [])
        self.assertEqual(list(self.inbox.glob("*.pdf")), [])
        self.assertEqual(
            self.storage.get_paper(self.paper_id)["status"], "DOWNLOAD_FAILED"
        )
        record = self.storage.latest_success_download(self.paper_id)
        self.assertIsNone(record)  # 失败不产生生效记录

    def test_network_failure_marks_failed(self) -> None:
        outcome = self._downloader(FailingFetcher()).download_paper(PAPER)
        self.assertEqual(outcome.status, "FAILED")
        self.assertIn("网络错误", outcome.error)
        self.assertEqual(
            self.storage.get_paper(self.paper_id)["status"], "DOWNLOAD_FAILED"
        )

    def test_attempt_count_increments(self) -> None:
        downloader = self._downloader(FailingFetcher())
        downloader.download_paper(PAPER)
        outcome = downloader.download_paper(PAPER)
        self.assertEqual(outcome.attempt_count, 2)
        self.assertEqual(self.storage.download_attempt_count(self.paper_id), 2)

    def test_part_cleanup_only_touches_own_run(self) -> None:
        downloader = self._downloader(FakeFetcher(self.pdf))
        foreign = self.inbox / "20261208_999_1.part"
        foreign.write_bytes(b"someone else's temp file")
        downloader._safe_cleanup_part(foreign)
        self.assertTrue(foreign.exists(), "不应删除其他轮次的临时文件")

        outside = self.root / "outside.part"
        outside.write_bytes(b"outside")
        downloader._safe_cleanup_part(outside)
        self.assertTrue(outside.exists(), "不应删除 Inbox 之外的临时文件")

    def test_failed_download_keeps_metadata(self) -> None:
        self._downloader(FailingFetcher()).download_paper(PAPER)
        paper = self.storage.get_paper(self.paper_id)
        self.assertEqual(paper["title"], PAPER["title"])
        self.assertEqual(paper["arxiv_id_base"], PAPER["arxiv_id_base"])


class TestDiskSpace(unittest.TestCase):
    def test_check_passes_on_normal_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            check_disk_space(Path(tmp))  # 不应抛异常


if __name__ == "__main__":
    unittest.main()
