"""arXiv Atom 解析测试（§17 优先级最高的场景）。

不发任何真实网络请求，全部使用 tests/fixtures/ 下的本地样本。
"""

from __future__ import annotations

import unittest
from pathlib import Path

from src.arxiv_parser import ParseError, parse_atom

FIXTURE = Path(__file__).parent / "fixtures" / "arxiv_sample.xml"


class TestParseAtom(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.xml = FIXTURE.read_text(encoding="utf-8")
        cls.feed = parse_atom(cls.xml)

    def test_feed_level_fields(self) -> None:
        self.assertEqual(self.feed.total_results, 5)
        self.assertEqual(self.feed.start_index, 0)
        self.assertEqual(self.feed.items_per_page, 100)
        self.assertEqual(len(self.feed.entries), 5)

    def test_title_newlines_are_folded(self) -> None:
        entry = self.feed.entries[0]
        self.assertEqual(entry.title, "Vision-Language Pretraining for Multimodal Grounding")
        self.assertNotIn("\n", entry.title)

    def test_abstract_whitespace_is_folded(self) -> None:
        entry = self.feed.entries[0]
        self.assertTrue(entry.abstract.startswith("We present a vision language model"))
        self.assertNotIn("\n", entry.abstract)
        self.assertFalse(entry.abstract.startswith(" "))

    def test_authors_full_list(self) -> None:
        self.assertEqual(
            self.feed.entries[0].authors, ["Wei Zhang", "Anna Maria Lopez", "Kenji Sato"]
        )

    def test_id_and_version(self) -> None:
        entry = self.feed.entries[0]
        self.assertEqual(entry.arxiv_id_base, "2401.12345")
        self.assertEqual(entry.version, 2)

    def test_old_style_id_without_version(self) -> None:
        entry = self.feed.entries[1]
        self.assertEqual(entry.arxiv_id_base, "cs/0101001")
        self.assertEqual(entry.version, 1)

    def test_missing_abstract(self) -> None:
        entry = self.feed.entries[2]
        self.assertEqual(entry.abstract, "")
        self.assertEqual(entry.arxiv_id_base, "2402.00001")

    def test_missing_comment_is_none(self) -> None:
        self.assertIsNone(self.feed.entries[1].comment)
        self.assertEqual(self.feed.entries[0].comment, "Accepted to CVPR 2026")

    def test_primary_category_and_categories(self) -> None:
        entry = self.feed.entries[0]
        self.assertEqual(entry.primary_category, "cs.CV")
        self.assertEqual(entry.categories, ["cs.CV", "cs.CL"])

    def test_primary_category_fallback(self) -> None:
        entry = self.feed.entries[3]
        self.assertEqual(entry.primary_category, "cs.MM")
        self.assertEqual(entry.categories, ["cs.MM", "cs.SD"])

    def test_dates_are_utc_iso(self) -> None:
        entry = self.feed.entries[0]
        self.assertEqual(entry.submitted_date, "2026-12-07T09:30:00Z")
        self.assertEqual(entry.updated_date, "2026-12-08T10:00:00Z")

    def test_pdf_url_https_and_fallback(self) -> None:
        self.assertEqual(self.feed.entries[0].pdf_url, "https://arxiv.org/pdf/2401.12345v2")
        # 第 5 条没有 pdf link，应兜底构造
        self.assertEqual(self.feed.entries[4].pdf_url, "https://arxiv.org/pdf/2404.22222")

    def test_abs_url_https(self) -> None:
        self.assertEqual(self.feed.entries[0].abs_url, "https://arxiv.org/abs/2401.12345v2")

    def test_empty_response_raises(self) -> None:
        with self.assertRaises(ParseError):
            parse_atom("")

    def test_invalid_xml_raises(self) -> None:
        with self.assertRaises(ParseError):
            parse_atom("<feed><unclosed></feed>")

    def test_non_feed_root_raises(self) -> None:
        with self.assertRaises(ParseError):
            parse_atom("<html><body>error</body></html>")


if __name__ == "__main__":
    unittest.main()
