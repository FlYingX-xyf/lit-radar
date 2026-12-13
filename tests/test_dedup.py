"""去重与归一测试（§17）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.dedup import (
    abstract_hash,
    merge_record,
    normalize_title,
    parse_arxiv_id,
    title_similarity,
)
from src.storage import Storage, json_loads


def make_record(**overrides):
    record = {
        "arxiv_id_base": "2401.12345",
        "version": 1,
        "title": "Vision Language Pretraining",
        "authors": ["Wei Zhang"],
        "abstract": "A vision language model for image-text alignment.",
        "primary_category": "cs.CV",
        "categories": ["cs.CV"],
        "submitted_date": "2026-12-07T09:30:00Z",
        "updated_date": "2026-12-07T09:30:00Z",
        "abs_url": "https://arxiv.org/abs/2401.12345v1",
        "pdf_url": "https://arxiv.org/pdf/2401.12345v1",
        "comment": None,
    }
    record.update(overrides)
    return record


class TestParseArxivId(unittest.TestCase):
    def test_new_style_with_version(self) -> None:
        self.assertEqual(parse_arxiv_id("arXiv:2401.12345v2"), ("2401.12345", 2))

    def test_new_style_without_version(self) -> None:
        self.assertEqual(parse_arxiv_id("2401.12345"), ("2401.12345", 1))

    def test_abs_url(self) -> None:
        self.assertEqual(
            parse_arxiv_id("http://arxiv.org/abs/2401.12345v3"), ("2401.12345", 3)
        )

    def test_old_style(self) -> None:
        self.assertEqual(parse_arxiv_id("cs/0101001"), ("cs/0101001", 1))
        self.assertEqual(parse_arxiv_id("cond-mat/0702661v2"), ("cond-mat/0702661", 2))

    def test_unparseable_falls_back(self) -> None:
        base, version = parse_arxiv_id("weird-id")
        self.assertEqual((base, version), ("weird-id", 1))


class TestNormalizeTitle(unittest.TestCase):
    def test_lowercase_and_strip_punctuation(self) -> None:
        self.assertEqual(
            normalize_title("Vision-Language  Models: A Survey!"),
            "visionlanguage models a survey",
        )

    def test_whitespace_collapsed(self) -> None:
        self.assertEqual(normalize_title("  A   B \n C "), "a b c")

    def test_similarity(self) -> None:
        self.assertGreater(
            title_similarity("Vision Language Models", "vision-language models"), 0.9
        )
        self.assertLess(title_similarity("Vision Language Models", "Audio Speech"), 0.7)


class TestMergeRecord(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.storage = Storage(Path(self._tmp.name) / "test.db")
        self.storage.init_schema()

    def tearDown(self) -> None:
        self.storage.close()
        self._tmp.cleanup()

    def test_first_insert_is_new(self) -> None:
        outcome = merge_record(self.storage, make_record(), "20261209_001", ("vlm_core",), [])
        self.assertTrue(outcome.is_new)
        self.assertTrue(outcome.needs_rescore)
        paper = self.storage.get_paper(outcome.paper_id)
        self.assertEqual(paper["status"], "DISCOVERED")
        self.assertEqual(json_loads(paper["matched_queries"]), ["vlm_core"])

    def test_same_id_hit_by_second_query_accumulates(self) -> None:
        first = merge_record(self.storage, make_record(), "run1", ("vlm_core",), [])
        second = merge_record(
            self.storage,
            make_record(),
            "run1",
            ("alignment_grounding",),
            [{"kw": "image-text", "field": "abstract", "w": 1.0}],
        )
        self.assertFalse(second.is_new)
        self.assertEqual(second.paper_id, first.paper_id)
        paper = self.storage.get_paper(first.paper_id)
        self.assertEqual(
            json_loads(paper["matched_queries"]), ["vlm_core", "alignment_grounding"]
        )
        self.assertEqual(len(json_loads(paper["matched_keywords"])), 1)
        # 记录数仍为 1
        self.assertEqual(self.storage.count_papers(), 1)

    def test_version_update_with_abstract_change_marks_rescore(self) -> None:
        first = merge_record(self.storage, make_record(), "run1", ("vlm_core",), [])
        outcome = merge_record(
            self.storage,
            make_record(
                version=2,
                abstract="A completely rewritten abstract about multimodal fusion.",
                updated_date="2026-12-08T00:00:00Z",
            ),
            "run2",
            ("vlm_core",),
            [],
        )
        self.assertFalse(outcome.is_new)
        self.assertTrue(outcome.version_updated)
        self.assertTrue(outcome.abstract_changed)
        self.assertTrue(outcome.needs_rescore)
        paper = self.storage.get_paper(first.paper_id)
        self.assertEqual(paper["version"], 2)
        self.assertEqual(paper["review_required"], 1)
        self.assertIn("abstract_changed", paper["review_reason"])

    def test_version_update_without_abstract_change_no_rescore(self) -> None:
        first = merge_record(self.storage, make_record(), "run1", ("vlm_core",), [])
        outcome = merge_record(
            self.storage,
            make_record(version=2, updated_date="2026-12-08T00:00:00Z"),
            "run2",
            ("vlm_core",),
            [],
        )
        self.assertTrue(outcome.version_updated)
        self.assertFalse(outcome.abstract_changed)
        self.assertFalse(outcome.needs_rescore)
        paper = self.storage.get_paper(first.paper_id)
        self.assertEqual(paper["version"], 2)
        self.assertEqual(paper["review_required"], 0)

    def test_older_version_does_not_overwrite(self) -> None:
        first = merge_record(self.storage, make_record(version=3), "run1", ("vlm_core",), [])
        merge_record(
            self.storage,
            make_record(version=1, abstract="old abstract"),
            "run2",
            ("vlm_core",),
            [],
        )
        paper = self.storage.get_paper(first.paper_id)
        self.assertEqual(paper["version"], 3)
        self.assertNotEqual(paper["abstract"], "old abstract")

    def test_title_conflict_does_not_overwrite(self) -> None:
        first = merge_record(self.storage, make_record(), "run1", ("vlm_core",), [])
        outcome = merge_record(
            self.storage,
            make_record(title="Totally Different Paper About Audio Speech"),
            "run2",
            ("vlm_core",),
            [],
        )
        self.assertTrue(outcome.title_conflict)
        self.assertFalse(outcome.is_new)
        paper = self.storage.get_paper(first.paper_id)
        self.assertEqual(paper["title"], "Vision Language Pretraining")

    def test_abstract_hash_is_whitespace_insensitive(self) -> None:
        self.assertEqual(
            abstract_hash("a b\n c"), abstract_hash("  a   b  c  ")
        )
        self.assertNotEqual(abstract_hash("a b"), abstract_hash("a c"))


if __name__ == "__main__":
    unittest.main()
