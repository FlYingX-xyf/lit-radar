"""存储层测试：建表、schema 版本、状态转移单一入口、评分历史追加。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src import config as cfg
from src.storage import SchemaVersionError, Storage, StorageError, json_loads


def make_record(**overrides):
    record = {
        "arxiv_id_base": "2401.12345",
        "version": 1,
        "title": "Vision Language Pretraining",
        "authors": ["Wei Zhang"],
        "abstract": "A vision language model.",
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


class TestStorage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test.db"
        self.storage = Storage(self.db_path)
        self.storage.init_schema()

    def tearDown(self) -> None:
        self.storage.close()
        self._tmp.cleanup()

    def _insert(self, **overrides) -> int:
        return self.storage.insert_paper(make_record(**overrides))

    def test_tables_created(self) -> None:
        rows = self.storage.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ).fetchall()
        names = {r["name"] for r in rows}
        self.assertTrue(
            {
                "papers",
                "scoring_history",
                "downloads",
                "source_checkpoints",
                "runs",
                "meta",
            }.issubset(names)
        )

    def test_schema_version_recorded(self) -> None:
        self.assertEqual(self.storage.get_meta("schema_version"), str(cfg.SCHEMA_VERSION))

    def test_schema_version_mismatch_raises(self) -> None:
        self.storage.set_meta("schema_version", "0")
        other = Storage(self.db_path)
        try:
            with self.assertRaises(SchemaVersionError):
                other.init_schema()
        finally:
            other.close()

    def test_insert_defaults_to_discovered(self) -> None:
        paper_id = self._insert()
        paper = self.storage.get_paper(paper_id)
        self.assertEqual(paper["status"], "DISCOVERED")
        self.assertEqual(paper["source"], "arxiv")
        self.assertEqual(paper["review_required"], 0)

    def test_arxiv_id_unique(self) -> None:
        self._insert()
        with self.assertRaises(Exception):
            self._insert()

    def test_legal_transition(self) -> None:
        paper_id = self._insert()
        self.assertTrue(self.storage.transition_status(paper_id, "SCORED"))
        self.assertEqual(self.storage.get_paper(paper_id)["status"], "SCORED")

    def test_same_status_is_noop(self) -> None:
        paper_id = self._insert()
        self.assertFalse(self.storage.transition_status(paper_id, "DISCOVERED"))

    def test_illegal_transition_raises(self) -> None:
        paper_id = self._insert()
        with self.assertRaises(StorageError):
            self.storage.transition_status(paper_id, "READING")

    def test_unknown_status_raises(self) -> None:
        paper_id = self._insert()
        with self.assertRaises(StorageError):
            self.storage.transition_status(paper_id, "NOT_A_STATUS")

    def test_update_fields_rejects_status(self) -> None:
        paper_id = self._insert()
        with self.assertRaises(StorageError):
            self.storage.update_paper_fields(paper_id, {"status": "SCORED"})

    def test_review_reasons_accumulate_without_duplicates(self) -> None:
        paper_id = self._insert()
        self.storage.add_review_reason(paper_id, "confidence_low")
        self.storage.add_review_reason(paper_id, "confidence_low")
        self.storage.add_review_reason(paper_id, "border_score")
        paper = self.storage.get_paper(paper_id)
        self.assertEqual(paper["review_required"], 1)
        self.assertEqual(paper["review_reason"], "confidence_low;border_score")

    def test_merge_matched_keywords_keeps_max_weight(self) -> None:
        paper_id = self._insert()
        self.storage.merge_matched(
            paper_id, ["q1"], [{"kw": "multimodal", "field": "title", "w": 1.0}]
        )
        self.storage.merge_matched(
            paper_id, ["q1", "q2"], [{"kw": "multimodal", "field": "title", "w": 2.0}]
        )
        paper = self.storage.get_paper(paper_id)
        self.assertEqual(json_loads(paper["matched_queries"]), ["q1", "q2"])
        self.assertEqual(
            json_loads(paper["matched_keywords"]),
            [{"kw": "multimodal", "field": "title", "w": 2.0}],
        )

    def test_save_score_appends_history_and_moves_status(self) -> None:
        paper_id = self._insert()
        score = {
            "rule_score": 6.5,
            "final_score": 6.5,
            "scoring_method": "RULE_BASED",
            "confidence": "LOW",
            "category": "VLM",
            "reading_mode": "略读",
            "multimodal_score": 7.0,
            "cv_score": 6.0,
            "method_score": None,
            "research_score": None,
            "score_reason": "规则评分",
            "matched_evidence": [],
            "matched_keywords": [],
            "uncertainty": "",
        }
        self.storage.save_score(paper_id, "20261209_001", score)
        self.assertEqual(self.storage.get_paper(paper_id)["status"], "SCORED")

        # 第二次评分：追加，不覆盖
        score["final_score"] = 4.0
        self.storage.save_score(paper_id, "20261209_002", score)
        history = self.storage.execute(
            "SELECT final_score FROM scoring_history WHERE paper_id = ? ORDER BY id",
            (paper_id,),
        ).fetchall()
        self.assertEqual([r["final_score"] for r in history], [6.5, 4.0])
        # papers 表保存当前生效分（最近一次）
        self.assertEqual(self.storage.get_paper(paper_id)["final_score"], 4.0)

    def test_papers_needing_score_skips_unchanged(self) -> None:
        paper_id = self._insert()
        score = {
            "rule_score": 6.5,
            "final_score": 6.5,
            "scoring_method": "RULE_BASED",
            "confidence": "LOW",
        }
        self.storage.save_score(paper_id, "run1", score)
        self.assertEqual(self.storage.papers_needing_score(), [])

        # 摘要变化 → 需要重新评分
        from src.dedup import abstract_hash

        self.storage.update_paper_fields(
            paper_id,
            {"abstract": "changed", "abstract_hash": abstract_hash("changed")},
        )
        self.assertEqual(len(self.storage.papers_needing_score()), 1)

    def test_run_id_sequence(self) -> None:
        from datetime import datetime, timezone

        now = datetime(2026, 12, 9, tzinfo=timezone.utc)
        self.assertEqual(self.storage.next_run_id(now), "20261209_001")
        self.storage.create_run("20261209_001", "a", "b", False, {})
        self.assertEqual(self.storage.next_run_id(now), "20261209_002")

    def test_abandon_running_runs(self) -> None:
        self.storage.create_run("20261209_001", "a", "b", False, {})
        abandoned = self.storage.abandon_running_runs()
        self.assertEqual(abandoned, ["20261209_001"])
        self.assertEqual(self.storage.get_run("20261209_001")["status"], "ABANDONED")

    def test_checkpoint_not_advanced_on_failure(self) -> None:
        self.storage.upsert_checkpoint(
            "vlm_core", "OK", "run1", window_from="2026-12-01T00:00:00Z",
            window_to="2026-12-08T23:59:59Z",
        )
        self.storage.upsert_checkpoint("vlm_core", "FAILED", "run2", error="timeout")
        cp = self.storage.get_checkpoint("vlm_core")
        self.assertEqual(cp["status"], "FAILED")
        self.assertEqual(cp["last_window_to"], "2026-12-08T23:59:59Z")
        self.assertEqual(cp["last_error"], "timeout")


if __name__ == "__main__":
    unittest.main()
