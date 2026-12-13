"""评分编排测试：视觉门控（对 LLM 与规则评分同样生效）。

**不发起任何真实网络请求**：LLM 路径用假的 LLMScoreResult，规则路径直接算分。
"""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

from src import config as cfg
from src.scorer import apply_visual_gate, score_papers
from src.scorer_llm import LLMOutput, LLMScoreResult
from src.storage import Storage


def make_llm_result(cv_score: float, task: float = 8.0) -> LLMScoreResult:
    output = LLMOutput(
        task_score=task,
        cv_score=cv_score,
        method_score=8.0,
        research_score=8.0,
        final_score=0.0,
        confidence="HIGH",
        score_reason="测试用的评分理由",
        matched_evidence=[],
        uncertainty="",
        category="SOD",
        matched_keywords=[],
    )
    return LLMScoreResult(
        output=output,
        model_name="test-model",
        prompt_version="v1",
        attempts=1,
    )


class TestApplyVisualGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = cfg.VisualGate(enabled=True, max_cv_score=2.0, cap_final_score=4.9)

    def test_caps_high_score_when_cv_low(self) -> None:
        result = apply_visual_gate(1.0, 6.6, self.gate)
        self.assertTrue(result.applied)
        self.assertEqual(result.final_score, 4.9)
        self.assertEqual(result.original_score, 6.6)
        self.assertIn("视觉门控", result.note)

    def test_boundary_is_inclusive(self) -> None:
        self.assertTrue(apply_visual_gate(2.0, 8.5, self.gate).applied)
        self.assertFalse(apply_visual_gate(2.1, 8.5, self.gate).applied)

    def test_no_change_when_already_below_cap(self) -> None:
        result = apply_visual_gate(1.0, 3.0, self.gate)
        self.assertTrue(result.applied)  # 仍要标记复核
        self.assertEqual(result.final_score, 3.0)  # 但分数不变

    def test_disabled(self) -> None:
        gate = dataclasses.replace(self.gate, enabled=False)
        result = apply_visual_gate(1.0, 6.6, gate)
        self.assertFalse(result.applied)
        self.assertEqual(result.final_score, 6.6)

    def test_none_cv_score(self) -> None:
        result = apply_visual_gate(None, 7.0, self.gate)
        self.assertFalse(result.applied)
        self.assertEqual(result.final_score, 7.0)


class TestGateInScoring(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.storage = Storage(Path(self._tmp.name) / "test.db")
        self.addCleanup(self.storage.close)
        self.storage.init_schema()
        self.config = cfg.load_config()

    def _insert(self, arxiv_id: str, abstract: str = "A vision language model for images.") -> int:
        return self.storage.insert_paper(
            {
                "arxiv_id_base": arxiv_id,
                "version": 1,
                "title": f"Paper {arxiv_id}",
                "authors": ["Wei Zhang"],
                "abstract": abstract,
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
                "matched_keywords": "[]",
            }
        )

    def test_llm_path_applies_gate(self) -> None:
        """LLM 给了 cv=1 但总分 6.6 → 门控压到 4.9 并标记复核。"""
        paper_id = self._insert("2401.90001")
        from src.scorer import _save_llm_score
        from src.scorer_rule import score_rule

        paper = dict(self.storage.get_paper(paper_id))
        rule = score_rule(paper, self.config)
        applied = _save_llm_score(
            self.storage, self.config, "run1", paper, rule, make_llm_result(cv_score=1.0)
        )

        self.assertTrue(applied)
        row = self.storage.get_paper(paper_id)
        self.assertEqual(row["final_score"], 4.9)
        self.assertEqual(row["review_required"], 1)
        self.assertIn("non_visual", row["review_reason"])
        # 原始维度分保留在历史里，可追溯
        history = self.storage.latest_history(paper_id)
        self.assertEqual(history["cv_score"], 1.0)
        self.assertEqual(history["task_score"], 8.0)
        self.assertIn("视觉门控", history["score_reason"])

    def test_llm_path_not_applied_when_visual(self) -> None:
        paper_id = self._insert("2401.90002")
        from src.scorer import _save_llm_score
        from src.scorer_rule import score_rule

        paper = dict(self.storage.get_paper(paper_id))
        rule = score_rule(paper, self.config)
        applied = _save_llm_score(
            self.storage, self.config, "run1", paper, rule, make_llm_result(cv_score=7.0)
        )

        self.assertFalse(applied)
        row = self.storage.get_paper(paper_id)
        self.assertGreater(row["final_score"], 4.9)
        self.assertNotIn("non_visual_multimodal", row["review_reason"] or "")

    def test_rule_path_applies_gate(self) -> None:
        """规则评分下，没有视觉关键词的论文 cv_score 低 → 同样被门控标记。"""
        paper_id = self._insert(
            "2401.90003",
            abstract="A speech and text model for dialogue systems.",
        )
        self.storage.execute(
            "UPDATE papers SET title = ? WHERE paper_id = ?",
            ("A Speech-Text Model for Dialogue", paper_id),
        )
        self.storage.commit()

        stats = score_papers(self.storage, self.config, "run1", use_llm=False)
        row = self.storage.get_paper(paper_id)
        self.assertEqual(stats.gate_applied, 1)
        self.assertEqual(row["review_required"], 1)
        self.assertIn("non_visual", row["review_reason"])
        self.assertLessEqual(row["final_score"], 4.9)

    def test_gate_does_not_silently_drop(self) -> None:
        """门控只压分 + 标记复核，论文必须仍然出现在审核清单里。"""
        paper_id = self._insert("2401.90004")
        from src.scorer import _save_llm_score
        from src.scorer_rule import score_rule

        paper = dict(self.storage.get_paper(paper_id))
        rule = score_rule(paper, self.config)
        _save_llm_score(
            self.storage, self.config, "run1", paper, rule, make_llm_result(cv_score=0.0)
        )

        row = self.storage.get_paper(paper_id)
        self.assertEqual(row["status"], "SCORED")  # 状态正常，不是被淘汰
        self.assertIsNotNone(row["final_score"])
        self.assertEqual(row["review_required"], 1)

    def test_gate_disabled_in_config(self) -> None:
        config = dataclasses.replace(
            self.config,
            scoring=dataclasses.replace(
                self.config.scoring, visual_gate=cfg.VisualGate(enabled=False)
            ),
        )
        paper_id = self._insert("2401.90005")
        from src.scorer import _save_llm_score
        from src.scorer_rule import score_rule

        paper = dict(self.storage.get_paper(paper_id))
        rule = score_rule(paper, config)
        applied = _save_llm_score(
            self.storage, config, "run1", paper, rule, make_llm_result(cv_score=1.0)
        )
        self.assertFalse(applied)
        self.assertGreater(self.storage.get_paper(paper_id)["final_score"], 4.9)


if __name__ == "__main__":
    unittest.main()
