"""规则评分测试（§7.5 公式必须可复现、§7.4 分档边界）。"""

from __future__ import annotations

import dataclasses
import unittest

from src import config as cfg
from src.scorer_rule import (
    collect_hits,
    evaluate_review_flags,
    find_hits,
    is_survey_or_position,
    round1,
    score_rule,
)


class TestRound1(unittest.TestCase):
    def test_half_up(self) -> None:
        self.assertEqual(round1(7.95), 8.0)
        self.assertEqual(round1(2.75), 2.8)
        self.assertEqual(round1(4.949), 4.9)
        self.assertEqual(round1(5.0), 5.0)


class TestBands(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = cfg.load_config()

    def test_boundaries(self) -> None:
        bands = self.config.scoring
        # §7.3：必须先四舍五入到一位小数，再做分档判断
        self.assertEqual(bands.band_for(round1(7.95)).name, "HIGH_PRIORITY")
        self.assertEqual(bands.band_for(8.0).name, "HIGH_PRIORITY")
        self.assertEqual(bands.band_for(10.0).name, "HIGH_PRIORITY")
        self.assertEqual(bands.band_for(7.9).name, "NORMAL")
        self.assertEqual(bands.band_for(6.0).name, "NORMAL")
        self.assertEqual(bands.band_for(5.0).name, "BORDERLINE")
        self.assertEqual(bands.band_for(4.9).name, "LOW_PRIORITY")
        self.assertEqual(bands.band_for(0.0).name, "LOW_PRIORITY")

    def test_reading_mode(self) -> None:
        bands = self.config.scoring
        self.assertEqual(bands.band_for(8.5).reading_mode, "精读")
        self.assertEqual(bands.band_for(6.5).reading_mode, "略读")
        self.assertEqual(bands.band_for(5.5).reading_mode, "选读")
        self.assertIsNone(bands.band_for(2.0).reading_mode)

    def test_download_flags(self) -> None:
        bands = self.config.scoring
        self.assertTrue(bands.band_for(5.0).download)
        self.assertFalse(bands.band_for(4.9).download)


class TestFindHits(unittest.TestCase):
    def test_title_and_abstract_weights(self) -> None:
        hits = find_hits(
            "A multimodal model",
            "We use multimodal data",
            ("multimodal",),
            2.0,
            1.0,
        )
        self.assertEqual(
            hits,
            [
                {"kw": "multimodal", "field": "title", "w": 2.0},
                {"kw": "multimodal", "field": "abstract", "w": 1.0},
            ],
        )

    def test_keyword_counted_at_most_twice(self) -> None:
        hits = find_hits("multimodal multimodal", "multimodal", ("multimodal",), 2.0, 1.0)
        self.assertEqual(len(hits), 2)

    def test_word_boundary_protection(self) -> None:
        self.assertEqual(find_hits("VLMbased model", "", ("VLM",), 2.0, 1.0), [])
        self.assertEqual(len(find_hits("A VLM-based model", "", ("VLM",), 2.0, 1.0)), 1)

    def test_hyphen_and_space_equivalent(self) -> None:
        self.assertEqual(len(find_hits("image-text alignment", "", ("image-text",), 2.0, 1.0)), 1)
        self.assertEqual(len(find_hits("image text alignment", "", ("image-text",), 2.0, 1.0)), 1)

    def test_case_insensitive(self) -> None:
        self.assertEqual(len(find_hits("MULTIMODAL", "", ("multimodal",), 2.0, 1.0)), 1)


# 公式测试必须用「受控的关键词表」，不能依赖 config/keywords.yaml 的具体内容——
# 否则改一次关键词表，测试就会因为数字对不上而失败，而公式本身并没有坏。
CONTROLLED_KEYWORDS = {
    "task": ("small object detection", "tiny object"),
    "cv": ("vision", "image"),
}

CONTROLLED_RULE_SCORING = cfg.RuleScoring(
    title_hit_weight=2.0,
    abstract_hit_weight=1.0,
    cat_bonus_task={"cs.CV": 2.0, "cs.RO": 1.0},
    cat_bonus_cv={"cs.CV": 2.0, "cs.RO": 1.0},
    exclude_penalty=0.5,
)


def controlled_config():
    """真实配置 + 受控关键词表与分类加分（权重、档位、排除词仍用真实值）。"""
    base = cfg.load_config()
    scoring = dataclasses.replace(base.scoring, rule_scoring=CONTROLLED_RULE_SCORING)
    return dataclasses.replace(base, rule_keywords=CONTROLLED_KEYWORDS, scoring=scoring)


class TestScoreRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = controlled_config()

    def test_formula_is_reproducible(self) -> None:
        paper = {
            "title": "Small Object Detection with Vision Transformers",
            "abstract": "We propose a tiny object detector.",
            "primary_category": "cs.CV",
            "comment": None,
        }
        score = score_rule(paper, self.config)
        # task_raw = small object detection(2.0) + tiny object(1.0) = 3.0，cat_bonus_task = 2.0
        self.assertEqual(score.task_score, 5.0)
        # cv_raw = vision(2.0)，cat_bonus_cv = 2.0
        self.assertEqual(score.cv_score, 4.0)
        # (0.4 * 5 + 0.2 * 4) / 0.6 = 4.666... → 4.7
        self.assertEqual(score.rule_score, 4.7)
        self.assertEqual(score.final_score, 4.7)
        self.assertEqual(score.confidence, "LOW")
        self.assertEqual(score.scoring_method, "RULE_BASED")
        self.assertIsNone(score.method_score)
        self.assertIsNone(score.research_score)
        self.assertTrue(score.score_reason)
        self.assertIn("small object detection", score.score_reason)

    def test_score_is_capped_at_ten(self) -> None:
        """命中权重叠加后超过 10 分时必须被截到 10（§7.5 的 min(10, ...)）。"""
        many = ("small object", "tiny object", "dim small target", "low viewpoint",
                "onboard camera", "gait-induced")
        config = dataclasses.replace(self.config, rule_keywords={"task": many, "cv": ()})
        paper = {
            # 标题里包含全部 6 个关键词：6 × 2.0 = 12.0，再加分类加分 2.0
            "title": "small object tiny object dim small target low viewpoint onboard camera gait-induced",
            "abstract": "",
            "primary_category": "cs.CV",
            "comment": None,
        }
        score = score_rule(paper, config)
        self.assertEqual(score.task_score, 10.0)
        self.assertLessEqual(score.final_score, 10.0)

    def test_category_bonus_differs(self) -> None:
        base = {
            "title": "A small object detector",
            "abstract": "",
            "comment": None,
        }
        cv = score_rule({**base, "primary_category": "cs.CV"}, self.config)
        ro = score_rule({**base, "primary_category": "cs.RO"}, self.config)
        other = score_rule({**base, "primary_category": "math.AG"}, self.config)
        self.assertGreater(cv.task_score, ro.task_score)
        self.assertGreater(ro.task_score, other.task_score)
        self.assertEqual(other.cv_score, 0.0)

    def test_exclude_word_penalty(self) -> None:
        paper = {
            "title": "A Survey of Small Object Detection",
            "abstract": "",
            "primary_category": "cs.CV",
            "comment": None,
        }
        score = score_rule(paper, self.config)
        self.assertIn("survey", score.exclude_hits)
        # 未惩罚归一化分 3.3，×0.5 → 1.65 → 1.7
        self.assertEqual(score.rule_score, 1.7)
        self.assertEqual(score.final_score, 1.7)

    def test_no_keyword_hit(self) -> None:
        paper = {
            "title": "On the Spectral Properties of Matrices",
            "abstract": "Purely theoretical work.",
            "primary_category": "math.AG",
            "comment": None,
        }
        score = score_rule(paper, self.config)
        self.assertEqual(score.task_score, 0.0)
        self.assertEqual(score.cv_score, 0.0)
        self.assertEqual(score.final_score, 0.0)
        self.assertEqual(score.band.name, "LOW_PRIORITY")

    def test_collect_hits_structure(self) -> None:
        hits = collect_hits("A small object detector", "tiny object image", self.config)
        for hit in hits:
            self.assertIn(hit["field"], ("title", "abstract"))
            self.assertIn(hit["w"], (2.0, 1.0))
            self.assertIsInstance(hit["kw"], str)


class TestReviewFlags(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = controlled_config()

    def _flags(self, **overrides) -> list[str]:
        paper = {
            "title": "Vision Language Model for Grounding",
            "abstract": "We propose a multimodal model " + "x" * 120,
            "primary_category": "cs.CV",
            "comment": None,
        }
        paper.update(overrides)
        score = score_rule(paper, self.config)
        return evaluate_review_flags(paper, score, self.config)

    def test_confidence_low_always_triggers(self) -> None:
        self.assertIn("confidence_low", self._flags())

    def test_missing_abstract(self) -> None:
        flags = self._flags(abstract="")
        self.assertIn("abstract_missing", flags)

    def test_short_abstract(self) -> None:
        flags = self._flags(abstract="too short")
        self.assertIn("abstract_too_short", flags)

    def test_survey_detection(self) -> None:
        self.assertTrue(is_survey_or_position("A Survey of X", None))
        self.assertTrue(is_survey_or_position("Some Paper", "Position paper"))
        self.assertFalse(is_survey_or_position("Vision Language Models", None))
        self.assertIn("survey_or_position", self._flags(title="A Survey of Multimodal Learning"))

    def test_border_score(self) -> None:
        # 构造一个恰好落在门槛 ±0.3 内的分数
        paper = {
            # task 命中 small object detection(2.0) + tiny object(1.0) = 3.0，加分类 2.0 → 5.0
            # cv   命中 vision(2.0) + image(1.0) = 3.0，加分类 2.0 → 5.0
            # 归一化 (0.4*5 + 0.2*5)/0.6 = 5.0，正好落在门槛 5.0 上
            "title": "Small Object Detection with Vision Transformers",
            "abstract": "We propose a tiny object detector for image data. " + "x" * 120,
            "primary_category": "cs.CV",
            "comment": None,
        }
        score = score_rule(paper, self.config)
        self.assertEqual(score.final_score, 5.0)
        self.assertIn("border_score", evaluate_review_flags(paper, score, self.config))

    def test_exclude_hit_reason(self) -> None:
        flags = self._flags(title="A Survey of Multimodal Learning")
        self.assertIn("exclude_hit:survey", flags)


if __name__ == "__main__":
    unittest.main()
