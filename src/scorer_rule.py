"""规则评分（§7.5）。

两个用途：(a) LLM 不可用时的降级方案；(b) LLM 调用前的预筛与排序。
必须可解释、确定性、可复现。

注意（§7.5）：RULE_BASED 的分数不得与 LLM 的分数比较或混排；报告中必须分列。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from typing import Any, Mapping

from .config import Band, Config

SURVEY_WORDS = ("survey", "position", "review")


def round1(value: float) -> float:
    """四舍五入到一位小数。

    §7.3 要求"先四舍五入到一位小数，再做分档判断"。这里显式使用 ROUND_HALF_UP，
    避免 Python 内置 round 的银行家舍入导致 2.75 → 2.8 / 7.95 → 8.0 之类的边界不稳定。
    """
    return float(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


@lru_cache(maxsize=512)
def _compile_keyword(word: str) -> re.Pattern[str]:
    """关键词 → 正则。

    匹配规则（§7.5 未定义，按最保守的确定性方案实现）：
    - 大小写不敏感；
    - 词边界保护：`VLM` 不会命中 `VLMbased`，`image` 不会命中 `images`；
    - 关键词内部的空格与连字符等价：`image-text` 同时命中 `image-text` 与 `image text`。
    """
    tokens = [t for t in re.split(r"[\s\-]+", word.strip()) if t]
    body = r"[\s\-]+".join(re.escape(t) for t in tokens)
    return re.compile(r"(?<![0-9a-z])" + body + r"(?![0-9a-z])", re.IGNORECASE)


def find_hits(
    title: str,
    abstract: str,
    words: tuple[str, ...],
    title_weight: float,
    abstract_weight: float,
) -> list[dict[str, Any]]:
    """返回关键词命中明细，结构同 §8.1 的 matched_keywords。

    同一关键词最多计 2 次（标题 1 次 + 摘要 1 次）。
    """
    hits: list[dict[str, Any]] = []
    for word in words:
        pattern = _compile_keyword(word)
        if pattern.search(title or ""):
            hits.append({"kw": word, "field": "title", "w": title_weight})
        if pattern.search(abstract or ""):
            hits.append({"kw": word, "field": "abstract", "w": abstract_weight})
    return hits


def collect_hits(title: str, abstract: str, config: Config) -> list[dict[str, Any]]:
    """收集 task + cv 两张关键词表的全部命中明细（用于 matched_keywords 累积）。"""
    rule = config.scoring.rule_scoring
    hits = find_hits(
        title,
        abstract,
        config.rule_keywords["task"],
        rule.title_hit_weight,
        rule.abstract_hit_weight,
    )
    hits += find_hits(
        title,
        abstract,
        config.rule_keywords["cv"],
        rule.title_hit_weight,
        rule.abstract_hit_weight,
    )
    return hits


def find_exclude_hits(title: str, abstract: str, exclude: tuple[str, ...]) -> list[str]:
    return [w for w in exclude if _compile_keyword(w).search(f"{title} {abstract}")]


def is_survey_or_position(title: str, comment: str | None) -> bool:
    """§5.3：论文为综述/立场论文（comment 或标题含 survey / position / review）。"""
    text = f"{title or ''} {comment or ''}"
    return any(_compile_keyword(w).search(text) for w in SURVEY_WORDS)


@dataclass(frozen=True)
class RuleScore:
    task_score: float
    cv_score: float
    method_score: None  # §7.5：规则无法判断，置 null
    research_score: None
    rule_score: float
    final_score: float
    confidence: str
    scoring_method: str
    score_reason: str
    matched_keywords: list[dict[str, Any]]
    exclude_hits: list[str]
    band: Band
    model_name: None = None
    prompt_version: None = None
    matched_evidence: tuple[str, ...] = ()
    uncertainty: str = ""

    def to_score_dict(self) -> dict[str, Any]:
        return {
            "task_score": self.task_score,
            "cv_score": self.cv_score,
            "method_score": self.method_score,
            "research_score": self.research_score,
            "rule_score": self.rule_score,
            "final_score": self.final_score,
            "confidence": self.confidence,
            "scoring_method": self.scoring_method,
            "score_reason": self.score_reason,
            "matched_keywords": self.matched_keywords,
            "matched_evidence": list(self.matched_evidence),
            "uncertainty": self.uncertainty,
            "model_name": self.model_name,
            "prompt_version": self.prompt_version,
            "reading_mode": self.band.reading_mode,
            "category": None,  # 由调用方按 subdirection_hint 填充
        }


def score_rule(paper: Mapping[str, Any], config: Config) -> RuleScore:
    """§7.5 的确定性公式。

    paper 需要包含：title, abstract, primary_category。
    """
    scoring = config.scoring
    rule = scoring.rule_scoring
    title = paper.get("title") or ""
    abstract = paper.get("abstract") or ""
    primary = paper.get("primary_category") or ""

    task_hits = find_hits(
        title, abstract, config.rule_keywords["task"], rule.title_hit_weight, rule.abstract_hit_weight
    )
    cv_hits = find_hits(
        title, abstract, config.rule_keywords["cv"], rule.title_hit_weight, rule.abstract_hit_weight
    )

    task_raw = sum(h["w"] for h in task_hits)
    cv_raw = sum(h["w"] for h in cv_hits)

    cat_bonus_task = rule.cat_bonus_task.get(primary, 0.0)
    cat_bonus_cv = rule.cat_bonus_cv.get(primary, 0.0)

    task_score = min(10.0, task_raw + cat_bonus_task)
    cv_score = min(10.0, cv_raw + cat_bonus_cv)

    # 总分：按可用维度归一化（method / research 规则无法判断）
    w_task = scoring.dimensions["task_score"].weight
    w_cv = scoring.dimensions["cv_score"].weight
    base = round1((w_task * task_score + w_cv * cv_score) / (w_task + w_cv))

    exclude_hits = find_exclude_hits(title, abstract, config.exclude)
    rule_score = round1(base * rule.exclude_penalty) if exclude_hits else base

    matched_keywords = task_hits + cv_hits
    reason = _build_reason(
        task_hits=task_hits,
        cv_hits=cv_hits,
        primary=primary,
        cat_bonus_task=cat_bonus_task,
        cat_bonus_cv=cat_bonus_cv,
        base=base,
        rule_score=rule_score,
        exclude_hits=exclude_hits,
        penalty=rule.exclude_penalty,
    )

    band = scoring.band_for(rule_score)
    return RuleScore(
        task_score=task_score,
        cv_score=cv_score,
        method_score=None,
        research_score=None,
        rule_score=rule_score,
        final_score=rule_score,
        confidence="LOW",  # §7.5：强制 LOW
        scoring_method="RULE_BASED",
        score_reason=reason,
        matched_keywords=matched_keywords,
        exclude_hits=exclude_hits,
        band=band,
        uncertainty="规则评分只衡量关键词密度，method_score 与 research_score 无法判断。",
    )


def _build_reason(
    task_hits: list[dict[str, Any]],
    cv_hits: list[dict[str, Any]],
    primary: str,
    cat_bonus_task: float,
    cat_bonus_cv: float,
    base: float,
    rule_score: float,
    exclude_hits: list[str],
    penalty: float,
) -> str:
    def fmt(hits: list[dict[str, Any]]) -> str:
        if not hits:
            return "无"
        return "、".join(f"{h['kw']}({h['field']}+{h['w']:g})" for h in hits)

    parts = [
        f"规则评分（RULE_BASED）。任务词命中：{fmt(task_hits)}",
        f"视觉词命中：{fmt(cv_hits)}",
        f"主分类 {primary or '未知'} 加分 task+{cat_bonus_task:g} / cv+{cat_bonus_cv:g}",
        f"归一化分 {base}",
    ]
    if exclude_hits:
        parts.append(f"命中排除词 {'、'.join(exclude_hits)}，规则分 ×{penalty:g} → {rule_score}")
    parts.append("method/research 维度规则无法判断，故 confidence=LOW。")
    return "；".join(parts)


def evaluate_review_flags(
    paper: Mapping[str, Any],
    score: RuleScore,
    config: Config,
) -> list[str]:
    """§5.3 的 review_required 触发条件（返回原因列表，空列表表示不需要复核）。"""
    reasons: list[str] = []

    if score.confidence == "LOW":
        reasons.append("confidence_low")

    abstract = (paper.get("abstract") or "").strip()
    if not abstract:
        reasons.append("abstract_missing")
    elif len(abstract) < config.scoring.review.min_abstract_length:
        reasons.append("abstract_too_short")

    if is_survey_or_position(paper.get("title") or "", paper.get("comment")):
        reasons.append("survey_or_position")

    threshold = config.download.threshold
    if abs(score.final_score - threshold) <= config.scoring.review.border_margin:
        reasons.append("border_score")

    for word in score.exclude_hits:
        reasons.append(f"exclude_hit:{word}")

    return reasons
