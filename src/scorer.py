"""评分编排（§2 Stage 3 / §7.6）。

流程：规则预筛 → 按 rule_score 降序排序 → 预算控制 → LLM 评分（失败则单篇降级）
→ 程序重算总分 → 分档 → 写 `papers` 当前分与 `scoring_history`。

三条硬规则：
- LLM 失败（超时 / JSON 错误）的论文**不写入 scoring_history**，只置 PENDING_SCORE + review_required。
- 预算不足的论文用规则分作为当前生效分，status = PENDING_SCORE，下一轮优先补评。
- 无摘要或摘要过短的论文**不调 LLM**（§19.3），直接用规则分并强制 review_required。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

from . import config as cfg
from .scorer_llm import (
    LLMOutputError,
    LLMRequestError,
    LLMScorer,
    LLMUnavailable,
    compute_final_score,
)
from .scorer_rule import RuleScore, evaluate_review_flags, score_rule
from .storage import Storage, json_loads

logger = logging.getLogger(__name__)


@dataclass
class ScoringStats:
    candidates: int = 0
    llm_scored: int = 0
    llm_failed: int = 0
    rule_scored: int = 0
    pending_budget: int = 0
    skipped_no_abstract: int = 0
    truncated_by_limit: int = 0
    llm_calls: int = 0
    llm_tokens: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_used: bool = False
    gate_applied: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GateResult:
    applied: bool
    final_score: float
    original_score: float
    note: str = ""


def apply_visual_gate(cv_score: float | None, final_score: float, gate: cfg.VisualGate) -> GateResult:
    """视觉门控：cv_score 过低说明这篇论文与视觉基本无关。

    四个维度是加权的，一篇「纯 NLP + 新架构」的论文可能拿到
    task 8 / cv 1 / method 8 / research 8 → 总分 6.6，照样进 NORMAL 档被下载。
    门控把它的总分压到下载门槛以下，并标记 review_required 交给人判断——
    **不静默淘汰**，论文仍会出现在审核清单里。

    对 LLM 评分与规则评分**同样生效**。
    """
    if not gate.enabled or cv_score is None:
        return GateResult(applied=False, final_score=final_score, original_score=final_score)
    if cv_score > gate.max_cv_score:
        return GateResult(applied=False, final_score=final_score, original_score=final_score)
    if final_score <= gate.cap_final_score:
        # 本来就在门槛以下，不需要压分，但仍要标记出来让人工复核
        return GateResult(
            applied=True,
            final_score=final_score,
            original_score=final_score,
            note=(
                f"视觉门控：cv_score={cv_score:g} ≤ {gate.max_cv_score:g}，"
                f"与视觉基本无关（总分 {final_score} 原本就在门槛以下，未改动）"
            ),
        )
    return GateResult(
        applied=True,
        final_score=gate.cap_final_score,
        original_score=final_score,
        note=(
            f"视觉门控：cv_score={cv_score:g} ≤ {gate.max_cv_score:g}，"
            f"与视觉基本无关，总分由 {final_score} 压到 {gate.cap_final_score}"
        ),
    )


def infer_category(paper: Mapping[str, Any], config: cfg.Config) -> str:
    """规则评分无法判断子方向，取首个命中查询的 subdirection_hint，否则 OTHER。"""
    hints = {g.id: g.subdirection_hint for g in config.groups}
    for query_id in json_loads(paper.get("matched_queries"), []) or []:
        if query_id in hints:
            return hints[query_id]
    return "OTHER"


def build_review_flags(
    paper: Mapping[str, Any],
    *,
    confidence: str,
    final_score: float,
    exclude_hits: list[str],
    config: cfg.Config,
) -> list[str]:
    """§5.3 的 review_required 触发条件（与评分方法无关的通用实现）。"""
    from .scorer_rule import is_survey_or_position

    reasons: list[str] = []
    if confidence == "LOW":
        reasons.append("confidence_low")

    abstract = (paper.get("abstract") or "").strip()
    if not abstract:
        reasons.append("abstract_missing")
    elif len(abstract) < config.scoring.review.min_abstract_length:
        reasons.append("abstract_too_short")

    if is_survey_or_position(paper.get("title") or "", paper.get("comment")):
        reasons.append("survey_or_position")

    if abs(final_score - config.download.threshold) <= config.scoring.review.border_margin:
        reasons.append("border_score")

    for word in exclude_hits:
        reasons.append(f"exclude_hit:{word}")

    return reasons


def _save_rule_score(
    storage: Storage,
    config: cfg.Config,
    run_id: str,
    paper: dict[str, Any],
    rule: RuleScore,
    target_status: str = "SCORED",
    extra_reasons: tuple[str, ...] = (),
) -> bool:
    """写入规则评分。返回视觉门控是否触发。"""
    paper_id = int(paper["paper_id"])
    score_dict = rule.to_score_dict()
    score_dict["category"] = infer_category(paper, config)

    gate = apply_visual_gate(
        rule.cv_score, float(score_dict["final_score"]), config.scoring.visual_gate
    )
    if gate.applied:
        score_dict["final_score"] = gate.final_score
        score_dict["score_reason"] = f"{score_dict['score_reason']}；{gate.note}"
        band = config.scoring.band_for(gate.final_score)
        score_dict["reading_mode"] = band.reading_mode

    storage.save_score(paper_id, run_id, score_dict, target_status=target_status)
    for reason in build_review_flags(
        paper,
        confidence=rule.confidence,
        final_score=float(score_dict["final_score"]),
        exclude_hits=rule.exclude_hits,
        config=config,
    ):
        storage.add_review_reason(paper_id, reason)
    for reason in extra_reasons:
        storage.add_review_reason(paper_id, reason)
    if gate.applied:
        storage.add_review_reason(paper_id, "non_visual")
    return gate.applied


def _save_llm_score(
    storage: Storage,
    config: cfg.Config,
    run_id: str,
    paper: dict[str, Any],
    rule: RuleScore,
    result: Any,
) -> bool:
    """写入 LLM 评分。返回视觉门控是否触发。"""
    paper_id = int(paper["paper_id"])
    output = result.output

    # 硬约束：总分必须由程序重算（§7.3），不信任任何外部传入的 final_score
    program_final = compute_final_score(
        output.task_score,
        output.cv_score,
        output.method_score,
        output.research_score,
        config.scoring,
    )

    gate = apply_visual_gate(
        output.cv_score, program_final, config.scoring.visual_gate
    )
    final_score = gate.final_score
    band = config.scoring.band_for(final_score)
    score_reason = output.score_reason
    if gate.applied:
        score_reason = f"{score_reason}；{gate.note}"

    score_dict = {
        "task_score": output.task_score,
        "cv_score": output.cv_score,
        "method_score": output.method_score,
        "research_score": output.research_score,
        "rule_score": rule.rule_score,  # 保留规则预筛分，便于与 LLM 分对照
        "final_score": final_score,
        "confidence": output.confidence,
        "scoring_method": "LLM",
        "score_reason": score_reason,
        "matched_evidence": output.matched_evidence,
        "matched_keywords": output.matched_keywords,
        "uncertainty": output.uncertainty,
        "model_name": result.model_name,
        "prompt_version": result.prompt_version,
        "category": output.category,
        "reading_mode": band.reading_mode,
    }
    storage.save_score(paper_id, run_id, score_dict)
    for reason in build_review_flags(
        paper,
        confidence=output.confidence,
        final_score=final_score,
        exclude_hits=rule.exclude_hits,
        config=config,
    ):
        storage.add_review_reason(paper_id, reason)
    if gate.applied:
        storage.add_review_reason(paper_id, "non_visual")
    return gate.applied


def _append_gate_note(stats: ScoringStats, config: cfg.Config) -> None:
    gate = config.scoring.visual_gate
    if not gate.enabled:
        return
    if stats.gate_applied:
        stats.notes.append(
            f"视觉门控触发 {stats.gate_applied} 篇：cv_score ≤ {gate.max_cv_score:g} "
            f"（与视觉基本无关），总分上限压到 {gate.cap_final_score}，"
            "并标记 non_visual 交人工复核（未淘汰）。"
        )


def score_papers(
    storage: Storage,
    config: cfg.Config,
    run_id: str,
    *,
    use_llm: bool = True,
    limit: int | None = None,
    scorer: LLMScorer | None = None,
) -> ScoringStats:
    """对本轮需要评分的论文执行评分。"""
    stats = ScoringStats()

    candidates = storage.papers_needing_score()
    prescreen: list[tuple[RuleScore, dict[str, Any]]] = []
    for paper in candidates:
        paper_dict = dict(paper)
        prescreen.append((score_rule(paper_dict, config), paper_dict))

    # §7.6：按 rule_score 降序，决定预算紧张时先评谁
    prescreen.sort(key=lambda item: (-item[0].rule_score, int(item[1]["paper_id"])))
    stats.candidates = len(prescreen)

    if limit is not None and limit < len(prescreen):
        stats.truncated_by_limit = len(prescreen) - limit
        prescreen = prescreen[:limit]
        stats.notes.append(
            f"--limit {limit}：按 rule_score 降序截断，{stats.truncated_by_limit} 篇未评分。"
        )

    if not use_llm:
        stats.notes.append("本轮未使用 LLM（--no-llm 或 llm.enabled=false），全部规则评分。")
        for rule, paper in prescreen:
            if _save_rule_score(storage, config, run_id, paper, rule):
                stats.gate_applied += 1
            stats.rule_scored += 1
        _append_gate_note(stats, config)
        return stats

    if scorer is None:
        try:
            scorer = LLMScorer(config)
        except LLMUnavailable as exc:
            stats.notes.append(f"LLM 不可用（{exc}），本轮全部降级为规则评分。")
            logger.warning("LLM 不可用：%s", exc)
            scorer = None

    if scorer is not None and not scorer.available():
        stats.notes.append(f"LLM 不可用（{scorer.unavailable_reason()}），本轮全部降级为规则评分。")
        logger.warning("LLM 不可用：%s", scorer.unavailable_reason())
        scorer = None

    if scorer is None:
        for rule, paper in prescreen:
            if _save_rule_score(storage, config, run_id, paper, rule):
                stats.gate_applied += 1
            stats.rule_scored += 1
        _append_gate_note(stats, config)
        return stats

    stats.llm_used = True
    budget = config.llm.max_calls_per_run
    logger.info("LLM 评分开始：候选 %d 篇，预算 %d 次调用", len(prescreen), budget)

    for rule, paper in prescreen:
        paper_id = int(paper["paper_id"])
        abstract = (paper.get("abstract") or "").strip()

        # §19.3：无摘要或摘要过短 → 不调 LLM，强制 review_required
        if not abstract or len(abstract) < config.scoring.review.min_abstract_length:
            if _save_rule_score(storage, config, run_id, paper, rule):
                stats.gate_applied += 1
            stats.rule_scored += 1
            stats.skipped_no_abstract += 1
            continue

        if scorer.calls_made >= budget:
            if _save_rule_score(
                storage,
                config,
                run_id,
                paper,
                rule,
                target_status="PENDING_SCORE",
                extra_reasons=("llm_budget_exceeded",),
            ):
                stats.gate_applied += 1
            stats.pending_budget += 1
            continue

        try:
            result = scorer.score(paper)
        except LLMOutputError as exc:
            logger.error("论文 %s LLM 输出错误：%s", paper["arxiv_id_base"], exc)
            storage.mark_pending_score(paper_id, rule.rule_score, "llm_json_error")
            stats.llm_failed += 1
            continue
        except LLMRequestError as exc:
            logger.error("论文 %s LLM 请求错误：%s", paper["arxiv_id_base"], exc)
            reason = "llm_timeout" if "timeout" in str(exc).lower() else "llm_request_error"
            storage.mark_pending_score(paper_id, rule.rule_score, reason)
            stats.llm_failed += 1
            continue

        if _save_llm_score(storage, config, run_id, paper, rule, result):
            stats.gate_applied += 1
        stats.llm_scored += 1

    stats.llm_calls = scorer.calls_made
    stats.llm_tokens = scorer.total_tokens
    stats.llm_prompt_tokens = scorer.prompt_tokens
    stats.llm_completion_tokens = scorer.completion_tokens

    if stats.pending_budget:
        stats.notes.append(
            f"LLM 预算 {budget} 次已用尽：{stats.pending_budget} 篇用规则分并置 PENDING_SCORE，"
            "下一轮优先补评。"
        )
    if stats.llm_failed:
        stats.notes.append(
            f"{stats.llm_failed} 篇 LLM 评分失败，已置 PENDING_SCORE 且未写入 scoring_history。"
        )
    if stats.skipped_no_abstract:
        stats.notes.append(
            f"{stats.skipped_no_abstract} 篇无摘要或摘要过短，按 §19.3 未调用 LLM。"
        )
    _append_gate_note(stats, config)

    if stats.llm_calls > budget:
        stats.notes.append(
            f"LLM 实际调用 {stats.llm_calls} 次，超过预算 {budget}（重试消耗了额外调用）。"
        )

    return stats
