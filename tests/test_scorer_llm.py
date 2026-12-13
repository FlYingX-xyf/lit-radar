"""LLM 评分测试（§17：正常 JSON、JSON 格式错误、分数越界、evidence 非子串、总分不一致、未知子方向）。

**不发起任何真实网络请求**：全部使用假 session 与假 response。
"""

from __future__ import annotations

import json
import unittest
from typing import Any

from src import config as cfg
from src.scorer_llm import (
    LLMOutput,
    LLMOutputError,
    LLMRequestError,
    LLMScorer,
    clamp_score,
    compute_final_score,
    downgrade_confidence,
    extract_json_object,
    validate_evidence,
)

PAPER = {
    "title": "Vision-Language Pretraining for Grounding",
    "abstract": (
        "We present a vision language model that aligns image-text representations "
        "for visual grounding. Our multimodal approach improves accuracy."
    ),
    "primary_category": "cs.CV",
    "categories": ["cs.CV", "cs.CL"],
    "comment": "Accepted to CVPR 2026",  # 不得进入 LLM 输入
    "authors": ["Wei Zhang"],  # 不得进入 LLM 输入
}

GOOD_PAYLOAD = {
    "task_score": 9,
    "cv_score": 8,
    "method_score": 7,
    "research_score": 6,
    "final_score": 7.8,
    "confidence": "HIGH",
    "score_reason": "多模态是核心研究对象，方法有实质改进。",
    "matched_evidence": ["aligns image-text representations", "improves accuracy"],
    "uncertainty": "",
    "category": "SOD",
    "matched_keywords": ["vision language model"],
}


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """按顺序返回预设响应，并记录所有请求。"""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def post(self, url: str, headers=None, json=None, timeout=None) -> FakeResponse:
        self.requests.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if not self.responses:
            raise AssertionError("FakeSession 没有更多预设响应")
        return self.responses.pop(0)


def make_scorer(responses: list[FakeResponse], **kwargs) -> LLMScorer:
    config = cfg.load_config()
    env = {
        "LLM_BASE_URL": "https://example.invalid/v1",
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "test-model",
    }
    return LLMScorer(
        config,
        session=FakeSession(responses),
        env=env,
        prompt_text="SYSTEM PROMPT",
        sleep=lambda _seconds: None,
        **kwargs,
    )


def chat_response(content: str, usage: dict | None = None) -> FakeResponse:
    return FakeResponse(
        200,
        {
            "choices": [{"message": {"content": content}}],
            "usage": usage or {"total_tokens": 100},
        },
    )


class TestPureFunctions(unittest.TestCase):
    def test_clamp(self) -> None:
        self.assertEqual(clamp_score(11.5), (10.0, True))
        self.assertEqual(clamp_score(-2), (0.0, True))
        self.assertEqual(clamp_score(7.5), (7.5, False))

    def test_compute_final_score(self) -> None:
        scoring = cfg.load_config().scoring
        # 0.4*9 + 0.2*8 + 0.2*7 + 0.2*6 = 3.6+1.6+1.4+1.2 = 7.8
        self.assertEqual(compute_final_score(9, 8, 7, 6, scoring), 7.8)

    def test_extract_json_plain(self) -> None:
        self.assertEqual(extract_json_object('{"a": 1}'), '{"a": 1}')

    def test_extract_json_with_fence(self) -> None:
        text = '好的，结果如下：\n```json\n{"a": 1, "b": {"c": 2}}\n```\n希望有帮助'
        self.assertEqual(json.loads(extract_json_object(text)), {"a": 1, "b": {"c": 2}})

    def test_extract_json_with_braces_in_string(self) -> None:
        text = '{"reason": "包含 } 符号的文本", "score": 1}'
        self.assertEqual(json.loads(extract_json_object(text))["score"], 1)

    def test_extract_json_invalid(self) -> None:
        with self.assertRaises(ValueError):
            extract_json_object("完全没有 JSON")

    def test_validate_evidence(self) -> None:
        abstract = "We present a vision language model that aligns image-text representations."
        kept, dropped = validate_evidence(
            [
                "aligns image-text representations",
                "this sentence is not in the abstract",
                "  aligns image-text   representations  ",  # 空白差异应通过
                "",
            ],
            abstract,
        )
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 2)

    def test_downgrade_confidence(self) -> None:
        self.assertEqual(downgrade_confidence("HIGH"), "MEDIUM")
        self.assertEqual(downgrade_confidence("MEDIUM"), "LOW")
        self.assertEqual(downgrade_confidence("LOW"), "LOW")


class TestLLMScorer(unittest.TestCase):
    def test_normal_json(self) -> None:
        scorer = make_scorer([chat_response(json.dumps(GOOD_PAYLOAD))])
        result = scorer.score(PAPER)
        self.assertEqual(result.output.category, "SOD")
        self.assertEqual(result.output.confidence, "HIGH")
        self.assertEqual(result.output.final_score, 7.8)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(len(result.output.matched_evidence), 2)
        self.assertFalse(result.final_score_mismatch)
        self.assertEqual(scorer.calls_made, 1)

    def test_input_excludes_authors_and_comment(self) -> None:
        scorer = make_scorer([chat_response(json.dumps(GOOD_PAYLOAD))])
        scorer.score(PAPER)
        sent = scorer.session.requests[0]["json"]
        user_content = sent["messages"][-1]["content"]
        self.assertNotIn("Wei Zhang", user_content)
        self.assertNotIn("CVPR", user_content)
        self.assertIn("subdirection_enum", user_content)
        self.assertIn("OTHER", user_content)

    def test_prompt_is_system_message(self) -> None:
        scorer = make_scorer([chat_response(json.dumps(GOOD_PAYLOAD))])
        scorer.score(PAPER)
        messages = scorer.session.requests[0]["json"]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], "SYSTEM PROMPT")
        self.assertEqual(messages[1]["role"], "user")

    def test_temperature_is_zero(self) -> None:
        scorer = make_scorer([chat_response(json.dumps(GOOD_PAYLOAD))])
        scorer.score(PAPER)
        self.assertEqual(scorer.session.requests[0]["json"]["temperature"], 0.0)

    def test_json_error_retries_then_fails(self) -> None:
        scorer = make_scorer(
            [
                chat_response("这不是 JSON"),
                chat_response("仍然不是 JSON"),
                chat_response("还是不是 JSON"),
            ]
        )
        with self.assertRaises(LLMOutputError):
            scorer.score(PAPER)
        self.assertEqual(scorer.calls_made, 3)  # 1 + LLM_JSON_RETRIES(2)

    def test_json_error_then_success(self) -> None:
        scorer = make_scorer(
            [chat_response("这不是 JSON"), chat_response(json.dumps(GOOD_PAYLOAD))]
        )
        result = scorer.score(PAPER)
        self.assertEqual(result.attempts, 2)
        # 重试时应追加纠正消息
        retry_messages = scorer.session.requests[1]["json"]["messages"]
        self.assertEqual(retry_messages[-1]["role"], "user")
        self.assertIn("JSON", retry_messages[-1]["content"])

    def test_score_out_of_range_is_clamped(self) -> None:
        payload = {**GOOD_PAYLOAD, "task_score": 15, "cv_score": -3}
        scorer = make_scorer([chat_response(json.dumps(payload))])
        result = scorer.score(PAPER)
        self.assertEqual(result.output.task_score, 10.0)
        self.assertEqual(result.output.cv_score, 0.0)
        self.assertTrue(result.clamped)
        # 0.4*10 + 0.2*0 + 0.2*7 + 0.2*6 = 4.0+0+1.4+1.2 = 6.6
        self.assertEqual(result.output.final_score, 6.6)

    def test_evidence_not_substring_downgrades_confidence(self) -> None:
        payload = {
            **GOOD_PAYLOAD,
            "matched_evidence": ["aligns image-text representations", "完全编造的句子"],
        }
        scorer = make_scorer([chat_response(json.dumps(payload))])
        result = scorer.score(PAPER)
        self.assertEqual(result.evidence_dropped, 1)
        self.assertEqual(len(result.output.matched_evidence), 1)
        self.assertEqual(result.output.confidence, "MEDIUM")

    def test_final_score_mismatch_uses_program_value(self) -> None:
        payload = {**GOOD_PAYLOAD, "final_score": 9.9}
        scorer = make_scorer([chat_response(json.dumps(payload))])
        result = scorer.score(PAPER)
        self.assertTrue(result.final_score_mismatch)
        self.assertEqual(result.output.final_score, 7.8)

    def test_unknown_subdirection_is_validation_error(self) -> None:
        payload = {**GOOD_PAYLOAD, "category": "NOT_A_SUBDIRECTION"}
        scorer = make_scorer(
            [
                chat_response(json.dumps(payload)),
                chat_response(json.dumps(payload)),
                chat_response(json.dumps(payload)),
            ]
        )
        with self.assertRaises(LLMOutputError):
            scorer.score(PAPER)

    def test_unknown_confidence_is_validation_error(self) -> None:
        payload = {**GOOD_PAYLOAD, "confidence": "VERY_HIGH"}
        scorer = make_scorer([chat_response(json.dumps(payload))] * 3)
        with self.assertRaises(LLMOutputError):
            scorer.score(PAPER)

    def test_missing_field_is_validation_error(self) -> None:
        payload = {k: v for k, v in GOOD_PAYLOAD.items() if k != "research_score"}
        scorer = make_scorer([chat_response(json.dumps(payload))] * 3)
        with self.assertRaises(LLMOutputError):
            scorer.score(PAPER)

    def test_http_500_retries_then_fails(self) -> None:
        scorer = make_scorer(
            [FakeResponse(500, text="server error")] * (1 + cfg.LLM_MAX_RETRIES)
        )
        with self.assertRaises(LLMRequestError):
            scorer.score(PAPER)
        self.assertEqual(scorer.calls_made, 1 + cfg.LLM_MAX_RETRIES)

    def test_http_500_then_success(self) -> None:
        scorer = make_scorer(
            [FakeResponse(503, text="busy"), chat_response(json.dumps(GOOD_PAYLOAD))]
        )
        result = scorer.score(PAPER)
        self.assertEqual(result.attempts, 2)

    def test_http_400_does_not_retry(self) -> None:
        scorer = make_scorer([FakeResponse(400, text="bad request")])
        with self.assertRaises(LLMRequestError):
            scorer.score(PAPER)
        self.assertEqual(scorer.calls_made, 1)

    def test_score_reason_truncated(self) -> None:
        payload = {**GOOD_PAYLOAD, "score_reason": "理" * 500}
        scorer = make_scorer([chat_response(json.dumps(payload))])
        result = scorer.score(PAPER)
        self.assertEqual(len(result.output.score_reason), 200)

    def test_token_usage_accumulated(self) -> None:
        scorer = make_scorer(
            [
                chat_response(
                    json.dumps(GOOD_PAYLOAD),
                    {"total_tokens": 120, "prompt_tokens": 100, "completion_tokens": 20},
                ),
                chat_response(
                    json.dumps(GOOD_PAYLOAD),
                    {"total_tokens": 80, "prompt_tokens": 60, "completion_tokens": 20},
                ),
            ]
        )
        scorer.score(PAPER)
        scorer.score(PAPER)
        self.assertEqual(scorer.total_tokens, 200)
        self.assertEqual(scorer.prompt_tokens, 160)
        self.assertEqual(scorer.completion_tokens, 40)

    def test_unavailable_when_env_missing(self) -> None:
        config = cfg.load_config()
        scorer = LLMScorer(
            config,
            session=FakeSession([]),
            env={},
            prompt_text="SYSTEM",
            sleep=lambda _s: None,
        )
        self.assertFalse(scorer.available())
        self.assertIn("LLM_BASE_URL", scorer.unavailable_reason())

    def test_output_model_accepts_string_numbers(self) -> None:
        payload = {**GOOD_PAYLOAD, "task_score": "9"}
        output = LLMOutput.model_validate(payload)
        self.assertEqual(output.task_score, 9.0)


if __name__ == "__main__":
    unittest.main()
