"""Tests for the LLM-as-judge rubric scorer.

The judge calls one :class:`LLMProvider`, parses the response as JSON, and
returns a structured score. Tests use the same StubProvider pattern as the
Agent tests so we can script exact judge responses and verify parsing,
clamping, error handling, and token accounting.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from judge import (
    JudgeScore,
    RUBRIC_DIMENSIONS,
    _build_user_prompt,
    _clamp,
    _coerce_payload,
    _parse_judge_json,
    judge_run,
)
from llm_providers import ChatMessage, ChatResponse, LLMProvider, ProviderError


# ── Stub provider ──────────────────────────────────────────────────────────


class StubJudgeProvider(LLMProvider):
    """Returns a scripted ChatResponse. Captures the exact messages sent."""

    name = "stub"
    supports_native_tools = True

    def __init__(
        self,
        response: ChatResponse,
        *,
        model: str = "stub-judge-model",
    ) -> None:
        self.scripted = response
        self.model = model
        self.last_messages: list[ChatMessage] | None = None

    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        timeout_seconds: int = 20,
    ) -> ChatResponse:
        self.last_messages = list(messages)
        return self.scripted


class FailingJudgeProvider(LLMProvider):
    name = "failing"
    supports_native_tools = True
    model = "nope"

    async def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        raise ProviderError("judge provider is down")


# ── _build_user_prompt ─────────────────────────────────────────────────────


class TestBuildUserPrompt:
    def test_numbers_tool_sequence(self) -> None:
        out = _build_user_prompt(
            user_prompt="Find the latest invoice",
            tool_sequence=["search_web", "query_database"],
            final_answer="$123.00",
        )
        assert "1. search_web" in out
        assert "2. query_database" in out

    def test_empty_tool_sequence_shows_placeholder(self) -> None:
        out = _build_user_prompt(
            user_prompt="Hi",
            tool_sequence=[],
            final_answer="Hello.",
        )
        assert "(no tools called)" in out

    def test_missing_final_answer_shows_placeholder(self) -> None:
        out = _build_user_prompt(
            user_prompt="Hi",
            tool_sequence=["search_web"],
            final_answer=None,
        )
        assert "(no final answer produced)" in out


# ── _parse_judge_json ──────────────────────────────────────────────────────


class TestParseJudgeJson:
    def test_pure_json(self) -> None:
        payload = {"overall_score": 7, "dimensions": {}, "reasoning": "ok"}
        assert _parse_judge_json(json.dumps(payload)) == payload

    def test_fenced_json(self) -> None:
        text = (
            "Here is my score:\n"
            "```json\n"
            '{"overall_score": 8, "dimensions": {}, "reasoning": "good"}\n'
            "```"
        )
        parsed = _parse_judge_json(text)
        assert parsed is not None
        assert parsed["overall_score"] == 8

    def test_prose_wrapped_json(self) -> None:
        text = (
            "After reviewing the trajectory I conclude: "
            '{"overall_score": 6, "dimensions": {"task_completion": 7}, '
            '"reasoning": "fine but slow"} '
            "That is my final verdict."
        )
        parsed = _parse_judge_json(text)
        assert parsed is not None
        assert parsed["overall_score"] == 6
        assert parsed["dimensions"]["task_completion"] == 7

    def test_empty_string_returns_none(self) -> None:
        assert _parse_judge_json("") is None

    def test_malformed_returns_none(self) -> None:
        assert _parse_judge_json("I refuse to judge this run.") is None


# ── _coerce_payload (clamping + default handling) ─────────────────────────


class TestCoercePayload:
    def test_normal_payload(self) -> None:
        overall, dims, reasoning = _coerce_payload({
            "overall_score": 8,
            "dimensions": {
                "task_completion": 9,
                "tool_efficiency": 7,
                "reasoning_quality": 8,
                "hallucination_avoidance": 10,
            },
            "reasoning": "Clean run.",
        })
        assert overall == 8.0
        assert dims["task_completion"] == 9.0
        assert reasoning == "Clean run."

    def test_clamps_out_of_range_scores(self) -> None:
        overall, dims, _ = _coerce_payload({
            "overall_score": 42,
            "dimensions": {"task_completion": -3},
        })
        assert overall == 10.0
        assert dims["task_completion"] == 0.0

    def test_missing_dimensions_are_zero(self) -> None:
        _, dims, _ = _coerce_payload({"overall_score": 5, "dimensions": {}})
        for key in RUBRIC_DIMENSIONS:
            assert dims[key] == 0.0

    def test_string_scores_are_coerced(self) -> None:
        overall, dims, _ = _coerce_payload({
            "overall_score": "7",
            "dimensions": {"task_completion": "6.5"},
        })
        assert overall == 7.0
        assert dims["task_completion"] == 6.5

    def test_reasoning_truncated_to_500_chars(self) -> None:
        _, _, reasoning = _coerce_payload({
            "overall_score": 5,
            "reasoning": "x" * 1000,
        })
        assert len(reasoning) == 500


class TestClamp:
    def test_clamps_high(self) -> None:
        assert _clamp(15) == 10
    def test_clamps_low(self) -> None:
        assert _clamp(-5) == 0
    def test_in_range_unchanged(self) -> None:
        assert _clamp(7.5) == 7.5


# ── judge_run (end-to-end against stub) ────────────────────────────────────


@pytest.mark.asyncio
class TestJudgeRun:
    async def test_happy_path_returns_parsed_score(self) -> None:
        provider = StubJudgeProvider(
            ChatResponse(
                content=json.dumps({
                    "overall_score": 8,
                    "dimensions": {
                        "task_completion": 9,
                        "tool_efficiency": 8,
                        "reasoning_quality": 7,
                        "hallucination_avoidance": 10,
                    },
                    "reasoning": "Direct, grounded answer.",
                }),
                prompt_tokens=120,
                completion_tokens=40,
                model="llama-3.3-70b-versatile",
                provider="stub",
            ),
        )
        score = await judge_run(
            provider=provider,
            user_prompt="What is 2+2?",
            tool_sequence=["financial_calculator"],
            final_answer="4",
        )
        assert isinstance(score, JudgeScore)
        assert score.parsed is True
        assert score.overall_score == 8.0
        assert score.dimensions["hallucination_avoidance"] == 10.0
        assert score.reasoning == "Direct, grounded answer."
        assert score.prompt_tokens == 120
        assert score.completion_tokens == 40
        assert score.tokens_estimated is False
        assert score.error is None

    async def test_unparseable_response_sets_parsed_false(self) -> None:
        provider = StubJudgeProvider(
            ChatResponse(
                content="I don't know how to judge that, sorry.",
                prompt_tokens=100,
                completion_tokens=10,
            ),
        )
        score = await judge_run(
            provider=provider,
            user_prompt="?",
            tool_sequence=[],
            final_answer=None,
        )
        assert score.parsed is False
        assert score.overall_score == 0.0
        assert score.error is not None
        assert "Could not parse" in score.error
        # Even on parse failure we still count tokens so cost shows up.
        assert score.prompt_tokens == 100

    async def test_provider_error_returns_error_score(self) -> None:
        provider = FailingJudgeProvider()
        score = await judge_run(
            provider=provider,
            user_prompt="Anything",
            tool_sequence=["search_web"],
            final_answer="Here you go",
        )
        assert score.parsed is False
        assert score.overall_score == 0.0
        assert score.error == "judge provider is down"
        assert score.provider == "failing"

    async def test_tokens_estimated_when_usage_absent(self) -> None:
        provider = StubJudgeProvider(
            ChatResponse(
                content=json.dumps({
                    "overall_score": 6,
                    "dimensions": {
                        "task_completion": 6,
                        "tool_efficiency": 6,
                        "reasoning_quality": 6,
                        "hallucination_avoidance": 6,
                    },
                    "reasoning": "Average.",
                }),
                prompt_tokens=0,
                completion_tokens=0,
                model="gpt-4o-mini",
            ),
        )
        score = await judge_run(
            provider=provider,
            user_prompt="Something",
            tool_sequence=["search_web"],
            final_answer="Answer",
        )
        assert score.parsed is True
        assert score.tokens_estimated is True
        # tiktoken should have produced non-zero token counts.
        assert score.prompt_tokens > 0
        assert score.completion_tokens > 0

    async def test_cost_is_rounded_and_non_negative(self) -> None:
        provider = StubJudgeProvider(
            ChatResponse(
                content=json.dumps({"overall_score": 5, "dimensions": {}, "reasoning": "x"}),
                prompt_tokens=1_000,
                completion_tokens=500,
                model="gpt-4o-mini",
            ),
        )
        score = await judge_run(
            provider=provider,
            user_prompt="?",
            tool_sequence=[],
            final_answer="y",
        )
        assert score.estimated_cost_usd >= 0.0
        # 1000 * 0.15 / 1M + 500 * 0.60 / 1M = 0.00015 + 0.0003 = 0.00045
        assert score.estimated_cost_usd == pytest.approx(0.00045, rel=1e-3)

    async def test_sends_judge_system_prompt(self) -> None:
        provider = StubJudgeProvider(
            ChatResponse(
                content=json.dumps({"overall_score": 7, "dimensions": {}, "reasoning": "ok"}),
            ),
        )
        await judge_run(
            provider=provider,
            user_prompt="test",
            tool_sequence=["x"],
            final_answer="y",
        )
        assert provider.last_messages is not None
        assert provider.last_messages[0].role == "system"
        assert "impartial evaluator" in (provider.last_messages[0].content or "")
