"""Integration tests for the agent-mode path in traffic_engine.

Uses a fake provider plus monkeypatched settings so the tests exercise the
real glue (traffic_engine → Agent → tracker → validator → RunResult) without
touching the network.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

import traffic_engine
from llm_providers import ChatMessage, ChatResponse, LLMProvider, ToolCall
from personas import PERSONAS


class ScriptedProvider(LLMProvider):
    """Returns the queue of responses in order."""

    name = "scripted"
    supports_native_tools = True

    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)
        self.model = "scripted-model"

    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        timeout_seconds: int = 20,
    ) -> ChatResponse:
        if not self.responses:
            # Default terminal response so a runaway loop ends gracefully
            # rather than exploding the test.
            return ChatResponse(
                content="(end of script)",
                finish_reason="stop",
                provider=self.name,
                model=self.model,
            )
        return self.responses.pop(0)


def _tool_call_response(tool: str, args: dict[str, Any]) -> ChatResponse:
    return ChatResponse(
        tool_calls=[ToolCall(id=f"c-{tool}", name=tool, arguments=args)],
        finish_reason="tool_calls",
        provider="scripted",
        model="scripted-model",
        prompt_tokens=20,
        completion_tokens=5,
        total_tokens=25,
    )


def _final_response(text: str) -> ChatResponse:
    return ChatResponse(
        content=text,
        finish_reason="stop",
        provider="scripted",
        model="scripted-model",
        prompt_tokens=30,
        completion_tokens=10,
        total_tokens=40,
    )


@pytest.fixture(autouse=True)
def _offline_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin USE_REAL_LLM off so tests never hit the real HuggingFace API."""
    import tools as tools_mod

    monkeypatch.setattr(tools_mod.settings, "USE_REAL_LLM", False)


@pytest.fixture
def enable_agent_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(traffic_engine.settings, "USE_REAL_AGENT", True)
    monkeypatch.setattr(traffic_engine.settings, "AGENT_MAX_ITERATIONS", 6)
    monkeypatch.setattr(traffic_engine.settings, "AGENT_HTTP_TIMEOUT_SECONDS", 5)


def _inject_provider(monkeypatch: pytest.MonkeyPatch, provider: LLMProvider) -> None:
    monkeypatch.setattr(traffic_engine, "get_provider", lambda *_a, **_kw: provider)


@pytest.mark.asyncio
async def test_agent_mode_produces_runresult_with_metadata(
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = ScriptedProvider(
        [
            _tool_call_response("query_database", {"table": "orders"}),
            _tool_call_response(
                "financial_calculator",
                {"operation": "sum", "values": [1.0, 2.0, 3.0]},
            ),
            _final_response("The total is 6."),
        ]
    )
    _inject_provider(monkeypatch, provider)

    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )

    assert result.agent_mode is True
    assert result.agent_provider == "scripted"
    assert result.agent_terminated_reason == "final_answer"
    assert result.agent_iterations == 3
    # Token accounting rolls up from every provider call in the loop.
    assert result.agent_total_tokens == 90
    assert result.agent_final_answer == "The total is 6."
    assert result.tool_sequence == ["query_database", "financial_calculator"]
    # Trajectory scoring still runs on the tracker's logs — same contract.
    assert result.evaluation.total_tool_calls == 2
    assert result.evaluation.task_completed is True


@pytest.mark.asyncio
async def test_provider_error_falls_back_to_random(
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When get_provider raises, we transparently fall back to random mode."""
    from llm_providers import ProviderError

    def _broken_provider(*_a: Any, **_kw: Any) -> Any:
        raise ProviderError("missing GROQ_API_KEY")

    monkeypatch.setattr(traffic_engine, "get_provider", _broken_provider)

    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )

    # agent_mode stays True because USE_REAL_AGENT is set, but the fallback
    # ran — so terminated_reason reflects the provider error and the tool
    # sequence is whatever random mode produced.
    assert result.agent_mode is True
    assert result.agent_terminated_reason == "provider_error"
    assert len(result.tool_sequence) >= 2  # random mode did its work


@pytest.mark.asyncio
async def test_agent_loop_detection_sets_loop_detected(
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Model keeps calling the same tool forever; tracker threshold trips it.
    responses = [
        _tool_call_response("query_database", {"table": "users"})
        for _ in range(20)
    ]
    provider = ScriptedProvider(responses)
    _inject_provider(monkeypatch, provider)

    # Drop LOOP_THRESHOLD so the test runs quickly.
    monkeypatch.setattr(traffic_engine.settings, "LOOP_THRESHOLD", 2)

    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )

    assert result.loop_detected is True
    assert result.agent_terminated_reason == "loop_detected"


@pytest.mark.asyncio
async def test_random_mode_still_works_when_flag_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old random path is preserved so existing demos keep running."""
    monkeypatch.setattr(traffic_engine.settings, "USE_REAL_AGENT", False)
    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )
    assert result.agent_mode is False
    assert result.agent_provider == ""
    assert result.tool_sequence  # random mode produced tool calls


@pytest.mark.asyncio
async def test_custom_prompt_uses_agent_when_flag_enabled(
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With USE_REAL_AGENT=True, custom_prompt becomes the user turn for the agent."""
    provider = ScriptedProvider([_final_response("Direct answer.")])
    _inject_provider(monkeypatch, provider)

    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        custom_prompt="What is 2+2?",
        persona_key="power_user",
    )
    assert result.agent_mode is True
    assert result.agent_final_answer == "Direct answer."


@pytest.mark.asyncio
async def test_agent_mode_surfaces_cost_on_runresult(
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cost + token estimation must propagate from Agent into RunResult."""
    provider = ScriptedProvider(
        [
            ChatResponse(
                content="done",
                finish_reason="stop",
                prompt_tokens=1_000_000,
                completion_tokens=0,
                total_tokens=1_000_000,
                model="gpt-4o-mini",
                provider="scripted",
            )
        ]
    )
    _inject_provider(monkeypatch, provider)
    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )
    # gpt-4o-mini @ $0.15/M prompt * 1M = $0.15
    assert result.estimated_cost_usd == 0.15
    assert result.agent_total_tokens == 1_000_000
    assert result.tokens_estimated is False


@pytest.mark.asyncio
async def test_random_mode_produces_nonzero_tokens_via_tiktoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Random mode no longer uses random integers for tokens — real tiktoken count."""
    monkeypatch.setattr(traffic_engine.settings, "USE_REAL_AGENT", False)
    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )
    assert result.simulated_token_count > 0
    # Cost falls back to gpt-4o-mini rate for unknown models.
    assert result.estimated_cost_usd >= 0.0
    assert result.tokens_estimated is True


# ── Judge integration ─────────────────────────────────────────────────────


def _judge_response(payload: dict[str, Any]) -> ChatResponse:
    """Build a ChatResponse carrying a judge rubric JSON payload as content."""
    import json as _json

    return ChatResponse(
        content=_json.dumps(payload),
        finish_reason="stop",
        provider="scripted",
        model="scripted-judge-model",
        prompt_tokens=200,
        completion_tokens=60,
        total_tokens=260,
    )


@pytest.mark.asyncio
async def test_judge_is_skipped_by_default(
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When USE_JUDGE is off the judge fields stay zero / empty.

    Force the flag off explicitly — pydantic-settings reads .env at
    import time, so a developer who has USE_JUDGE=True in their local
    .env would otherwise see this test fail for unrelated reasons.
    """
    monkeypatch.setattr("traffic_engine.settings.USE_JUDGE", False)
    provider = ScriptedProvider([_final_response("Direct answer.")])
    _inject_provider(monkeypatch, provider)
    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )
    assert result.judge_overall_score == 0.0
    assert result.judge_parsed is False
    assert result.judge_model == ""
    assert result.judge_error is None


@pytest.mark.asyncio
async def test_judge_score_propagates_to_runresult(
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With USE_JUDGE=True, judge metadata fills the RunResult."""
    monkeypatch.setattr(traffic_engine.settings, "USE_JUDGE", True)

    # Two scripted responses are returned in order: one for the agent
    # (final answer), one for the judge call. The single provider instance
    # is reused for both because _run_judge calls get_provider() again —
    # we point it at the same ScriptedProvider.
    provider = ScriptedProvider(
        [
            _final_response("The total is 6."),
            _judge_response({
                "overall_score": 9,
                "dimensions": {
                    "task_completion": 10,
                    "tool_efficiency": 8,
                    "reasoning_quality": 9,
                    "hallucination_avoidance": 10,
                },
                "reasoning": "Direct answer grounded in tool output.",
            }),
        ]
    )
    _inject_provider(monkeypatch, provider)

    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )

    assert result.judge_parsed is True
    assert result.judge_overall_score == 9.0
    assert result.judge_dimensions["task_completion"] == 10.0
    assert result.judge_dimensions["hallucination_avoidance"] == 10.0
    assert "Direct answer" in result.judge_reasoning
    assert result.judge_model == "scripted-judge-model"
    assert result.judge_cost_usd >= 0.0


@pytest.mark.asyncio
async def test_judge_skipped_when_agent_fails(
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Judge is not run when the agent terminated with provider_error."""
    monkeypatch.setattr(traffic_engine.settings, "USE_JUDGE", True)

    from llm_providers import ProviderError

    def _broken_provider(*_a: Any, **_kw: Any) -> Any:
        raise ProviderError("missing GROQ_API_KEY")

    monkeypatch.setattr(traffic_engine, "get_provider", _broken_provider)

    semaphore = asyncio.Semaphore(1)
    result = await traffic_engine.run_persona(
        persona=PERSONAS["power_user"],
        semaphore=semaphore,
        persona_key="power_user",
    )

    assert result.agent_terminated_reason == "provider_error"
    # Judge never ran: no cost, no model, no error either.
    assert result.judge_parsed is False
    assert result.judge_overall_score == 0.0
    assert result.judge_model == ""
    assert result.judge_error is None
