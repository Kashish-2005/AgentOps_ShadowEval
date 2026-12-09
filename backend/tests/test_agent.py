"""Tests for the Agent loop.

The provider is mocked with a deterministic in-memory stub so tests can
script exact tool-call sequences and assert loop termination.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent import Agent, AgentResult, build_persona_system_prompt
from llm_providers import (
    ChatMessage,
    ChatResponse,
    LLMProvider,
    ProviderError,
    ToolCall,
)
from tool_schemas import TOOL_SCHEMAS, get_tool_schemas
from tools import ToolResult
from tracker import TrajectoryTracker


# ── Stub provider ──────────────────────────────────────────────────────────


class StubProvider(LLMProvider):
    """Returns pre-scripted ChatResponses in order; raises if exhausted."""

    name = "stub"
    supports_native_tools = True

    def __init__(self, scripted: list[ChatResponse]) -> None:
        self.scripted = list(scripted)
        self.calls: list[list[ChatMessage]] = []

    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        timeout_seconds: int = 20,
    ) -> ChatResponse:
        self.calls.append(list(messages))
        if not self.scripted:
            raise AssertionError("StubProvider ran out of scripted responses")
        return self.scripted.pop(0)


class FailingProvider(LLMProvider):
    name = "failing"
    supports_native_tools = True

    async def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        raise ProviderError("simulated outage")


# ── Fixtures ───────────────────────────────────────────────────────────────


async def _fake_tool_ok(payload: dict[str, Any]) -> ToolResult:
    return ToolResult(
        tool_name="query_database",
        output={"rows": [{"id": 1, "name": "Admin"}], "count": 1},
        status="success",
        execution_time_ms=1.0,
    )


async def _fake_tool_err(payload: dict[str, Any]) -> ToolResult:
    return ToolResult(
        tool_name="query_database",
        output={"error": "simulated"},
        status="error",
        execution_time_ms=1.0,
    )


async def _fake_tool_exception(payload: dict[str, Any]) -> ToolResult:
    raise RuntimeError("boom")


@pytest.fixture
def fresh_tracker() -> TrajectoryTracker:
    return TrajectoryTracker(loop_threshold=3, run_id="test-run")


# ── Tool schema tests ──────────────────────────────────────────────────────


class TestToolSchemas:
    def test_all_schemas_have_required_fields(self) -> None:
        for s in TOOL_SCHEMAS:
            assert s["type"] == "function"
            fn = s["function"]
            assert "name" in fn and fn["name"]
            assert "description" in fn and fn["description"]
            params = fn["parameters"]
            assert params["type"] == "object"
            assert "properties" in params
            assert "required" in params

    def test_schemas_match_registered_tools(self) -> None:
        from tools import TOOL_REGISTRY

        schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        assert schema_names == set(TOOL_REGISTRY.keys())

    def test_get_tool_schemas_filters_by_name(self) -> None:
        subset = get_tool_schemas(["query_database"])
        assert len(subset) == 1
        assert subset[0]["function"]["name"] == "query_database"

    def test_get_tool_schemas_ignores_unknown_names(self) -> None:
        subset = get_tool_schemas(["query_database", "does_not_exist"])
        assert len(subset) == 1

    def test_get_tool_schemas_none_returns_all(self) -> None:
        assert len(get_tool_schemas(None)) == len(TOOL_SCHEMAS)


# ── Agent loop tests ───────────────────────────────────────────────────────


class TestAgentLoop:
    @pytest.mark.asyncio
    async def test_direct_answer_terminates_immediately(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        provider = StubProvider(
            [ChatResponse(content="42", finish_reason="stop", provider="stub")]
        )
        agent = Agent(
            provider=provider,
            tools_registry={},
            tracker=fresh_tracker,
            max_iterations=5,
        )
        result = await agent.run(system_prompt="sys", user_prompt="q")
        assert result.content == "42"
        assert result.terminated_reason == "final_answer"
        assert result.iterations == 1
        assert result.tool_sequence == []

    @pytest.mark.asyncio
    async def test_single_tool_call_then_answer(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        provider = StubProvider(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="query_database",
                            arguments={"table": "users"},
                        )
                    ],
                    finish_reason="tool_calls",
                    provider="stub",
                ),
                ChatResponse(
                    content="There is one admin.",
                    finish_reason="stop",
                    provider="stub",
                ),
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={"query_database": _fake_tool_ok},
            tracker=fresh_tracker,
        )
        result = await agent.run("sys", "list admins")
        assert result.terminated_reason == "final_answer"
        assert result.content == "There is one admin."
        assert result.tool_sequence == ["query_database"]
        assert result.iterations == 2
        # The tracker should have recorded the tool call.
        assert len(fresh_tracker.get_logs()) == 1

    @pytest.mark.asyncio
    async def test_max_iterations_cap_fires(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        # Model keeps calling a different tool on every turn, never answering.
        provider = StubProvider(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id=f"c{i}",
                            name="query_database",
                            arguments={"table": "users"},
                        )
                    ],
                    finish_reason="tool_calls",
                    provider="stub",
                )
                for i in range(10)
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={"query_database": _fake_tool_ok},
            tracker=fresh_tracker,
            max_iterations=2,
        )
        result = await agent.run("sys", "loop forever")
        assert result.iterations == 2
        # The max_iterations termination comes before loop_detected because
        # we use a small loop_threshold=3 but only 2 iterations fire.
        assert result.terminated_reason == "max_iterations"

    @pytest.mark.asyncio
    async def test_loop_detected_when_tracker_threshold_hit(self) -> None:
        tracker = TrajectoryTracker(loop_threshold=2, run_id="t")
        provider = StubProvider(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id=f"c{i}",
                            name="query_database",
                            arguments={"table": "users"},
                        )
                    ],
                    finish_reason="tool_calls",
                    provider="stub",
                )
                for i in range(10)
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={"query_database": _fake_tool_ok},
            tracker=tracker,
            max_iterations=10,
        )
        result = await agent.run("sys", "please loop")
        assert result.terminated_reason == "loop_detected"
        # Called 3 times before the tracker raised (threshold=2 means the 3rd
        # call raises, so the tool_sequence has 3 entries).
        assert result.tool_sequence == [
            "query_database",
            "query_database",
            "query_database",
        ]

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_payload(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        provider = StubProvider(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="nonexistent_tool", arguments={}),
                    ],
                    finish_reason="tool_calls",
                    provider="stub",
                ),
                ChatResponse(content="sorry", finish_reason="stop", provider="stub"),
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={},
            tracker=fresh_tracker,
        )
        result = await agent.run("sys", "do something")
        assert result.terminated_reason == "final_answer"
        # The tool message injected into the second turn should be an error.
        second_turn_messages = provider.calls[1]
        tool_msg = [m for m in second_turn_messages if m.role == "tool"][0]
        payload = json.loads(tool_msg.content or "{}")
        assert payload.get("status") == "error"
        assert "Unknown tool" in payload.get("error", "")

    @pytest.mark.asyncio
    async def test_tool_exception_is_wrapped_not_raised(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        provider = StubProvider(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="query_database",
                            arguments={"table": "users"},
                        ),
                    ],
                    finish_reason="tool_calls",
                    provider="stub",
                ),
                ChatResponse(content="ok", finish_reason="stop", provider="stub"),
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={"query_database": _fake_tool_exception},
            tracker=fresh_tracker,
        )
        result = await agent.run("sys", "trigger error")
        # Run should complete, not raise.
        assert result.terminated_reason == "final_answer"
        tool_msg = [m for m in provider.calls[1] if m.role == "tool"][0]
        payload = json.loads(tool_msg.content or "{}")
        assert payload.get("status") == "error"
        assert "boom" in payload.get("error", "")

    @pytest.mark.asyncio
    async def test_provider_error_returns_error_result(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        agent = Agent(
            provider=FailingProvider(),
            tools_registry={},
            tracker=fresh_tracker,
        )
        result = await agent.run("sys", "anything")
        assert result.terminated_reason == "provider_error"
        assert result.error == "simulated outage"
        assert result.content is None

    @pytest.mark.asyncio
    async def test_token_counts_accumulate(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        provider = StubProvider(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="query_database",
                            arguments={"table": "users"},
                        )
                    ],
                    finish_reason="tool_calls",
                    prompt_tokens=50,
                    completion_tokens=10,
                    total_tokens=60,
                    provider="stub",
                ),
                ChatResponse(
                    content="done",
                    finish_reason="stop",
                    prompt_tokens=70,
                    completion_tokens=5,
                    total_tokens=75,
                    provider="stub",
                ),
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={"query_database": _fake_tool_ok},
            tracker=fresh_tracker,
        )
        result = await agent.run("sys", "q")
        assert result.prompt_tokens == 120
        assert result.completion_tokens == 15
        assert result.total_tokens == 135

    @pytest.mark.asyncio
    async def test_no_content_termination(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        provider = StubProvider(
            [ChatResponse(content=None, finish_reason="stop", provider="stub")]
        )
        agent = Agent(
            provider=provider,
            tools_registry={},
            tracker=fresh_tracker,
        )
        result = await agent.run("sys", "q")
        assert result.terminated_reason == "no_content"


class TestAgentCostAccounting:
    @pytest.mark.asyncio
    async def test_cost_uses_provider_reported_tokens(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        provider = StubProvider(
            [
                ChatResponse(
                    content="done",
                    finish_reason="stop",
                    prompt_tokens=1_000_000,
                    completion_tokens=0,
                    total_tokens=1_000_000,
                    model="gpt-4o-mini",
                    provider="stub",
                )
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={},
            tracker=fresh_tracker,
        )
        result = await agent.run("sys", "q")
        # 1M prompt tokens * $0.15/M + 0 completion = $0.15
        assert result.estimated_cost_usd == 0.15
        assert result.tokens_estimated is False
        assert result.prompt_tokens == 1_000_000

    @pytest.mark.asyncio
    async def test_cost_estimates_tokens_when_provider_omits_usage(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        # HuggingFace prompt-based path commonly leaves usage fields at 0.
        provider = StubProvider(
            [
                ChatResponse(
                    content="the answer is 42",
                    finish_reason="stop",
                    model="mistralai/mistral-7b-instruct-v0.3",
                    provider="huggingface",
                )
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={},
            tracker=fresh_tracker,
        )
        result = await agent.run("system prompt", "user question")
        # HF models are modeled as free; cost is still $0 but tokens must
        # now be non-zero and the estimated flag must flip on.
        assert result.estimated_cost_usd == 0.0
        assert result.tokens_estimated is True
        assert result.prompt_tokens > 0
        assert result.completion_tokens > 0

    @pytest.mark.asyncio
    async def test_cost_accumulates_across_iterations(
        self, fresh_tracker: TrajectoryTracker
    ) -> None:
        provider = StubProvider(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="query_database",
                            arguments={"table": "users"},
                        )
                    ],
                    finish_reason="tool_calls",
                    prompt_tokens=500_000,
                    completion_tokens=500_000,
                    total_tokens=1_000_000,
                    model="gpt-4o-mini",
                    provider="stub",
                ),
                ChatResponse(
                    content="done",
                    finish_reason="stop",
                    prompt_tokens=500_000,
                    completion_tokens=500_000,
                    total_tokens=1_000_000,
                    model="gpt-4o-mini",
                    provider="stub",
                ),
            ]
        )
        agent = Agent(
            provider=provider,
            tools_registry={"query_database": _fake_tool_ok},
            tracker=fresh_tracker,
        )
        result = await agent.run("sys", "q")
        # Per iteration: 500k prompt * $0.15/M + 500k completion * $0.60/M
        #              = $0.075 + $0.30 = $0.375
        # Two iterations = $0.75.
        assert result.estimated_cost_usd == 0.75
        assert result.total_tokens == 2_000_000


class TestSystemPrompt:
    def test_build_includes_persona_fields(self) -> None:
        profile = {
            "name": "Skeptical Auditor",
            "behavior": "Verifies every claim",
            "query_style": "formal",
            "expected_tool_calls": 4,
            "risk_tolerance": "low",
        }
        prompt = build_persona_system_prompt(profile)
        assert "Skeptical Auditor" in prompt
        assert "formal" in prompt
        assert "Verifies every claim" in prompt

    def test_build_tolerates_missing_fields(self) -> None:
        prompt = build_persona_system_prompt({})
        # Should still produce a usable prompt.
        assert "User" in prompt
        assert len(prompt) > 50
