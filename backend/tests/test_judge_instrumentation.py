"""Tests for judge Prometheus metrics and OTel span attributes.

The judge histogram should only be observed when parsing succeeds, so it
is not polluted by zeros from failed parses. The outcome counter should
differentiate parsed from unparseable attempts. Span attributes should
carry the per-dimension rubric scores so Jaeger can filter.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

import api
import traffic_engine
from llm_providers import ChatMessage, ChatResponse, LLMProvider, ToolCall
from personas import PERSONAS
from traffic_engine import RunResult
from validator import EvaluationReport


# ── Stubs & helpers ───────────────────────────────────────────────────────


class _ScriptedProvider(LLMProvider):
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
            return ChatResponse(
                content="(end)", provider=self.name, model=self.model
            )
        return self.responses.pop(0)


def _final_response(text: str) -> ChatResponse:
    return ChatResponse(
        content=text,
        prompt_tokens=20,
        completion_tokens=5,
        total_tokens=25,
        model="scripted-model",
        provider="scripted",
    )


def _judge_rubric_response(payload: dict[str, Any]) -> ChatResponse:
    return ChatResponse(
        content=json.dumps(payload),
        prompt_tokens=200,
        completion_tokens=60,
        total_tokens=260,
        model="scripted-judge",
        provider="scripted",
    )


@pytest.fixture(autouse=True)
def _offline_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    import tools as tools_mod

    monkeypatch.setattr(tools_mod.settings, "USE_REAL_LLM", False)


@pytest.fixture
def enable_agent_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(traffic_engine.settings, "USE_REAL_AGENT", True)
    monkeypatch.setattr(traffic_engine.settings, "AGENT_MAX_ITERATIONS", 6)


def _inject_provider(
    monkeypatch: pytest.MonkeyPatch, provider: LLMProvider
) -> None:
    monkeypatch.setattr(traffic_engine, "get_provider", lambda *a, **kw: provider)


def _counter_value(counter: Any, **labels: str) -> float:
    """Read one labeled counter sample's value (0.0 if absent)."""
    try:
        return counter.labels(**labels)._value.get()
    except Exception:
        return 0.0


def _histogram_sum(histogram: Any, **labels: str) -> float:
    try:
        return histogram.labels(**labels)._sum.get()
    except Exception:
        return 0.0


# ── Metrics on _update_metrics ────────────────────────────────────────────


class TestJudgeMetrics:
    def _make_result(
        self,
        *,
        parsed: bool,
        score: float = 0.0,
        error: str | None = None,
        judge_model: str = "scripted-judge",
    ) -> RunResult:
        return RunResult(
            persona_name="power_user",
            persona_display_name="Power User",
            latency_ms=42.0,
            simulated_token_count=100,
            loop_detected=False,
            tool_sequence=["query_database"],
            evaluation=EvaluationReport(
                task_completed=True,
                efficiency_score=7,
                loop_detected=False,
                hallucination_risk="low",
                total_tool_calls=1,
                success_rate=1.0,
                persona_name="power_user",
                latency_ms=42.0,
                notes=["ok"],
                risk_factors=[],
            ),
            agent_mode=True,
            agent_provider="scripted",
            agent_model="scripted-model",
            agent_prompt_tokens=20,
            agent_completion_tokens=5,
            agent_total_tokens=25,
            estimated_cost_usd=0.0,
            judge_overall_score=score,
            judge_dimensions={"task_completion": score},
            judge_model=judge_model,
            judge_parsed=parsed,
            judge_error=error,
        )

    def test_parsed_judge_increments_parsed_counter_and_observes_score(
        self,
    ) -> None:
        result = self._make_result(parsed=True, score=9.0)
        before_sum = _histogram_sum(
            api.judge_score,
            persona_name="power_user",
            judge_model="scripted-judge",
        )
        before_parsed = _counter_value(
            api.judge_outcome_total,
            judge_model="scripted-judge",
            outcome="parsed",
        )

        api._update_metrics(result)

        after_sum = _histogram_sum(
            api.judge_score,
            persona_name="power_user",
            judge_model="scripted-judge",
        )
        after_parsed = _counter_value(
            api.judge_outcome_total,
            judge_model="scripted-judge",
            outcome="parsed",
        )
        # The histogram must have absorbed exactly 9.0 more on the sum
        # (prom _sum tracks cumulative observations).
        assert pytest.approx(after_sum - before_sum, rel=1e-3) == 9.0
        assert after_parsed - before_parsed == 1

    def test_unparseable_judge_only_increments_outcome_counter(self) -> None:
        result = self._make_result(
            parsed=False, score=0.0, error="could not parse"
        )
        before_unparse = _counter_value(
            api.judge_outcome_total,
            judge_model="scripted-judge",
            outcome="unparseable",
        )
        before_sum = _histogram_sum(
            api.judge_score,
            persona_name="power_user",
            judge_model="scripted-judge",
        )

        api._update_metrics(result)

        after_unparse = _counter_value(
            api.judge_outcome_total,
            judge_model="scripted-judge",
            outcome="unparseable",
        )
        after_sum = _histogram_sum(
            api.judge_score,
            persona_name="power_user",
            judge_model="scripted-judge",
        )
        assert after_unparse - before_unparse == 1
        # Histogram must NOT be observed — otherwise failed parses skew
        # the per-persona distribution toward zero.
        assert after_sum == before_sum

    def test_judge_skipped_increments_nothing(self) -> None:
        """No error + not parsed = never invoked. Both metrics stay flat."""
        result = self._make_result(
            parsed=False, score=0.0, error=None, judge_model=""
        )
        before_parsed = _counter_value(
            api.judge_outcome_total, judge_model="none", outcome="parsed"
        )
        before_unparse = _counter_value(
            api.judge_outcome_total, judge_model="none", outcome="unparseable"
        )

        api._update_metrics(result)

        assert _counter_value(
            api.judge_outcome_total, judge_model="none", outcome="parsed"
        ) == before_parsed
        assert _counter_value(
            api.judge_outcome_total, judge_model="none", outcome="unparseable"
        ) == before_unparse


# ── Span attributes ───────────────────────────────────────────────────────


@pytest.fixture
def in_memory_tracer(monkeypatch: pytest.MonkeyPatch):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", provider, raising=False)
    monkeypatch.setattr(trace, "_PROXY_TRACER_PROVIDER", provider, raising=False)
    try:
        trace.set_tracer_provider(provider)
    except Exception:
        pass
    yield exporter


@pytest.mark.asyncio
async def test_persona_span_carries_judge_attributes(
    in_memory_tracer,
    enable_agent_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(traffic_engine.settings, "USE_JUDGE", True)
    provider = _ScriptedProvider(
        [
            _final_response("The total is 6."),
            _judge_rubric_response({
                "overall_score": 9,
                "dimensions": {
                    "task_completion": 10,
                    "tool_efficiency": 8,
                    "reasoning_quality": 9,
                    "hallucination_avoidance": 10,
                },
                "reasoning": "Clean run.",
            }),
        ]
    )
    _inject_provider(monkeypatch, provider)

    sem = asyncio.Semaphore(1)
    await traffic_engine.run_persona(
        PERSONAS["power_user"], sem, persona_key="power_user"
    )

    spans = in_memory_tracer.get_finished_spans()
    persona_spans = [s for s in spans if s.name.startswith("persona.")]
    assert persona_spans, "expected a persona span"
    attrs = dict(persona_spans[0].attributes or {})

    assert attrs.get("shadoweval.judge_parsed") is True
    assert attrs.get("shadoweval.judge_overall_score") == 9.0
    assert attrs.get("shadoweval.judge_model") == "scripted-judge"
    # Per-dimension attributes are prefixed so Jaeger can filter.
    assert attrs.get("shadoweval.judge_dim.task_completion") == 10.0
    assert attrs.get("shadoweval.judge_dim.hallucination_avoidance") == 10.0
