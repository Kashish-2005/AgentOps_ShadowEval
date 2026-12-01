"""
Tests for OpenTelemetry integration.

We install an InMemorySpanExporter and verify that run_persona produces a
nested span tree: one parent per-persona span with one tool child per call.
"""

import asyncio

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from personas import PERSONAS
from traffic_engine import run_persona


@pytest.fixture
def in_memory_tracer(monkeypatch):
    """Install an isolated TracerProvider that captures spans in-memory."""
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    original_provider = trace.get_tracer_provider()
    # trace.set_tracer_provider refuses to override an existing provider, so we
    # patch the module-level default directly to allow test isolation.
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", provider, raising=False)
    monkeypatch.setattr(trace, "_PROXY_TRACER_PROVIDER", provider, raising=False)
    # Fall back to the public setter where allowed.
    try:
        trace.set_tracer_provider(provider)
    except Exception:
        pass

    yield exporter

    # Restore
    try:
        trace.set_tracer_provider(original_provider)
    except Exception:
        pass


@pytest.mark.asyncio
async def test_run_persona_emits_nested_spans(in_memory_tracer, monkeypatch):
    """A run_persona call should create one persona span + >=1 tool children."""
    import config

    monkeypatch.setattr(config.settings, "USE_REAL_LLM", False)

    sem = asyncio.Semaphore(1)
    result = await run_persona(
        PERSONAS["power_user"], sem, persona_key="power_user"
    )
    assert result.run_id

    spans = in_memory_tracer.get_finished_spans()
    assert spans, "no spans captured"

    persona_spans = [s for s in spans if s.name.startswith("persona.")]
    tool_spans = [s for s in spans if s.name.startswith("tool.")]

    assert len(persona_spans) == 1, f"expected 1 persona span, got {len(persona_spans)}"
    assert len(tool_spans) >= 1, "expected at least one tool span"

    persona = persona_spans[0]
    attrs = dict(persona.attributes or {})
    assert attrs.get("shadoweval.persona_key") == "power_user"
    assert attrs.get("shadoweval.run_id") == result.run_id
    assert "shadoweval.efficiency_score" in attrs
    assert "shadoweval.tool_calls" in attrs

    # Every tool span should be a child of the persona span
    persona_sctx = persona.get_span_context()
    for t in tool_spans:
        assert t.parent is not None, f"tool span {t.name} has no parent"
        assert t.parent.span_id == persona_sctx.span_id, (
            f"tool span {t.name} parent != persona span"
        )
        tattrs = dict(t.attributes or {})
        assert tattrs.get("shadoweval.run_id") == result.run_id
        assert tattrs.get("shadoweval.status") in {"success", "error"}


def test_get_tracer_returns_usable_tracer_without_setup():
    """Without setup_tracing(), get_tracer() still returns a working no-op."""
    from tracing import get_tracer

    tracer = get_tracer()
    with tracer.start_as_current_span("noop.test") as span:
        span.set_attribute("key", "value")
    # Must not raise
