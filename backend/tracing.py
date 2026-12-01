"""
Module: tracing.py
Project: AgentOps-ShadowEval

Thin wrapper around OpenTelemetry for per-request, per-persona-run, and
per-tool-call spans.

Setup is idempotent and no-op when ``settings.OTEL_ENABLED`` is False:
callers can unconditionally use ``get_tracer().start_as_current_span(...)``
because the default (uninstrumented) tracer is a cheap no-op, so there is
no overhead when tracing is disabled.
"""

from __future__ import annotations

import logging
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from config import settings

logger = logging.getLogger(__name__)

TRACER_NAME = "shadoweval"

_initialized: bool = False


def setup_tracing(app: Any | None = None) -> bool:
    """
    Install a TracerProvider based on the active settings.

    Returns True when tracing was activated this call, False otherwise.
    Safe to call multiple times — subsequent calls are a no-op.
    """
    global _initialized
    if _initialized:
        return False
    if not settings.OTEL_ENABLED:
        logger.info("OpenTelemetry disabled (OTEL_ENABLED=False)")
        return False

    resource = Resource.create(
        {
            "service.name": settings.OTEL_SERVICE_NAME,
            "service.version": settings.APP_VERSION,
            "deployment.environment": settings.APP_ENV,
        }
    )
    provider = TracerProvider(resource=resource)

    otlp_endpoint = (settings.OTEL_EXPORTER_OTLP_ENDPOINT or "").strip()
    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            exporter = OTLPSpanExporter(endpoint=f"{otlp_endpoint.rstrip('/')}/v1/traces")
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info(f"OTLP span exporter -> {otlp_endpoint}")
        except Exception as e:
            logger.error(f"Failed to configure OTLP exporter: {e}")

    if settings.OTEL_CONSOLE_EXPORT or not otlp_endpoint:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        if not otlp_endpoint:
            logger.info("OTLP endpoint unset — spans will stream to stdout")

    trace.set_tracer_provider(provider)
    _initialized = True

    if app is not None:
        _instrument_fastapi(app)

    logger.info(f"OpenTelemetry started (service={settings.OTEL_SERVICE_NAME})")
    return True


def _instrument_fastapi(app: Any) -> None:
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
        logger.info("FastAPI auto-instrumentation attached")
    except Exception as e:
        logger.warning(f"FastAPI instrumentation failed: {e}")


def get_tracer() -> trace.Tracer:
    """Return the shared tracer. Falls back to the no-op tracer if disabled."""
    return trace.get_tracer(TRACER_NAME)


def shutdown_tracing() -> None:
    """Flush pending spans. Safe to call even when tracing is disabled."""
    global _initialized
    if not _initialized:
        return
    provider = trace.get_tracer_provider()
    shutdown = getattr(provider, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception as e:
            logger.warning(f"Tracer provider shutdown error: {e}")
    _initialized = False
