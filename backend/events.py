"""
Module: events.py
Project: AgentOps-ShadowEval

In-process event bus for the live trajectory feed. Any component in the
backend can publish an event; every active WebSocket subscriber receives it
on its own bounded queue. Slow or dead subscribers are dropped rather than
blocking producers.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


EventType = Literal[
    "run.started",
    "tool.called",
    "tool.result",
    "run.completed",
    "run.failed",
]


class LiveEvent(BaseModel):
    """Envelope for a live trajectory event."""

    type: EventType
    run_id: str
    persona_key: str | None = None
    persona_display_name: str | None = None
    tool_name: str | None = None
    status: Literal["success", "error"] | None = None
    execution_time_ms: float | None = None
    efficiency_score: int | None = None
    hallucination_risk: str | None = None
    loop_detected: bool | None = None
    latency_ms: float | None = None
    error: str | None = None
    payload_preview: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EventBroadcaster:
    """Fan-out broadcaster with bounded per-subscriber queues."""

    def __init__(self, queue_size: int = 64) -> None:
        self._queue_size = queue_size
        self._subscribers: set[asyncio.Queue[LiveEvent]] = set()
        self._lock = asyncio.Lock()

    async def subscribe(self) -> asyncio.Queue[LiveEvent]:
        q: asyncio.Queue[LiveEvent] = asyncio.Queue(maxsize=self._queue_size)
        async with self._lock:
            self._subscribers.add(q)
        logger.info(f"Live-feed subscriber attached (total={len(self._subscribers)})")
        return q

    async def unsubscribe(self, q: asyncio.Queue[LiveEvent]) -> None:
        async with self._lock:
            self._subscribers.discard(q)
        logger.info(f"Live-feed subscriber detached (total={len(self._subscribers)})")

    async def publish(self, event: LiveEvent) -> None:
        if not self._subscribers:
            return
        dropped: list[asyncio.Queue[LiveEvent]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                dropped.append(q)
        if dropped:
            async with self._lock:
                for q in dropped:
                    self._subscribers.discard(q)
            logger.warning(f"Dropped {len(dropped)} slow live-feed subscriber(s)")

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


# Module-level singleton used by producers and the WebSocket endpoint.
broadcaster = EventBroadcaster()


def _preview(payload: dict[str, Any], limit: int = 120) -> str:
    """Produce a short string preview of a tool payload for the UI."""
    try:
        import json

        s = json.dumps(payload, default=str)
        return s if len(s) <= limit else s[: limit - 1] + "…"
    except Exception:
        return "<unserializable>"


async def emit_run_started(
    run_id: str, persona_key: str, persona_display_name: str
) -> None:
    await broadcaster.publish(
        LiveEvent(
            type="run.started",
            run_id=run_id,
            persona_key=persona_key,
            persona_display_name=persona_display_name,
        )
    )


async def emit_tool_called(
    run_id: str, tool_name: str, payload: dict[str, Any]
) -> None:
    await broadcaster.publish(
        LiveEvent(
            type="tool.called",
            run_id=run_id,
            tool_name=tool_name,
            payload_preview=_preview(payload),
        )
    )


async def emit_tool_result(
    run_id: str,
    tool_name: str,
    status: Literal["success", "error"],
    execution_time_ms: float,
) -> None:
    await broadcaster.publish(
        LiveEvent(
            type="tool.result",
            run_id=run_id,
            tool_name=tool_name,
            status=status,
            execution_time_ms=execution_time_ms,
        )
    )


async def emit_run_completed(
    run_id: str,
    persona_key: str,
    persona_display_name: str,
    efficiency_score: int,
    hallucination_risk: str,
    loop_detected: bool,
    latency_ms: float,
) -> None:
    await broadcaster.publish(
        LiveEvent(
            type="run.completed",
            run_id=run_id,
            persona_key=persona_key,
            persona_display_name=persona_display_name,
            efficiency_score=efficiency_score,
            hallucination_risk=hallucination_risk,
            loop_detected=loop_detected,
            latency_ms=latency_ms,
        )
    )


async def emit_run_failed(
    run_id: str, persona_key: str, persona_display_name: str, error: str
) -> None:
    await broadcaster.publish(
        LiveEvent(
            type="run.failed",
            run_id=run_id,
            persona_key=persona_key,
            persona_display_name=persona_display_name,
            error=error[:200],
        )
    )
