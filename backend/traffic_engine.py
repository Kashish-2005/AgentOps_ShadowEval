"""
Module: traffic_engine.py
Project: AgentOps-ShadowEval

This module serves as the execution engine for the ShadowEval simulation.
It orchestrates persona-based agent runs, manages concurrency via semaphores,
simulates tool-use trajectories, and triggers the evaluation pipeline.
"""

import asyncio
import logging
import random
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field

from config import settings
from personas import PersonaProfile
from tools import TOOL_REGISTRY
from tracker import TrajectoryTracker, tracked_tool_call, InfiniteLoopError
from validator import evaluate, EvaluationReport
from events import (
    emit_run_started,
    emit_run_completed,
    emit_run_failed,
)
from tracing import get_tracer

logger = logging.getLogger(__name__)


class RunResult(BaseModel):
    """
    The final output of a single persona simulation run.
    """
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    persona_name: str
    persona_display_name: str = ""
    latency_ms: float
    simulated_token_count: int
    loop_detected: bool
    tool_sequence: list[str] = []
    evaluation: EvaluationReport


async def run_persona(
    persona: PersonaProfile,
    semaphore: asyncio.Semaphore,
    custom_prompt: str | None = None,
    persona_key: str | None = None,
) -> RunResult:
    """
    Simulates a single agent interaction loop for a specific persona.

    Args:
        persona: The behavioral profile to simulate.
        semaphore: A concurrency primitive to limit simultaneous runs.
        custom_prompt: If provided, forces a real query_llm call using this
            exact prompt instead of random tool selection.
        persona_key: The canonical key identifier for the persona (e.g.
            "power_user"). Falls back to the display name if missing so
            legacy callers keep working.

    Returns:
        RunResult: The structured results of the simulation.
    """
    async with semaphore:
        logger.info(f"Starting run for persona: {persona['name']}")
        start_time = time.perf_counter()

        run_id = str(uuid.uuid4())
        resolved_persona_key = persona_key or persona["name"]
        tracker = TrajectoryTracker(
            loop_threshold=settings.LOOP_THRESHOLD,
            run_id=run_id,
        )
        loop_detected = False
        tool_sequence: list[str] = []

        tracer = get_tracer()
        with tracer.start_as_current_span(
            f"persona.{resolved_persona_key}",
            attributes={
                "shadoweval.run_id": run_id,
                "shadoweval.persona_key": resolved_persona_key,
                "shadoweval.persona_display_name": persona["name"],
                "shadoweval.custom_prompt": bool(custom_prompt),
            },
        ) as span:
            await emit_run_started(run_id, resolved_persona_key, persona["name"])

            try:
                if custom_prompt:
                    tool_name = "query_llm"
                    tool_sequence.append(tool_name)
                    tool_fn = TOOL_REGISTRY[tool_name]
                    payload: dict[str, Any] = {"prompt": custom_prompt, "max_length": 150}
                    await tracked_tool_call(
                        tracker, tool_fn, payload, tool_name_hint=tool_name
                    )
                else:
                    num_calls = max(2, min(5, persona["expected_tool_calls"]))

                    for _ in range(num_calls):
                        tool_name = random.choice(list(TOOL_REGISTRY.keys()))
                        tool_sequence.append(tool_name)
                        tool_fn = TOOL_REGISTRY[tool_name]

                        is_malformed = (
                            persona["name"] == "Adversarial Tester"
                            and random.random() < 0.3
                        )

                        payload = {}
                        if tool_name == "query_database":
                            if not is_malformed:
                                payload = {"table": random.choice(["users", "orders"]), "filter": "id > 0"}
                        elif tool_name == "financial_calculator":
                            if not is_malformed:
                                payload = {
                                    "operation": random.choice(["sum", "avg"]),
                                    "values": [random.uniform(10, 100) for _ in range(3)],
                                }
                        elif tool_name == "query_llm":
                            if not is_malformed:
                                payload = {"prompt": f"Analyze this scenario for {persona['name']}", "max_length": 100}

                        await tracked_tool_call(
                            tracker, tool_fn, payload, tool_name_hint=tool_name
                        )

            except InfiniteLoopError as e:
                logger.warning(f"Loop detected for {persona['name']}: {e}")
                loop_detected = True
                span.set_attribute("shadoweval.loop_detected", True)
            except Exception as e:
                logger.error(f"Unexpected error during tool execution for {persona['name']}: {e}")
                span.record_exception(e)
                try:
                    await emit_run_failed(
                        run_id, resolved_persona_key, persona["name"], str(e)
                    )
                except Exception:
                    pass

            total_latency_ms = (time.perf_counter() - start_time) * 1000

            eval_report = evaluate(
                tracker=tracker,
                persona_name=resolved_persona_key,
                latency_ms=total_latency_ms,
                loop_detected=loop_detected,
            )

            token_base = 1000 if "verbose" in persona["query_style"] else 200
            simulated_tokens = token_base + random.randint(50, 500)

            logger.info(f"Completed run for persona: {persona['name']}")

            risk_value = (
                eval_report.hallucination_risk.value
                if hasattr(eval_report.hallucination_risk, "value")
                else str(eval_report.hallucination_risk)
            )

            span.set_attribute("shadoweval.efficiency_score", eval_report.efficiency_score)
            span.set_attribute("shadoweval.hallucination_risk", risk_value)
            span.set_attribute("shadoweval.tool_calls", len(tool_sequence))
            span.set_attribute("shadoweval.latency_ms", total_latency_ms)
            span.set_attribute("shadoweval.task_completed", eval_report.task_completed)

            await emit_run_completed(
                run_id=run_id,
                persona_key=resolved_persona_key,
                persona_display_name=persona["name"],
                efficiency_score=eval_report.efficiency_score,
                hallucination_risk=risk_value,
                loop_detected=loop_detected,
                latency_ms=total_latency_ms,
            )

            return RunResult(
                run_id=run_id,
                persona_name=resolved_persona_key,
                persona_display_name=persona["name"],
                latency_ms=total_latency_ms,
                simulated_token_count=simulated_tokens,
                loop_detected=loop_detected,
                tool_sequence=tool_sequence,
                evaluation=eval_report,
            )


async def run_all_personas(
    personas: dict[str, PersonaProfile],
    concurrency_limit: int = 3,
) -> list[RunResult]:
    """
    Orchestrates the parallel execution of multiple persona simulations.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span(
        "batch.run_all_personas",
        attributes={
            "shadoweval.batch_size": len(personas),
            "shadoweval.concurrency_limit": concurrency_limit,
            "shadoweval.persona_keys": ",".join(personas.keys()),
        },
    ):
        semaphore = asyncio.Semaphore(concurrency_limit)
        tasks = [
            run_persona(persona, semaphore, persona_key=key)
            for key, persona in personas.items()
        ]
        results = await asyncio.gather(*tasks)
        return list(results)