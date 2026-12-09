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

from agent import Agent, AgentResult, build_persona_system_prompt
from config import settings
from judge import JudgeScore, judge_run
from llm_providers import ProviderError, get_provider
from personas import PersonaProfile
from token_metering import count_tokens, estimate_cost_usd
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
    # Populated only when USE_REAL_AGENT=True. Zero/empty in random mode so
    # the frontend can show "agent mode" vs "simulated" at a glance without
    # branching on a separate flag.
    agent_mode: bool = False
    agent_provider: str = ""
    agent_model: str = ""
    agent_iterations: int = 0
    agent_terminated_reason: str = ""
    agent_prompt_tokens: int = 0
    agent_completion_tokens: int = 0
    agent_total_tokens: int = 0
    agent_final_answer: str | None = None
    # Real USD cost of this run. Non-zero whenever we have provider usage
    # OR a tiktoken fallback — in random mode this is a tiktoken-derived
    # estimate of the mock tool payloads routed through the pricing table.
    estimated_cost_usd: float = 0.0
    tokens_estimated: bool = False
    # LLM-as-judge rubric score. Populated only when USE_JUDGE=True and a
    # judgeable trajectory (agent mode) ran. judge_parsed=False marks runs
    # where the judge was invoked but its response could not be parsed —
    # distinguishable in the UI from runs that were never judged.
    judge_overall_score: float = 0.0
    judge_dimensions: dict[str, float] = Field(default_factory=dict)
    judge_reasoning: str = ""
    judge_model: str = ""
    judge_latency_ms: int = 0
    judge_cost_usd: float = 0.0
    judge_parsed: bool = False
    judge_error: str | None = None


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

            agent_result: AgentResult | None = None
            use_agent = settings.USE_REAL_AGENT

            try:
                if use_agent:
                    agent_result = await _run_agent_mode(
                        tracker=tracker,
                        persona=persona,
                        tool_sequence=tool_sequence,
                        custom_prompt=custom_prompt,
                    )
                    span.set_attribute("shadoweval.mode", "agent")
                    span.set_attribute(
                        "shadoweval.agent_provider", agent_result.provider
                    )
                    span.set_attribute("shadoweval.agent_model", agent_result.model)
                    span.set_attribute(
                        "shadoweval.agent_iterations", agent_result.iterations
                    )
                    span.set_attribute(
                        "shadoweval.agent_terminated_reason",
                        agent_result.terminated_reason,
                    )
                    if agent_result.terminated_reason == "loop_detected":
                        loop_detected = True
                elif custom_prompt:
                    await _run_single_llm_call(
                        tracker=tracker,
                        tool_sequence=tool_sequence,
                        prompt=custom_prompt,
                    )
                    span.set_attribute("shadoweval.mode", "custom_prompt")
                else:
                    await _run_random_mode(
                        tracker=tracker,
                        persona=persona,
                        tool_sequence=tool_sequence,
                    )
                    span.set_attribute("shadoweval.mode", "random")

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

            # Judge runs after evaluate() so timing/latency the user sees
            # reflects the agent itself; the judge's own cost+tokens are
            # tracked separately on the RunResult so dashboards can split
            # "work done by the agent" from "cost of grading it".
            judge_score: JudgeScore | None = None
            if (
                settings.USE_JUDGE
                and agent_result is not None
                and agent_result.terminated_reason != "provider_error"
            ):
                judge_user_prompt = custom_prompt or _default_user_prompt_for(persona)
                judge_score = await _run_judge(
                    user_prompt=judge_user_prompt,
                    tool_sequence=tool_sequence,
                    final_answer=agent_result.content,
                )
                span.set_attribute(
                    "shadoweval.judge_overall_score",
                    judge_score.overall_score,
                )
                span.set_attribute("shadoweval.judge_parsed", judge_score.parsed)
                span.set_attribute(
                    "shadoweval.judge_model", judge_score.model or ""
                )
                span.set_attribute(
                    "shadoweval.judge_cost_usd", judge_score.estimated_cost_usd
                )
                # Per-dimension scores as separate attributes so Jaeger can
                # filter runs by e.g. "hallucination_avoidance < 5".
                for dim_name, dim_score in judge_score.dimensions.items():
                    span.set_attribute(
                        f"shadoweval.judge_dim.{dim_name}", dim_score
                    )

            # Token accounting. When the agent ran, we trust its numbers
            # (real provider usage OR a tiktoken fallback). When random
            # mode ran, we score the mock tool payloads with tiktoken against
            # the fallback model so the dashboard still shows a believable
            # cost for the simulator rather than a random integer.
            if agent_result is not None:
                simulated_tokens = agent_result.total_tokens or 0
                run_cost_usd = agent_result.estimated_cost_usd
                tokens_were_estimated = agent_result.tokens_estimated
            else:
                simulated_tokens = _estimate_random_mode_tokens(tracker)
                # In random mode we don't have a model name, so cost is
                # computed against the fallback rate. It's still a real
                # number tied to actual tool-payload size, not noise.
                run_cost_usd = estimate_cost_usd(
                    simulated_tokens, 0, model=""
                )
                tokens_were_estimated = True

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
            span.set_attribute("shadoweval.total_tokens", simulated_tokens)
            span.set_attribute("shadoweval.estimated_cost_usd", run_cost_usd)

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
                agent_mode=bool(agent_result),
                agent_provider=agent_result.provider if agent_result else "",
                agent_model=agent_result.model if agent_result else "",
                agent_iterations=agent_result.iterations if agent_result else 0,
                agent_terminated_reason=(
                    agent_result.terminated_reason if agent_result else ""
                ),
                agent_prompt_tokens=(
                    agent_result.prompt_tokens if agent_result else 0
                ),
                agent_completion_tokens=(
                    agent_result.completion_tokens if agent_result else 0
                ),
                agent_total_tokens=(
                    agent_result.total_tokens if agent_result else 0
                ),
                agent_final_answer=agent_result.content if agent_result else None,
                estimated_cost_usd=round(run_cost_usd, 6),
                tokens_estimated=tokens_were_estimated,
                judge_overall_score=(
                    judge_score.overall_score if judge_score else 0.0
                ),
                judge_dimensions=(
                    judge_score.dimensions if judge_score else {}
                ),
                judge_reasoning=(
                    judge_score.reasoning if judge_score else ""
                ),
                judge_model=judge_score.model if judge_score else "",
                judge_latency_ms=(
                    judge_score.latency_ms if judge_score else 0
                ),
                judge_cost_usd=(
                    judge_score.estimated_cost_usd if judge_score else 0.0
                ),
                judge_parsed=(
                    judge_score.parsed if judge_score else False
                ),
                judge_error=judge_score.error if judge_score else None,
            )


def _estimate_random_mode_tokens(tracker: TrajectoryTracker) -> int:
    """Rough token count for a random-mode run.

    Tokenizes every tool invocation's input payload against the fallback
    model so the dashboard's "total tokens" stat moves with real work rather
    than a random integer. Kept loose on purpose — the real agent path is
    the authoritative source; random mode is a simulator.
    """
    total = 0
    for log in tracker.get_logs():
        try:
            import json

            payload_text = json.dumps(log.input_payload, default=str)
        except (TypeError, ValueError):
            payload_text = str(log.input_payload)
        total += count_tokens(payload_text) + count_tokens(log.tool_name)
    # Add a small baseline so a zero-call run doesn't report 0 everywhere.
    return total + 20


async def _run_random_mode(
    tracker: TrajectoryTracker,
    persona: PersonaProfile,
    tool_sequence: list[str],
) -> None:
    """Original random-tool selection — kept as a no-provider fallback."""
    num_calls = max(2, min(5, persona["expected_tool_calls"]))

    for _ in range(num_calls):
        tool_name = random.choice(list(TOOL_REGISTRY.keys()))
        tool_sequence.append(tool_name)
        tool_fn = TOOL_REGISTRY[tool_name]

        is_malformed = (
            persona["name"] == "Adversarial Tester" and random.random() < 0.3
        )

        payload: dict[str, Any] = {}
        if tool_name == "query_database":
            if not is_malformed:
                payload = {
                    "table": random.choice(["users", "orders"]),
                    "filter": "id > 0",
                }
        elif tool_name == "financial_calculator":
            if not is_malformed:
                payload = {
                    "operation": random.choice(["sum", "avg"]),
                    "values": [random.uniform(10, 100) for _ in range(3)],
                }
        elif tool_name == "query_llm":
            if not is_malformed:
                payload = {
                    "prompt": f"Analyze this scenario for {persona['name']}",
                    "max_length": 100,
                }

        await tracked_tool_call(
            tracker, tool_fn, payload, tool_name_hint=tool_name
        )


async def _run_single_llm_call(
    tracker: TrajectoryTracker,
    tool_sequence: list[str],
    prompt: str,
) -> None:
    """Single query_llm call with the user's exact prompt (custom endpoint)."""
    tool_sequence.append("query_llm")
    await tracked_tool_call(
        tracker,
        TOOL_REGISTRY["query_llm"],
        {"prompt": prompt, "max_length": 150},
        tool_name_hint="query_llm",
    )


def _default_user_prompt_for(persona: PersonaProfile) -> str:
    """Compose a representative user turn for a persona when none is given.

    Kept intentionally short — the system prompt already carries the persona
    behavioral signal; this is just a seed that triggers tool use.
    """
    style = persona.get("query_style", "")
    name = persona.get("name", "user")
    return (
        f"As a {name} ({style}), ask the assistant to pull some data from the "
        "`orders` table, run a basic financial calculation on the results, "
        "and give a short summary."
    )


async def _run_agent_mode(
    tracker: TrajectoryTracker,
    persona: PersonaProfile,
    tool_sequence: list[str],
    custom_prompt: str | None,
) -> AgentResult:
    """Run the real LLM agent loop. Falls back to random mode on ProviderError.

    The fallback keeps the demo resilient when the provider API key is
    missing or the upstream is down: the run still completes, just without
    the LLM-driven trajectory.
    """
    try:
        provider = get_provider()
    except ProviderError as e:
        logger.warning(
            f"Agent provider unavailable ({e}); falling back to random mode"
        )
        await _run_random_mode(tracker, persona, tool_sequence)
        return AgentResult(
            terminated_reason="provider_error",
            error=str(e),
            tool_sequence=list(tool_sequence),
        )

    agent = Agent(
        provider=provider,
        tools_registry=TOOL_REGISTRY,
        tracker=tracker,
        max_iterations=settings.AGENT_MAX_ITERATIONS,
        timeout_seconds=settings.AGENT_HTTP_TIMEOUT_SECONDS,
    )

    system_prompt = build_persona_system_prompt(dict(persona))
    user_prompt = custom_prompt or _default_user_prompt_for(persona)

    result = await agent.run(system_prompt=system_prompt, user_prompt=user_prompt)
    tool_sequence.extend(result.tool_sequence)
    return result


async def _run_judge(
    user_prompt: str,
    tool_sequence: list[str],
    final_answer: str | None,
) -> JudgeScore:
    """Score the trajectory with the configured provider.

    Reuses the same provider the agent would use (via ``get_provider``) so
    the judge runs on the same free-tier credentials. A provider-level
    failure returns a :class:`JudgeScore` with ``parsed=False`` + the
    reason on ``error`` — no exception escapes, because a broken judge
    must not take out the surrounding run.
    """
    try:
        provider = get_provider()
    except ProviderError as e:
        logger.warning(f"Judge provider unavailable ({e}); skipping judge")
        return JudgeScore(parsed=False, error=str(e))

    return await judge_run(
        provider=provider,
        user_prompt=user_prompt,
        tool_sequence=tool_sequence,
        final_answer=final_answer,
        max_tokens=settings.JUDGE_MAX_TOKENS,
        timeout_seconds=settings.JUDGE_HTTP_TIMEOUT_SECONDS,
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