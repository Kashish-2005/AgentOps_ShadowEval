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
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from agent import Agent, AgentResult, build_persona_system_prompt
from benchmarks import (
    BenchmarkSample,
    exact_match,
    f1_score,
    load_benchmark,
)
from config import settings
from judge import JudgeScore, judge_run
from llm_providers import ModelSpec, ProviderError, build_provider, get_provider
from personas import PersonaProfile
from token_metering import count_tokens, estimate_cost_usd
from tools import (
    TOOL_REGISTRY,
    reset_wiki_context,
    set_wiki_context,
)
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


# ── Dataset-driven benchmark runner ────────────────────────────────────────


BENCHMARK_SYSTEM_PROMPT = (
    "You are a research assistant answering a multi-hop factual question. "
    "Use the search_wiki tool to look up each entity mentioned in the "
    "question. You may call search_wiki multiple times for different "
    "entities. Once you have enough facts, give a concise answer in one "
    "short sentence. Do not ask for clarification; answer directly from "
    "the retrieved paragraphs. If a question's premise is false, say so."
)


class DatasetSampleResult(BaseModel):
    """Outcome of one (sample x model) run inside a benchmark pass."""

    sample_id: str
    question: str
    ground_truth_answer: str
    predicted_answer: str | None = None
    answer_f1: float = 0.0
    answer_exact_match: bool = False
    latency_ms: float = 0.0
    tool_sequence: list[str] = Field(default_factory=list)
    agent_terminated_reason: str = ""
    agent_iterations: int = 0
    agent_total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    tokens_estimated: bool = False
    judge_overall_score: float = 0.0
    judge_dimensions: dict[str, float] = Field(default_factory=dict)
    judge_reasoning: str = ""
    judge_model: str = ""
    judge_cost_usd: float = 0.0
    judge_parsed: bool = False
    judge_error: str | None = None
    model_display: str = ""
    model: str = ""
    provider: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


async def run_benchmark_sample(
    sample: BenchmarkSample,
    model_spec: ModelSpec,
    *,
    max_iterations: int | None = None,
) -> DatasetSampleResult:
    """Run one benchmark sample against one model and score it.

    Builds the provider on demand (so the caller can swap models per
    sample), installs the sample's supporting paragraphs into the tool
    context, and reuses the existing Agent + judge pipeline. Grades the
    model's final answer with F1 / exact-match against the ground truth.
    """
    tracer = get_tracer()
    start = time.perf_counter()
    paragraph_lookup = {p.title: p.text for p in sample.context}
    wiki_token = set_wiki_context(paragraph_lookup)

    tool_sequence: list[str] = []
    final_content: str | None = None
    terminated_reason = ""
    iterations = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cost_usd = 0.0
    tokens_estimated = False

    tracker = TrajectoryTracker(
        loop_threshold=settings.LOOP_THRESHOLD,
        run_id=f"bench-{sample.id}-{model_spec.resolved_display()}",
    )

    with tracer.start_as_current_span(
        f"benchmark.sample.{sample.id}",
        attributes={
            "shadoweval.sample_id": sample.id,
            "shadoweval.benchmark_type": sample.type,
            "shadoweval.model_display": model_spec.resolved_display(),
            "shadoweval.model": model_spec.model,
            "shadoweval.provider": model_spec.provider,
        },
    ) as span:
        try:
            try:
                provider = build_provider(model_spec)
            except ProviderError as e:
                # Can't build the provider at all — return a skipped row so
                # the leaderboard shows the model but with zeros, rather
                # than blowing up the whole benchmark pass. The outer
                # ``finally`` handles the wiki_token cleanup.
                return DatasetSampleResult(
                    sample_id=sample.id,
                    question=sample.question,
                    ground_truth_answer=sample.answer,
                    predicted_answer=None,
                    agent_terminated_reason="provider_error",
                    judge_error=str(e),
                    model_display=model_spec.resolved_display(),
                    model=model_spec.model,
                    provider=model_spec.provider,
                )

            agent = Agent(
                provider=provider,
                tools_registry=TOOL_REGISTRY,
                tracker=tracker,
                max_iterations=max_iterations or settings.AGENT_MAX_ITERATIONS,
                timeout_seconds=settings.AGENT_HTTP_TIMEOUT_SECONDS,
            )

            agent_result = await agent.run(
                system_prompt=BENCHMARK_SYSTEM_PROMPT,
                user_prompt=sample.question,
            )

            tool_sequence = list(agent_result.tool_sequence)
            final_content = agent_result.content
            terminated_reason = agent_result.terminated_reason
            iterations = agent_result.iterations
            prompt_tokens = agent_result.prompt_tokens
            completion_tokens = agent_result.completion_tokens
            total_tokens = agent_result.total_tokens
            cost_usd = agent_result.estimated_cost_usd
            tokens_estimated = agent_result.tokens_estimated

            # Judge: only invoke if we have a final answer to grade and the
            # feature is on. A provider_error above means the agent never
            # produced an answer — grading would be nonsense.
            judge_score: JudgeScore | None = None
            if (
                settings.USE_JUDGE
                and agent_result.terminated_reason != "provider_error"
            ):
                judge_score = await _run_judge(
                    user_prompt=sample.question,
                    tool_sequence=tool_sequence,
                    final_answer=final_content,
                )

        finally:
            reset_wiki_context(wiki_token)

        # Grade the final answer. A None answer scores zero — the model
        # ran out of iterations or errored without producing text.
        predicted = final_content or ""
        f1 = f1_score(predicted, sample.answer)
        em = exact_match(predicted, sample.answer)
        latency_ms = (time.perf_counter() - start) * 1000

        span.set_attribute("shadoweval.answer_f1", f1)
        span.set_attribute("shadoweval.answer_exact_match", em)
        span.set_attribute("shadoweval.sample_latency_ms", latency_ms)
        if judge_score is not None:
            span.set_attribute(
                "shadoweval.judge_overall_score", judge_score.overall_score
            )
            span.set_attribute("shadoweval.judge_parsed", judge_score.parsed)

        return DatasetSampleResult(
            sample_id=sample.id,
            question=sample.question,
            ground_truth_answer=sample.answer,
            predicted_answer=predicted or None,
            answer_f1=round(f1, 4),
            answer_exact_match=em,
            latency_ms=latency_ms,
            tool_sequence=tool_sequence,
            agent_terminated_reason=terminated_reason,
            agent_iterations=iterations,
            agent_total_tokens=total_tokens,
            estimated_cost_usd=round(cost_usd, 6),
            tokens_estimated=tokens_estimated,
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
            judge_cost_usd=(
                judge_score.estimated_cost_usd if judge_score else 0.0
            ),
            judge_parsed=judge_score.parsed if judge_score else False,
            judge_error=judge_score.error if judge_score else None,
            model_display=model_spec.resolved_display(),
            model=model_spec.model,
            provider=model_spec.provider,
        )


def parse_model_specs(raw: list[str]) -> list[ModelSpec]:
    """Parse ``provider:model[:display_name]`` strings into ModelSpec objects.

    Entries without a display_name fall back to the model id. Blank lines
    and whitespace-only entries are skipped silently so a config loaded
    from .env is forgiving of trailing commas.
    """
    out: list[ModelSpec] = []
    for entry in raw:
        if not entry or not entry.strip():
            continue
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            logger.warning("Skipping malformed model spec %r", entry)
            continue
        provider, model = parts[0], parts[1]
        display = parts[2] if len(parts) > 2 and parts[2] else model
        out.append(ModelSpec(provider=provider, model=model, display_name=display))
    return out


async def run_dataset_benchmark(
    benchmark_name: str,
    n: int,
    model_specs: list[ModelSpec],
    *,
    seed: int = 42,
    concurrency: int | None = None,
) -> tuple[str, list[DatasetSampleResult]]:
    """Run ``n`` benchmark samples against every model in ``model_specs``.

    Returns a ``(dataset_run_id, results)`` tuple. The caller persists the
    parent dataset_runs row (so the API layer owns the id lifecycle) and
    the per-sample rows this returns. Per-model sample parallelism is
    bounded by ``concurrency`` so free-tier rate limits don't bite.
    """
    if not model_specs:
        raise ValueError("At least one ModelSpec must be provided")

    all_samples = load_benchmark(benchmark_name)
    if n <= 0:
        raise ValueError("n must be a positive integer")
    n = min(n, len(all_samples))

    rng = random.Random(seed)
    chosen = rng.sample(all_samples, n)
    sem = asyncio.Semaphore(concurrency or settings.DATASET_CONCURRENCY)

    async def _one(sample: BenchmarkSample, spec: ModelSpec) -> DatasetSampleResult:
        async with sem:
            return await run_benchmark_sample(sample, spec)

    tracer = get_tracer()
    with tracer.start_as_current_span(
        "benchmark.run",
        attributes={
            "shadoweval.benchmark": benchmark_name,
            "shadoweval.n_samples": n,
            "shadoweval.seed": seed,
            "shadoweval.n_models": len(model_specs),
        },
    ):
        tasks: list[asyncio.Task[DatasetSampleResult]] = [
            asyncio.create_task(_one(sample, spec))
            for spec in model_specs
            for sample in chosen
        ]
        results: list[DatasetSampleResult] = []
        for coro in asyncio.as_completed(tasks):
            results.append(await coro)

    run_id = f"ds_{uuid.uuid4().hex[:12]}"
    return run_id, results