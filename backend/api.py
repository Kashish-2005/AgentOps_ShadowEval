"""
Module: api.py
Project: AgentOps-ShadowEval
"""

import asyncio
import hashlib
import hmac
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, status , Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from fastapi import Security, Depends
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel, Field
from prometheus_client import (
    Histogram, Counter, Gauge,
    generate_latest, CONTENT_TYPE_LATEST
)

from benchmarks import BenchmarkNotFoundError, list_benchmarks
from config import settings
from personas import PERSONAS, get_persona, list_personas
from traffic_engine import (
    DatasetSampleResult,
    parse_model_specs,
    run_dataset_benchmark,
    run_persona,
    run_all_personas,
    RunResult,
)
from logging_config import setup_logging, get_logger, RequestIDMiddleware
from events import broadcaster
from canary import canary_runner, compute_baseline, Baseline, CanaryStatus, CanaryResult
from tracing import setup_tracing, shutdown_tracing
from database import (
    DatasetRunRecord,
    DatasetSampleRecord,
    LeaderboardRow,
    init_db,
    insert_evaluation,
    insert_dataset_result,
    insert_dataset_run,
    finalize_dataset_run,
    get_all_evaluations,
    get_dataset_run,
    get_evaluations_by_persona,
    get_leaderboard,
    list_dataset_runs,
    delete_evaluation,
    get_stats,
    get_db,
    EvaluationRecord,
)

# ── Prometheus Metrics ──────────────────────────────────────────────────────

agent_execution_latency = Histogram(
    "agent_execution_latency_seconds",
    "End-to-end latency per persona run",
    ["persona_name"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
api_error_total = Counter(
    "api_error_total",
    "Total API errors",
    ["error_type", "endpoint"],
)
# Cumulative USD cost across every run, labeled by provider + model so
# dashboards can split "how much did Groq cost" vs "how much did OpenAI cost".
estimated_usd_cost_total = Counter(
    "estimated_usd_cost_total",
    "Cumulative estimated USD cost from real token usage",
    ["provider", "model"],
)
# Cumulative token usage, same labels.
llm_tokens_total = Counter(
    "llm_tokens_total",
    "Cumulative LLM tokens consumed",
    ["provider", "model", "kind"],  # kind: "prompt" | "completion"
)
# Per-run cost distribution. Buckets chosen so the free Groq tier (always
# $0) and typical paid-tier runs ($0.001-$1) are both visible on a Grafana
# heatmap.
run_cost_usd = Histogram(
    "run_cost_usd",
    "USD cost of one evaluation run",
    ["persona_name", "provider"],
    buckets=[0.0, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
)
active_evaluations = Gauge(
    "active_evaluations",
    "Number of evaluations currently running",
)
# Rubric score distribution per persona, from the LLM-as-judge pass. Only
# observed when judge_parsed=True so unparsed attempts don't poison the
# histogram with zeros.
judge_score = Histogram(
    "judge_score",
    "LLM-as-judge overall rubric score (1-10) per run",
    ["persona_name", "judge_model"],
    buckets=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
)
# Tracks how many runs had the judge actually produce a usable score vs
# how many tried and failed to parse. The ratio is the judge's reliability.
judge_outcome_total = Counter(
    "judge_outcome_total",
    "Judge invocation outcomes",
    ["judge_model", "outcome"],  # outcome: "parsed" | "unparseable" | "skipped"
)

logger = get_logger(__name__)


# ── Lifespan ────────────────────────────────────────────────────────────────

DEFAULT_ADMIN_KEY_SENTINEL = "change-this-in-production"


def _refuse_default_admin_key_in_prod() -> None:
    """Hard-fail if we're about to start in production with the placeholder key."""
    if settings.is_production and settings.ADMIN_API_KEY == DEFAULT_ADMIN_KEY_SENTINEL:
        raise RuntimeError(
            "ADMIN_API_KEY is still the placeholder value in a production "
            "environment. Set a strong random value before starting the app."
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    setup_logging(
        level=settings.LOG_LEVEL,
        json_format=settings.is_production,
    )
    _refuse_default_admin_key_in_prod()
    try:
        await init_db()
    except Exception as e:
        logger.critical(f"Database initialization failed: {e}")
        raise
    logger.info(f"AgentOps-ShadowEval started. Personas: {list(PERSONAS.keys())}")
    try:
        setup_tracing(app)
    except Exception as e:
        logger.error(f"Tracing setup failed: {e}")
    try:
        canary_runner.start()
    except Exception as e:
        logger.error(f"Canary scheduler failed to start: {e}")
    yield
    try:
        canary_runner.stop()
    except Exception as e:
        logger.warning(f"Canary scheduler shutdown error: {e}")
    try:
        shutdown_tracing()
    except Exception as e:
        logger.warning(f"Tracing shutdown error: {e}")
    logger.info("Shutdown complete.")


# ── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AgentOps-ShadowEval API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)
api_key_header = APIKeyHeader(
    name="X-Admin-Key",
    auto_error=False,
)


def _admin_key_matches(provided: str | None) -> bool:
    """Timing-safe comparison of a provided admin key against the configured one.

    Both inputs are hashed first so the comparison runs in constant time even
    when the keys differ in length (``hmac.compare_digest`` is only
    constant-time for equal-length buffers).
    """
    if not provided:
        return False
    expected = settings.ADMIN_API_KEY
    if not expected:
        return False
    a = hashlib.sha256(provided.encode("utf-8")).digest()
    b = hashlib.sha256(expected.encode("utf-8")).digest()
    return hmac.compare_digest(a, b)


async def verify_admin_key(
    key: str | None = Security(api_key_header),
) -> None:
    if not _admin_key_matches(key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing admin key",
        )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attaches a conservative set of security headers to every response."""

    async def dispatch(self, request, call_next):  # type: ignore[override]
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=(), interest-cohort=()",
        )
        if settings.is_production:
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains",
            )
        return response


_CORS_ALLOWED_METHODS = ["GET", "POST", "DELETE", "OPTIONS"]
_CORS_ALLOWED_HEADERS = [
    "Content-Type",
    "Accept",
    "Authorization",
    "X-Admin-Key",
    "X-Request-ID",
]

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=_CORS_ALLOWED_METHODS,
    allow_headers=_CORS_ALLOWED_HEADERS,
    expose_headers=["X-Request-ID"],
    max_age=600,
)


# ── Request Models ───────────────────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    persona_name: str
    concurrency_limit: int = Field(default=3, ge=1, le=10)


class BatchEvaluateRequest(BaseModel):
    persona_names: list[str] = Field(min_length=1, max_length=5)
    concurrency_limit: int = Field(default=3, ge=1, le=10)

class CustomEvalRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    persona_name: str = "power_user"


class DatasetEvalRequest(BaseModel):
    """Payload for a dataset-driven leaderboard run.

    ``models`` uses the ``provider:model[:display]`` string format so a
    reviewer can drop in an OpenAI or Anthropic model without rebuilding;
    the backend parses each string into a :class:`llm_providers.ModelSpec`.
    """

    benchmark: str = Field(default="hotpot", max_length=64)
    n: int = Field(default=5, ge=1)
    seed: int = Field(default=42, ge=0)
    models: list[str] = Field(default_factory=list, max_length=10)


class DatasetRunSummary(BaseModel):
    """Response shape for /evaluate/dataset — identifies the run and gives
    the leaderboard inline so callers don't need a second round trip."""

    dataset_run_id: str
    benchmark: str
    n_samples: int
    seed: int
    models: list[dict[str, str]]
    started_at: str
    completed_at: str
    leaderboard: list[LeaderboardRow]


# ── Helper ───────────────────────────────────────────────────────────────────

def _run_result_to_record(result: RunResult) -> EvaluationRecord:
    """Convert a RunResult into an EvaluationRecord for DB insertion."""
    hallucination_risk = result.evaluation.hallucination_risk
    return EvaluationRecord(
        persona=result.persona_name,
        persona_display_name=result.persona_display_name,
        latency_ms=result.latency_ms,
        tokens=result.simulated_token_count,
        efficiency_score=result.evaluation.efficiency_score,
        loop_detected=result.loop_detected,
        hallucination_risk=(
            hallucination_risk.value
            if hasattr(hallucination_risk, "value")
            else str(hallucination_risk)
        ),
        task_completed=result.evaluation.task_completed,
        success_rate=result.evaluation.success_rate,
        tool_sequence=result.tool_sequence,
        notes=result.evaluation.notes,
        risk_factors=result.evaluation.risk_factors,
        estimated_cost_usd=result.estimated_cost_usd,
        prompt_tokens=result.agent_prompt_tokens,
        completion_tokens=result.agent_completion_tokens,
        agent_provider=result.agent_provider,
        agent_model=result.agent_model,
        judge_overall_score=result.judge_overall_score,
        judge_dimensions=result.judge_dimensions,
        judge_reasoning=result.judge_reasoning,
        judge_model=result.judge_model,
        judge_cost_usd=result.judge_cost_usd,
        judge_parsed=result.judge_parsed,
    )


def _sample_result_to_record(
    result: DatasetSampleResult, run_id: str
) -> DatasetSampleRecord:
    """Convert a traffic-engine DatasetSampleResult into a persistable row."""
    return DatasetSampleRecord(
        dataset_run_id=run_id,
        sample_id=result.sample_id,
        question=result.question,
        ground_truth_answer=result.ground_truth_answer,
        predicted_answer=result.predicted_answer,
        answer_f1=result.answer_f1,
        answer_exact_match=result.answer_exact_match,
        latency_ms=result.latency_ms,
        tool_sequence=result.tool_sequence,
        agent_terminated_reason=result.agent_terminated_reason,
        agent_iterations=result.agent_iterations,
        agent_total_tokens=result.agent_total_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        tokens_estimated=result.tokens_estimated,
        judge_overall_score=result.judge_overall_score,
        judge_dimensions=result.judge_dimensions,
        judge_reasoning=result.judge_reasoning,
        judge_model=result.judge_model,
        judge_cost_usd=result.judge_cost_usd,
        judge_parsed=result.judge_parsed,
        judge_error=result.judge_error,
        model_display=result.model_display,
        model=result.model,
        provider=result.provider,
        timestamp=result.timestamp,
    )


def _update_metrics(result: RunResult) -> None:
    """Record a RunResult into every Prometheus series.

    Labels are chosen so Grafana can slice by persona (which trajectories
    cost the most?), by provider (how much did we spend on Groq this week?),
    and by prompt-vs-completion (where's the token budget going?).
    """
    agent_execution_latency.labels(
        persona_name=result.persona_name
    ).observe(result.latency_ms / 1000.0)

    # Prefer the real agent_model when available; fall back to a stable
    # "simulator" label for random-mode runs so series keep rotating.
    provider_label = result.agent_provider or "simulator"
    model_label = result.agent_model or "none"

    estimated_usd_cost_total.labels(
        provider=provider_label,
        model=model_label,
    ).inc(result.estimated_cost_usd)
    run_cost_usd.labels(
        persona_name=result.persona_name,
        provider=provider_label,
    ).observe(result.estimated_cost_usd)
    if result.agent_prompt_tokens:
        llm_tokens_total.labels(
            provider=provider_label, model=model_label, kind="prompt"
        ).inc(result.agent_prompt_tokens)
    if result.agent_completion_tokens:
        llm_tokens_total.labels(
            provider=provider_label, model=model_label, kind="completion"
        ).inc(result.agent_completion_tokens)

    # Judge metrics. The outcome counter always fires so a Grafana panel
    # can show parse reliability over time; the score histogram only fires
    # on parsed runs so the distribution isn't skewed by zeros.
    judge_model_label = result.judge_model or "none"
    if result.judge_parsed:
        judge_score.labels(
            persona_name=result.persona_name,
            judge_model=judge_model_label,
        ).observe(result.judge_overall_score)
        judge_outcome_total.labels(
            judge_model=judge_model_label, outcome="parsed"
        ).inc()
    elif result.judge_error:
        # An error with no parse means the judge was called but failed.
        judge_outcome_total.labels(
            judge_model=judge_model_label, outcome="unparseable"
        ).inc()
    # judge was never invoked (USE_JUDGE off, or random mode, or agent
    # error): no counter bump — "skipped" state is the absence of events.


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check() -> dict[str, str]:
    """
    Health check — returns status, UTC timestamp, and verifies DB connectivity.
    """
    db_status = "ok"
    try:
        async with get_db() as db:
            async with db.execute("SELECT 1") as cur:
                await cur.fetchone()
    except Exception as e:
        db_status = f"error: {type(e).__name__}"
        logger.error(f"Health check DB probe failed: {e}")

    overall = "ok" if db_status == "ok" else "degraded"
    return {
        "status": overall,
        "db": db_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
    }


@app.get("/api/v1/personas")
async def list_all_personas() -> list[dict]:
    """Return all registered personas for the frontend selector."""
    return list_personas()


@app.post("/api/v1/evaluate", response_model=RunResult)
@limiter.limit("10/minute")
async def evaluate_agent(request: Request , body: EvaluateRequest) -> RunResult:
    """
    Run a single persona evaluation.
    Validates persona, runs simulation, saves to DB, updates Prometheus.
    """
    try:
        persona_profile = get_persona(body.persona_name)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Persona '{body.persona_name}' not found. "
                   f"Available: {list(PERSONAS.keys())}",
        )

    active_evaluations.inc()
    try:
        semaphore = asyncio.Semaphore(body.concurrency_limit)
        result = await run_persona(
            persona_profile,
            semaphore,
            persona_key=body.persona_name,
        )
        _update_metrics(result)

        # Save to DB
        try:
            record = _run_result_to_record(result)
            await insert_evaluation(record)
        except Exception as db_err:
            # Non-fatal — log but don't fail the response
            logger.error(f"Failed to persist evaluation: {db_err}")

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error during single evaluation")
        api_error_total.labels(
            error_type=type(e).__name__,
            endpoint="/api/v1/evaluate",
        ).inc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during evaluation.",
        )
    finally:
        active_evaluations.dec()


@app.post("/api/v1/evaluate/batch")
@limiter.limit("2/minute")
async def evaluate_batch(request: Request, body: BatchEvaluateRequest) -> list[RunResult]:
    """
    Run evaluations for multiple personas concurrently.
    """
    # Validate all persona names first
    invalid = [n for n in body.persona_names if n not in PERSONAS]
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unknown personas: {invalid}. Available: {list(PERSONAS.keys())}",
        )

    personas_subset = {k: v for k, v in PERSONAS.items() if k in body.persona_names}

    active_evaluations.inc(len(body.persona_names))
    try:
        results = await run_all_personas(
            personas=personas_subset,
            concurrency_limit=body.concurrency_limit,
        )

        # Save all to DB — non-fatal if any fail
        for result in results:
            try:
                record = _run_result_to_record(result)
                await insert_evaluation(record)
                _update_metrics(result)
            except Exception as db_err:
                logger.error(f"Failed to persist batch result for {result.persona_name}: {db_err}")

        return results

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error during batch evaluation")
        api_error_total.labels(
            error_type=type(e).__name__,
            endpoint="/api/v1/evaluate/batch",
        ).inc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during batch evaluation.",
        )
    finally:
        active_evaluations.dec(len(body.persona_names))

@app.post("/api/v1/evaluate/custom", response_model=RunResult)
@limiter.limit("5/minute")
async def evaluate_custom_prompt(request: Request, body: CustomEvalRequest) -> RunResult:
    """
    Run a real user-submitted prompt through the evaluation pipeline.
    Forces a real query_llm call with the user's exact text.
    """
    try:
        persona_profile = get_persona(body.persona_name)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Persona '{body.persona_name}' not found. "
                   f"Available: {list(PERSONAS.keys())}",
        )

    active_evaluations.inc()
    try:
        semaphore = asyncio.Semaphore(1)
        result = await run_persona(
            persona_profile,
            semaphore,
            custom_prompt=body.prompt,
            persona_key=body.persona_name,
        )
        _update_metrics(result)

        try:
            record = _run_result_to_record(result)
            await insert_evaluation(record)
        except Exception as db_err:
            logger.error(f"Failed to persist custom evaluation: {db_err}")

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error during custom evaluation")
        api_error_total.labels(
            error_type=type(e).__name__,
            endpoint="/api/v1/evaluate/custom",
        ).inc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during custom evaluation.",
        )
    finally:
        active_evaluations.dec()

@app.get("/api/v1/history")
async def get_history(
    persona: str | None = None,
    limit: int = 50,
) -> list[EvaluationRecord]:
    """
    Fetch evaluation history from DB.
    Optional ?persona= filter. Optional ?limit= (max 200).
    """
    limit = min(limit, 200)
    try:
        if persona:
            return await get_evaluations_by_persona(persona, limit)
        return await get_all_evaluations(limit)
    except Exception as e:
        logger.error(f"Failed to fetch history: {e}")
        api_error_total.labels(
            error_type=type(e).__name__,
            endpoint="/api/v1/history",
        ).inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not retrieve history from database.",
        )


@app.get("/api/v1/stats")
async def get_dashboard_stats() -> dict:
    """
    Return aggregate stats for the dashboard stat cards.
    """
    try:
        return await get_stats()
    except Exception as e:
        logger.error(f"Failed to fetch stats: {e}")
        api_error_total.labels(
            error_type=type(e).__name__,
            endpoint="/api/v1/stats",
        ).inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not retrieve stats from database.",
        )


@app.post("/api/v1/evaluate/dataset", response_model=DatasetRunSummary)
@limiter.limit("1/minute")
async def evaluate_dataset(
    request: Request,
    body: DatasetEvalRequest,
    _: None = Depends(verify_admin_key),
) -> DatasetRunSummary:
    """Run a benchmark against multiple models and produce a leaderboard.

    Admin-protected and rate-limited because one call can trigger
    N * K provider requests. The default roster + sample count stays
    comfortably inside Groq's free tier.
    """
    if body.n > settings.DATASET_MAX_SAMPLES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"n ({body.n}) exceeds DATASET_MAX_SAMPLES "
                f"({settings.DATASET_MAX_SAMPLES})."
            ),
        )

    raw_models = body.models or settings.LEADERBOARD_MODELS
    model_specs = parse_model_specs(raw_models)
    if not model_specs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "No valid model specs. Expected entries of the form "
                "'provider:model' or 'provider:model:display_name'."
            ),
        )

    started_at = datetime.now(timezone.utc)
    active_evaluations.inc()
    try:
        try:
            run_id, sample_results = await run_dataset_benchmark(
                benchmark_name=body.benchmark,
                n=body.n,
                model_specs=model_specs,
                seed=body.seed,
            )
        except BenchmarkNotFoundError as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"{e} Available: {list_benchmarks()}",
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(e),
            )

        models_meta = [
            {
                "provider": s.provider,
                "model": s.model,
                "display_name": s.resolved_display(),
            }
            for s in model_specs
        ]

        parent = DatasetRunRecord(
            id=run_id,
            benchmark=body.benchmark,
            n_samples=body.n,
            seed=body.seed,
            started_at=started_at,
            models=models_meta,
        )
        try:
            await insert_dataset_run(parent)
        except Exception as db_err:
            logger.error(f"Failed to persist dataset_run parent: {db_err}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Could not persist dataset run.",
            )

        # Persist every sample outcome — kept non-fatal because a single
        # bad row shouldn't lose the whole benchmark pass.
        for r in sample_results:
            try:
                await insert_dataset_result(
                    _sample_result_to_record(r, run_id)
                )
            except Exception as db_err:
                logger.error(
                    f"Failed to persist sample {r.sample_id}/"
                    f"{r.model_display}: {db_err}"
                )

        completed_at = datetime.now(timezone.utc)
        try:
            await finalize_dataset_run(run_id, completed_at)
        except Exception as db_err:
            logger.warning(f"Could not finalize dataset run: {db_err}")

        try:
            leaderboard = await get_leaderboard(run_id)
        except Exception as db_err:
            logger.error(f"Leaderboard aggregation failed: {db_err}")
            leaderboard = []

        return DatasetRunSummary(
            dataset_run_id=run_id,
            benchmark=body.benchmark,
            n_samples=body.n,
            seed=body.seed,
            models=models_meta,
            started_at=started_at.isoformat(),
            completed_at=completed_at.isoformat(),
            leaderboard=leaderboard,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error during dataset evaluation")
        api_error_total.labels(
            error_type=type(e).__name__,
            endpoint="/api/v1/evaluate/dataset",
        ).inc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during dataset evaluation.",
        )
    finally:
        active_evaluations.dec()


@app.get("/api/v1/dataset-runs")
async def list_all_dataset_runs(limit: int = 50) -> list[DatasetRunRecord]:
    """List the most recent dataset runs."""
    limit = max(1, min(limit, 200))
    try:
        return await list_dataset_runs(limit)
    except Exception as e:
        logger.error(f"Failed to list dataset runs: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not retrieve dataset runs.",
        )


@app.get("/api/v1/leaderboard/{run_id}")
async def leaderboard_for_run(run_id: str) -> dict:
    """Return the leaderboard + metadata for a single dataset run."""
    try:
        parent = await get_dataset_run(run_id)
    except Exception as e:
        logger.error(f"Failed to fetch dataset run {run_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not retrieve dataset run.",
        )
    if parent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset run {run_id!r} not found.",
        )
    try:
        leaderboard = await get_leaderboard(run_id)
    except Exception as e:
        logger.error(f"Leaderboard query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not build leaderboard.",
        )
    return {
        "dataset_run_id": parent.id,
        "benchmark": parent.benchmark,
        "n_samples": parent.n_samples,
        "seed": parent.seed,
        "models": parent.models,
        "started_at": parent.started_at.isoformat(),
        "completed_at": (
            parent.completed_at.isoformat() if parent.completed_at else None
        ),
        "leaderboard": [row.model_dump() for row in leaderboard],
    }


@app.get("/api/v1/benchmarks")
async def list_available_benchmarks() -> list[str]:
    """Return the benchmarks the dataset evaluator can load."""
    return list_benchmarks()


@app.delete("/api/v1/history/{record_id}")
async def delete_record(
    record_id: int,
    _: None = Depends(verify_admin_key),
) -> dict[str, bool]:
    """
    Delete a single evaluation record by ID.
    Returns {"deleted": true} if found and removed, {"deleted": false} if not found.
    """
    try:
        deleted = await delete_evaluation(record_id)
        return {"deleted": deleted}
    except Exception as e:
        logger.error(f"Failed to delete record {record_id}: {e}")
        api_error_total.labels(
            error_type=type(e).__name__,
            endpoint="/api/v1/history/{record_id}",
        ).inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not delete record.",
        )


@app.get("/metrics")
async def metrics() -> Response:
    """Prometheus metrics scrape endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/api/v1/canary/status", response_model=CanaryStatus)
async def canary_status() -> CanaryStatus:
    """Return the current canary scheduler state and last results."""
    return canary_runner.status()


@app.get("/api/v1/canary/baseline/{persona_key}", response_model=Baseline)
async def canary_baseline(persona_key: str) -> Baseline:
    """Compute and return the rolling baseline for one persona."""
    if persona_key not in PERSONAS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Persona '{persona_key}' not found.",
        )
    return await compute_baseline(persona_key)


@app.post("/api/v1/canary/run", response_model=list[CanaryResult])
async def canary_run_now(
    _: None = Depends(verify_admin_key),
) -> list[CanaryResult]:
    """Fire the canary pass immediately. Admin-protected."""
    return await canary_runner.run_once()


@app.websocket("/ws/live")
async def live_feed(ws: WebSocket) -> None:
    """
    Streams agent trajectory events in real time.

    Protocol:
        - Server sends one JSON object per event (see events.LiveEvent).
        - A hello frame is sent on connect so clients know the stream is live.
        - Client messages are ignored; close the socket to unsubscribe.
    """
    await ws.accept()
    queue = await broadcaster.subscribe()

    try:
        await ws.send_json(
            {
                "type": "hello",
                "subscribers": broadcaster.subscriber_count,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        while True:
            event = await queue.get()
            await ws.send_json(event.model_dump(mode="json"))
    except WebSocketDisconnect:
        logger.info("Live-feed client disconnected")
    except Exception as e:
        logger.warning(f"Live-feed socket error: {type(e).__name__}: {e}")
    finally:
        await broadcaster.unsubscribe(queue)

