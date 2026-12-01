"""
Module: canary.py
Project: AgentOps-ShadowEval

Scheduled canary runner + regression detection.

Periodically runs a configured set of personas as "canaries" and compares
each fresh result against a rolling baseline (the last N runs of that
persona). When efficiency drops below CANARY_EFFICIENCY_RATIO * baseline
median, or an unexpected loop/high-risk is detected, a regression alert is
logged and optionally POSTed to a webhook (Slack-compatible payload).
"""

from __future__ import annotations

import asyncio
import json
import logging
import statistics
from datetime import datetime, timezone
from typing import Any, Literal

import aiohttp
from pydantic import BaseModel

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from config import settings
from database import insert_evaluation, get_evaluations_by_persona
from personas import PERSONAS, get_persona
from traffic_engine import run_persona, RunResult

logger = logging.getLogger(__name__)


# ── Models ──────────────────────────────────────────────────────────────────


class Baseline(BaseModel):
    """Rolling baseline for one persona."""

    persona_key: str
    sample_size: int
    efficiency_median: float
    efficiency_p25: float
    latency_median_ms: float
    loop_rate: float
    reliable: bool


class CanaryResult(BaseModel):
    """Outcome of a single canary run."""

    run_id: str
    persona_key: str
    persona_display_name: str
    efficiency_score: int
    latency_ms: float
    hallucination_risk: str
    loop_detected: bool
    timestamp: datetime
    regressed: bool
    reasons: list[str]
    baseline: Baseline | None


class CanaryStatus(BaseModel):
    """Current state of the canary scheduler."""

    enabled: bool
    interval_minutes: int
    personas: list[str]
    webhook_configured: bool
    running: bool
    next_run_at: datetime | None
    last_run_at: datetime | None
    last_results: list[CanaryResult]


# ── Baseline computation ────────────────────────────────────────────────────


async def compute_baseline(persona_key: str) -> Baseline:
    """Compute the rolling baseline for a persona from the evaluations table."""
    window = settings.CANARY_BASELINE_WINDOW
    records = await get_evaluations_by_persona(persona_key, limit=window)
    sample = len(records)

    if sample == 0:
        return Baseline(
            persona_key=persona_key,
            sample_size=0,
            efficiency_median=0.0,
            efficiency_p25=0.0,
            latency_median_ms=0.0,
            loop_rate=0.0,
            reliable=False,
        )

    efficiency = [r.efficiency_score for r in records]
    latency = [r.latency_ms for r in records]
    loops = sum(1 for r in records if r.loop_detected)

    eff_median = statistics.median(efficiency)
    # p25: lower quartile — a drop below this is stronger evidence of regression.
    eff_sorted = sorted(efficiency)
    eff_p25 = eff_sorted[max(0, len(eff_sorted) // 4 - 1)]

    return Baseline(
        persona_key=persona_key,
        sample_size=sample,
        efficiency_median=round(eff_median, 2),
        efficiency_p25=float(eff_p25),
        latency_median_ms=round(statistics.median(latency), 2),
        loop_rate=round(loops / sample, 3),
        reliable=sample >= settings.CANARY_MIN_SAMPLES,
    )


# ── Regression check ────────────────────────────────────────────────────────


def check_regression(
    result: RunResult, baseline: Baseline
) -> tuple[bool, list[str]]:
    """
    Compare a fresh run against the baseline and return (regressed, reasons).
    If the baseline is unreliable the check is skipped.
    """
    if not baseline.reliable:
        return False, [f"Baseline only has {baseline.sample_size} samples; skipping check"]

    reasons: list[str] = []
    ratio = settings.CANARY_EFFICIENCY_RATIO
    threshold = baseline.efficiency_median * ratio

    if result.evaluation.efficiency_score < threshold:
        reasons.append(
            f"Efficiency {result.evaluation.efficiency_score} < "
            f"{threshold:.1f} ({int(ratio * 100)}% of baseline median "
            f"{baseline.efficiency_median})"
        )

    if result.loop_detected and baseline.loop_rate < 0.1:
        reasons.append(
            f"Loop detected but baseline loop rate is "
            f"{baseline.loop_rate:.0%}"
        )

    risk = result.evaluation.hallucination_risk
    risk_value = risk.value if hasattr(risk, "value") else str(risk)
    if risk_value == "high":
        reasons.append("Hallucination risk classified as high")

    return bool(reasons), reasons


# ── Webhook alert ───────────────────────────────────────────────────────────


def _alert_payload(canary: CanaryResult) -> dict[str, Any]:
    """Build a Slack/Discord-compatible payload."""
    emoji = "🚨" if canary.regressed else "✅"
    headline = (
        f"{emoji} *AgentOps-ShadowEval canary* — "
        f"{canary.persona_display_name}"
    )
    bullets = "\n".join(f"• {r}" for r in canary.reasons) or "• No issues"
    metrics = (
        f"efficiency: {canary.efficiency_score}/10 · "
        f"latency: {canary.latency_ms:.0f} ms · "
        f"risk: {canary.hallucination_risk}"
    )
    return {
        "text": f"{headline}\n{metrics}\n{bullets}",
        "canary": canary.model_dump(mode="json"),
    }


async def send_webhook(canary: CanaryResult) -> None:
    url = settings.CANARY_WEBHOOK_URL
    if not url:
        return
    try:
        timeout = aiohttp.ClientTimeout(total=5)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=_alert_payload(canary)) as resp:
                if resp.status >= 300:
                    body = await resp.text()
                    logger.warning(
                        f"Canary webhook returned {resp.status}: {body[:200]}"
                    )
    except Exception as e:
        logger.warning(f"Canary webhook failed: {type(e).__name__}: {e}")


# ── Runner ──────────────────────────────────────────────────────────────────


class CanaryRunner:
    """Holds scheduler state and the most recent canary results."""

    def __init__(self) -> None:
        self._scheduler: AsyncIOScheduler | None = None
        self._last_results: list[CanaryResult] = []
        self._last_run_at: datetime | None = None
        self._lock = asyncio.Lock()
        self._running: bool = False

    # ── lifecycle ──
    def start(self) -> None:
        if not settings.CANARY_ENABLED:
            logger.info("Canary disabled (CANARY_ENABLED=False)")
            return
        if self._scheduler is not None:
            return

        scheduler = AsyncIOScheduler(timezone="UTC")
        scheduler.add_job(
            self.run_once,
            trigger="interval",
            minutes=settings.CANARY_INTERVAL_MINUTES,
            id="canary.run_once",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )
        scheduler.start()
        self._scheduler = scheduler
        logger.info(
            f"Canary scheduler started "
            f"(interval={settings.CANARY_INTERVAL_MINUTES}min, "
            f"personas={settings.CANARY_PERSONAS})"
        )

    def stop(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None
            logger.info("Canary scheduler stopped")

    # ── execution ──
    async def run_once(self) -> list[CanaryResult]:
        """
        Run one canary pass across all configured personas.
        Safe to call from the scheduler or the manual-trigger endpoint.
        """
        if self._running:
            logger.info("Canary skipped — previous run still in flight")
            return self._last_results

        async with self._lock:
            self._running = True
            try:
                results = await self._run_all()
                self._last_results = results
                self._last_run_at = datetime.now(timezone.utc)
                return results
            finally:
                self._running = False

    async def _run_all(self) -> list[CanaryResult]:
        results: list[CanaryResult] = []
        sem = asyncio.Semaphore(1)
        for key in settings.CANARY_PERSONAS:
            try:
                persona = get_persona(key)
            except ValueError:
                logger.warning(f"Canary persona not found: {key!r}")
                continue
            run = await run_persona(persona, sem, persona_key=key)
            baseline = await compute_baseline(key)
            try:
                await insert_evaluation(_run_to_record(run))
            except Exception as db_err:
                logger.error(f"Failed to persist canary result: {db_err}")

            regressed, reasons = check_regression(run, baseline)
            result = CanaryResult(
                run_id=run.run_id,
                persona_key=key,
                persona_display_name=run.persona_display_name,
                efficiency_score=run.evaluation.efficiency_score,
                latency_ms=round(run.latency_ms, 2),
                hallucination_risk=_risk_str(run),
                loop_detected=run.loop_detected,
                timestamp=datetime.now(timezone.utc),
                regressed=regressed,
                reasons=reasons or ["Within baseline"],
                baseline=baseline,
            )
            results.append(result)

            if regressed:
                logger.warning(
                    f"Canary REGRESSION — persona={key} "
                    f"reasons={json.dumps(reasons)}"
                )
                await send_webhook(result)
            else:
                logger.info(
                    f"Canary OK — persona={key} "
                    f"eff={run.evaluation.efficiency_score} "
                    f"baseline_med={baseline.efficiency_median}"
                )
        return results

    # ── introspection ──
    def status(self) -> CanaryStatus:
        next_run_at: datetime | None = None
        if self._scheduler is not None:
            job = self._scheduler.get_job("canary.run_once")
            if job and job.next_run_time:
                next_run_at = job.next_run_time
        return CanaryStatus(
            enabled=settings.CANARY_ENABLED,
            interval_minutes=settings.CANARY_INTERVAL_MINUTES,
            personas=list(settings.CANARY_PERSONAS),
            webhook_configured=bool(settings.CANARY_WEBHOOK_URL),
            running=self._running,
            next_run_at=next_run_at,
            last_run_at=self._last_run_at,
            last_results=self._last_results,
        )


# ── Helpers ─────────────────────────────────────────────────────────────────


def _risk_str(run: RunResult) -> str:
    risk = run.evaluation.hallucination_risk
    return risk.value if hasattr(risk, "value") else str(risk)


def _run_to_record(run: RunResult):
    """Thin wrapper to avoid an import cycle with api.py's own helper."""
    from database import EvaluationRecord

    return EvaluationRecord(
        persona=run.persona_name,
        persona_display_name=run.persona_display_name,
        latency_ms=run.latency_ms,
        tokens=run.simulated_token_count,
        efficiency_score=run.evaluation.efficiency_score,
        loop_detected=run.loop_detected,
        hallucination_risk=_risk_str(run),
        task_completed=run.evaluation.task_completed,
        success_rate=run.evaluation.success_rate,
        tool_sequence=run.tool_sequence,
        notes=run.evaluation.notes,
        risk_factors=run.evaluation.risk_factors,
    )


# Module-level singleton used by lifespan + API.
canary_runner = CanaryRunner()
