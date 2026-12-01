"""Tests for the canary regression detector."""

from datetime import datetime, timezone

import pytest

from canary import Baseline, check_regression
from traffic_engine import RunResult
from validator import EvaluationReport, HallucinationRisk


def _make_run(
    efficiency: int = 7,
    loop: bool = False,
    risk: HallucinationRisk = HallucinationRisk.LOW,
    persona: str = "power_user",
) -> RunResult:
    return RunResult(
        persona_name=persona,
        persona_display_name=persona.title(),
        latency_ms=250.0,
        simulated_token_count=500,
        loop_detected=loop,
        tool_sequence=["query_database"],
        evaluation=EvaluationReport(
            task_completed=True,
            efficiency_score=efficiency,
            loop_detected=loop,
            hallucination_risk=risk,
            total_tool_calls=3,
            persona_name=persona,
            latency_ms=250.0,
            notes=["ok"],
            success_rate=1.0,
            risk_factors=[],
        ),
    )


def _baseline(
    eff_median: float = 7.0, loop_rate: float = 0.0, sample: int = 20
) -> Baseline:
    return Baseline(
        persona_key="power_user",
        sample_size=sample,
        efficiency_median=eff_median,
        efficiency_p25=eff_median - 1,
        latency_median_ms=200.0,
        loop_rate=loop_rate,
        reliable=sample >= 10,
    )


def test_regression_skipped_when_baseline_unreliable():
    run = _make_run(efficiency=2)
    baseline = _baseline(sample=3)  # below CANARY_MIN_SAMPLES default (10)
    regressed, reasons = check_regression(run, baseline)
    assert regressed is False
    assert any("samples" in r.lower() for r in reasons)


def test_efficiency_drop_flags_regression():
    run = _make_run(efficiency=4)  # 4 < 7 * 0.8 = 5.6
    baseline = _baseline(eff_median=7.0)
    regressed, reasons = check_regression(run, baseline)
    assert regressed is True
    assert any("efficiency" in r.lower() for r in reasons)


def test_efficiency_within_threshold_does_not_regress():
    run = _make_run(efficiency=6)  # 6 >= 7 * 0.8 = 5.6
    baseline = _baseline(eff_median=7.0)
    regressed, _ = check_regression(run, baseline)
    assert regressed is False


def test_unexpected_loop_flags_regression():
    run = _make_run(efficiency=7, loop=True)
    baseline = _baseline(eff_median=7.0, loop_rate=0.02)
    regressed, reasons = check_regression(run, baseline)
    assert regressed is True
    assert any("loop" in r.lower() for r in reasons)


def test_loop_not_flagged_when_baseline_already_loopy():
    run = _make_run(efficiency=7, loop=True)
    baseline = _baseline(eff_median=7.0, loop_rate=0.5)
    regressed, _ = check_regression(run, baseline)
    assert regressed is False


def test_high_risk_always_flags_regression():
    run = _make_run(efficiency=7, risk=HallucinationRisk.HIGH)
    baseline = _baseline(eff_median=7.0)
    regressed, reasons = check_regression(run, baseline)
    assert regressed is True
    assert any("high" in r.lower() for r in reasons)


def test_clean_run_against_healthy_baseline_is_clean():
    run = _make_run(efficiency=8)
    baseline = _baseline(eff_median=7.0)
    regressed, _ = check_regression(run, baseline)
    assert regressed is False


@pytest.mark.asyncio
async def test_compute_baseline_empty_returns_unreliable(monkeypatch, tmp_path):
    """With no evaluation history, baseline is empty and marked unreliable."""
    import canary as canary_mod
    import database as db_mod

    db_file = tmp_path / "canary_test.db"
    monkeypatch.setattr(db_mod, "DB_PATH", str(db_file))
    await db_mod.init_db()

    baseline = await canary_mod.compute_baseline("power_user")
    assert baseline.sample_size == 0
    assert baseline.reliable is False


@pytest.mark.asyncio
async def test_canary_status_reports_configured_state(monkeypatch):
    from canary import canary_runner
    import config

    monkeypatch.setattr(config.settings, "CANARY_ENABLED", False)
    monkeypatch.setattr(config.settings, "CANARY_INTERVAL_MINUTES", 15)
    monkeypatch.setattr(config.settings, "CANARY_PERSONAS", ["power_user"])
    monkeypatch.setattr(config.settings, "CANARY_WEBHOOK_URL", "")

    s = canary_runner.status()
    assert s.enabled is False
    assert s.interval_minutes == 15
    assert s.personas == ["power_user"]
    assert s.webhook_configured is False
