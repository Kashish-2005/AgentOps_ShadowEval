"""Tests for judge persistence and /stats judge aggregates.

Covers:
- Fresh-schema init creates every judge_* column.
- Pre-existing table (with cost columns but no judge columns) gets judge
  columns added idempotently — simulates an old DB from before this
  feature shipped.
- insert_evaluation round-trips the dimensions dict as JSON on disk.
- get_stats computes avg_judge_score / judge_coverage / judge_scored_runs
  ONLY over rows where judge_parsed=1, so unparsed attempts don't drag
  the mean to zero.
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime, timezone

import aiosqlite
import pytest

import database
from database import (
    EvaluationRecord,
    get_all_evaluations,
    get_stats,
    init_db,
    insert_evaluation,
)


@pytest.fixture
async def temp_db(monkeypatch: pytest.MonkeyPatch):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    monkeypatch.setattr(database, "DB_PATH", path)
    yield path
    try:
        os.remove(path)
    except OSError:
        pass


def _make_record(
    persona: str = "power_user",
    *,
    judge_score: float = 0.0,
    judge_dims: dict[str, float] | None = None,
    judge_parsed: bool = False,
    judge_cost: float = 0.0,
    judge_model: str = "",
    judge_reasoning: str = "",
) -> EvaluationRecord:
    return EvaluationRecord(
        persona=persona,
        persona_display_name=persona.replace("_", " ").title(),
        latency_ms=100.0,
        tokens=0,
        efficiency_score=7,
        success_rate=1.0,
        loop_detected=False,
        hallucination_risk="low",
        risk_factors=[],
        tool_sequence=["query_database"],
        task_completed=True,
        notes=["ok"],
        judge_overall_score=judge_score,
        judge_dimensions=judge_dims or {},
        judge_reasoning=judge_reasoning,
        judge_model=judge_model,
        judge_cost_usd=judge_cost,
        judge_parsed=judge_parsed,
        timestamp=datetime.now(timezone.utc),
    )


@pytest.mark.asyncio
async def test_fresh_schema_has_all_judge_columns(temp_db: str) -> None:
    await init_db()
    async with aiosqlite.connect(temp_db) as db:
        async with db.execute("PRAGMA table_info(evaluations)") as cur:
            cols = {row[1] async for row in cur}
    for col in (
        "judge_overall_score",
        "judge_dimensions",
        "judge_reasoning",
        "judge_model",
        "judge_cost_usd",
        "judge_parsed",
    ):
        assert col in cols, f"missing column {col!r}"


@pytest.mark.asyncio
async def test_migration_adds_judge_columns_to_pre_judge_schema(
    temp_db: str,
) -> None:
    """A DB from the cost-tracking era (no judge columns) must upgrade cleanly."""
    async with aiosqlite.connect(temp_db) as db:
        await db.execute(
            """
            CREATE TABLE evaluations (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                persona              TEXT    NOT NULL,
                persona_display_name TEXT    NOT NULL DEFAULT '',
                latency_ms           REAL    NOT NULL,
                tokens               INTEGER NOT NULL,
                efficiency_score     INTEGER NOT NULL,
                success_rate         REAL    NOT NULL DEFAULT 0.0,
                loop_detected        INTEGER NOT NULL,
                risk                 TEXT    NOT NULL,
                risk_factors         TEXT    NOT NULL DEFAULT '[]',
                tool_sequence        TEXT    NOT NULL DEFAULT '[]',
                task_completed       INTEGER NOT NULL,
                notes                TEXT    NOT NULL,
                timestamp            TEXT    NOT NULL,
                estimated_cost_usd   REAL    NOT NULL DEFAULT 0.0,
                prompt_tokens        INTEGER NOT NULL DEFAULT 0,
                completion_tokens    INTEGER NOT NULL DEFAULT 0,
                agent_provider       TEXT    NOT NULL DEFAULT '',
                agent_model          TEXT    NOT NULL DEFAULT ''
            )
            """
        )
        await db.commit()

    # Run twice so we also exercise the "already migrated" no-op path.
    await init_db()
    await init_db()

    async with aiosqlite.connect(temp_db) as db:
        async with db.execute("PRAGMA table_info(evaluations)") as cur:
            cols = {row[1] async for row in cur}

    assert "judge_overall_score" in cols
    assert "judge_dimensions" in cols
    assert "judge_parsed" in cols


@pytest.mark.asyncio
async def test_insert_round_trips_judge_fields_including_dimensions(
    temp_db: str,
) -> None:
    await init_db()
    rec = _make_record(
        judge_score=8.5,
        judge_dims={
            "task_completion": 9.0,
            "tool_efficiency": 7.5,
            "reasoning_quality": 9.0,
            "hallucination_avoidance": 8.5,
        },
        judge_parsed=True,
        judge_cost=0.000123,
        judge_model="llama-3.3-70b-versatile",
        judge_reasoning="Grounded and concise.",
    )
    await insert_evaluation(rec)
    [fetched] = await get_all_evaluations(limit=1)

    assert fetched.judge_overall_score == 8.5
    assert fetched.judge_parsed is True
    assert fetched.judge_cost_usd == 0.000123
    assert fetched.judge_model == "llama-3.3-70b-versatile"
    assert fetched.judge_reasoning == "Grounded and concise."
    # Dimensions must survive the JSON encode/decode round trip intact.
    assert fetched.judge_dimensions["task_completion"] == 9.0
    assert fetched.judge_dimensions["hallucination_avoidance"] == 8.5


@pytest.mark.asyncio
async def test_stats_judge_aggregates_only_count_parsed_rows(
    temp_db: str,
) -> None:
    await init_db()
    # Two parsed + one unparsed. The unparsed row would pull the mean to
    # ~6.0 if included; we assert on 8.0 to prove it is excluded.
    await insert_evaluation(
        _make_record(judge_score=10.0, judge_parsed=True, judge_cost=0.0001)
    )
    await insert_evaluation(
        _make_record(judge_score=6.0, judge_parsed=True, judge_cost=0.0002)
    )
    await insert_evaluation(
        _make_record(
            persona="skeptical_auditor",
            judge_score=0.0,
            judge_parsed=False,
        )
    )

    stats = await get_stats()

    assert stats["total_runs"] == 3
    assert stats["judge_scored_runs"] == 2
    # Mean of 10 and 6 — excludes the unparsed zero.
    assert stats["avg_judge_score"] == 8.0
    # 2 of 3 rows are scored.
    assert stats["judge_coverage"] == pytest.approx(2 / 3, rel=1e-3)
    # Sum of only the parsed rows' judge_cost.
    assert stats["judge_total_cost_usd"] == pytest.approx(0.0003, rel=1e-3)
    # Per-persona: power_user is the only one with parsed rows (10 + 6)/2 = 8.
    assert stats["judge_score_by_persona"]["power_user"] == 8.0
    assert "skeptical_auditor" not in stats["judge_score_by_persona"]


@pytest.mark.asyncio
async def test_empty_db_returns_zero_judge_stats(temp_db: str) -> None:
    await init_db()
    stats = await get_stats()
    assert stats["avg_judge_score"] == 0.0
    assert stats["judge_coverage"] == 0.0
    assert stats["judge_scored_runs"] == 0
    assert stats["judge_score_by_persona"] == {}


@pytest.mark.asyncio
async def test_old_record_without_judge_fields_reads_as_zero(
    temp_db: str,
) -> None:
    """A row inserted by the pre-judge era (before this feature) must
    still deserialize cleanly with zeroed judge fields."""
    await init_db()
    rec = _make_record(judge_parsed=False)
    await insert_evaluation(rec)
    [fetched] = await get_all_evaluations(limit=1)
    assert fetched.judge_overall_score == 0.0
    assert fetched.judge_parsed is False
    assert fetched.judge_dimensions == {}
