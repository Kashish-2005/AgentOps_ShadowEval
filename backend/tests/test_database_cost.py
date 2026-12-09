"""Tests for cost + token persistence and the migration.

Covers:
- Fresh-schema init creates every cost/token column.
- Pre-existing table missing the new columns gets them added idempotently.
- insert_evaluation round-trips the new fields.
- get_stats computes total_cost, total_tokens, cost_by_persona, cost_by_model.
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
    """Point the module at a fresh SQLite file for this test."""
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
    cost: float = 0.0,
    prompt: int = 0,
    completion: int = 0,
    model: str = "",
    provider: str = "",
) -> EvaluationRecord:
    return EvaluationRecord(
        persona=persona,
        persona_display_name=persona.replace("_", " ").title(),
        latency_ms=100.0,
        tokens=prompt + completion,
        efficiency_score=7,
        success_rate=1.0,
        loop_detected=False,
        hallucination_risk="low",
        risk_factors=[],
        tool_sequence=["query_database"],
        task_completed=True,
        notes=["ok"],
        estimated_cost_usd=cost,
        prompt_tokens=prompt,
        completion_tokens=completion,
        agent_provider=provider,
        agent_model=model,
        timestamp=datetime.now(timezone.utc),
    )


@pytest.mark.asyncio
async def test_fresh_schema_has_all_cost_columns(temp_db: str) -> None:
    await init_db()
    async with aiosqlite.connect(temp_db) as db:
        async with db.execute("PRAGMA table_info(evaluations)") as cur:
            cols = {row[1] async for row in cur}
    for col in (
        "estimated_cost_usd",
        "prompt_tokens",
        "completion_tokens",
        "agent_provider",
        "agent_model",
    ):
        assert col in cols, f"missing column {col!r}"


@pytest.mark.asyncio
async def test_migration_adds_missing_columns_idempotently(
    temp_db: str,
) -> None:
    # Simulate an old database from before the cost/token columns existed.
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
                timestamp            TEXT    NOT NULL
            )
            """
        )
        await db.commit()

    # Run the migration twice; the second call should be a no-op.
    await init_db()
    await init_db()

    async with aiosqlite.connect(temp_db) as db:
        async with db.execute("PRAGMA table_info(evaluations)") as cur:
            cols = {row[1] async for row in cur}
    assert "estimated_cost_usd" in cols
    assert "agent_model" in cols


@pytest.mark.asyncio
async def test_insert_round_trips_cost_and_tokens(temp_db: str) -> None:
    await init_db()
    rec = _make_record(
        cost=0.12345,
        prompt=1500,
        completion=300,
        model="gpt-4o-mini",
        provider="openai",
    )
    await insert_evaluation(rec)
    [fetched] = await get_all_evaluations(limit=1)
    assert fetched.estimated_cost_usd == 0.12345
    assert fetched.prompt_tokens == 1500
    assert fetched.completion_tokens == 300
    assert fetched.agent_model == "gpt-4o-mini"
    assert fetched.agent_provider == "openai"


@pytest.mark.asyncio
async def test_get_stats_aggregates_cost(temp_db: str) -> None:
    await init_db()
    await insert_evaluation(
        _make_record(persona="power_user", cost=0.30, prompt=1000, model="gpt-4o-mini")
    )
    await insert_evaluation(
        _make_record(persona="power_user", cost=0.70, prompt=2000, model="gpt-4o-mini")
    )
    await insert_evaluation(
        _make_record(
            persona="skeptical_auditor",
            cost=0.05,
            completion=500,
            model="llama-3.3-70b-versatile",
        )
    )

    stats = await get_stats()

    assert stats["total_runs"] == 3
    assert stats["total_cost_usd"] == 1.05
    assert stats["avg_cost_per_run_usd"] == 0.35
    assert stats["total_tokens"] == 3500
    assert stats["cost_by_persona"]["power_user"] == 1.0
    assert stats["cost_by_persona"]["skeptical_auditor"] == 0.05
    assert stats["cost_by_model"]["gpt-4o-mini"] == 1.0
    assert stats["cost_by_model"]["llama-3.3-70b-versatile"] == 0.05


@pytest.mark.asyncio
async def test_empty_db_returns_zero_cost(temp_db: str) -> None:
    await init_db()
    stats = await get_stats()
    assert stats["total_cost_usd"] == 0.0
    assert stats["total_tokens"] == 0
    assert stats["cost_by_persona"] == {}
    assert stats["cost_by_model"] == {}
