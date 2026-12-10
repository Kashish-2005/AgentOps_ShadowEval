"""
Module: database.py
Project: AgentOps-ShadowEval

This module handles asynchronous persistence for evaluation results using SQLite.
It provides functions for database initialization, record insertion, and retrieval
with automatic serialization of complex types and strict Pydantic validation.
"""

import os
import json
import logging
from datetime import datetime, timezone
from typing import Any, AsyncGenerator
from contextlib import asynccontextmanager

import aiosqlite
from pydantic import BaseModel, Field, ConfigDict

from config import settings

# Environment configuration
DB_PATH = settings.DB_PATH

logger = logging.getLogger(__name__)


class DatabaseError(Exception):
    """Custom exception for database-related failures."""
    pass


class EvaluationRecord(BaseModel):
    """
    Pydantic model representing a persisted evaluation record.
    """
    id: int | None = None
    persona: str
    persona_display_name: str = ""
    latency_ms: float
    tokens: int
    efficiency_score: int
    success_rate: float = 0.0
    loop_detected: bool
    hallucination_risk: str
    risk_factors: list[str] = []
    tool_sequence: list[str] = []
    task_completed: bool
    notes: list[str]
    # Cost + token breakdown. Defaults keep old rows backward-compatible
    # when read: the migration backfills everything to 0 / "".
    estimated_cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    agent_provider: str = ""
    agent_model: str = ""
    # LLM-as-judge rubric score. Only populated when USE_JUDGE was on at
    # run time and the judge successfully parsed. judge_dimensions is a
    # JSON dict on disk; we materialize it here as dict[str, float].
    judge_overall_score: float = 0.0
    judge_dimensions: dict[str, float] = Field(default_factory=dict)
    judge_reasoning: str = ""
    judge_model: str = ""
    judge_cost_usd: float = 0.0
    judge_parsed: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = ConfigDict(from_attributes=True)


@asynccontextmanager
async def get_db() -> AsyncGenerator[aiosqlite.Connection, None]:
    """
    Async context manager that provides a fresh database connection.
    Connections are closed automatically after use to prevent locking issues.
    """
    conn = await aiosqlite.connect(DB_PATH)
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA busy_timeout=5000")
    try:
        yield conn
    finally:
        await conn.close()


# ── Dataset-run types ────────────────────────────────────────────────────


class DatasetRunRecord(BaseModel):
    """One benchmark run: N samples * K models, grouped under a single id."""

    id: str
    benchmark: str
    n_samples: int
    seed: int
    started_at: datetime
    completed_at: datetime | None = None
    models: list[dict[str, str]] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class DatasetSampleRecord(BaseModel):
    """One (sample x model) outcome inside a DatasetRunRecord."""

    id: int | None = None
    dataset_run_id: str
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

    model_config = ConfigDict(from_attributes=True)


class LeaderboardRow(BaseModel):
    """One row of the ranked leaderboard for a dataset run.

    ``avg_judge_score`` is the mean of only the judge-parsed samples — a
    model whose judge failed on half its runs won't be penalized with
    zeros, and the UI reads ``judge_scored`` alongside to show how many
    samples the mean came from.
    """

    model_display: str
    model: str
    provider: str
    samples: int
    avg_f1: float
    exact_matches: int
    exact_match_rate: float
    avg_latency_ms: float
    total_cost_usd: float
    total_tokens: int
    avg_judge_score: float | None
    judge_scored: int
    judge_total_cost_usd: float


async def init_db() -> None:
    """
    Initializes the database schema if the table does not exist.
    Creates the parent directory for the DB file when missing so the app
    can start cleanly even on a fresh host (outside the Docker volume path).

    Raises:
        DatabaseError: If the table creation fails.
    """
    if DB_PATH != ":memory:":
        parent = os.path.dirname(os.path.abspath(DB_PATH))
        if parent and not os.path.isdir(parent):
            try:
                os.makedirs(parent, exist_ok=True)
                logger.info(f"Created DB parent directory: {parent}")
            except OSError as e:
                raise DatabaseError(
                    f"Cannot create DB directory {parent!r}: {e}"
                )

    query = """
    CREATE TABLE IF NOT EXISTS evaluations (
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
        agent_model          TEXT    NOT NULL DEFAULT '',
        judge_overall_score  REAL    NOT NULL DEFAULT 0.0,
        judge_dimensions     TEXT    NOT NULL DEFAULT '{}',
        judge_reasoning      TEXT    NOT NULL DEFAULT '',
        judge_model          TEXT    NOT NULL DEFAULT '',
        judge_cost_usd       REAL    NOT NULL DEFAULT 0.0,
        judge_parsed         INTEGER NOT NULL DEFAULT 0
    );
    """
    # Columns added after initial schema shipped. Each tuple is
    # (name, column DDL fragment). Applied idempotently via PRAGMA so a
    # fresh install from the CREATE above and an old DB being upgraded
    # both end up identical.
    _MIGRATIONS: list[tuple[str, str]] = [
        ("estimated_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
        ("prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ("completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ("agent_provider", "TEXT NOT NULL DEFAULT ''"),
        ("agent_model", "TEXT NOT NULL DEFAULT ''"),
        ("judge_overall_score", "REAL NOT NULL DEFAULT 0.0"),
        ("judge_dimensions", "TEXT NOT NULL DEFAULT '{}'"),
        ("judge_reasoning", "TEXT NOT NULL DEFAULT ''"),
        ("judge_model", "TEXT NOT NULL DEFAULT ''"),
        ("judge_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
        ("judge_parsed", "INTEGER NOT NULL DEFAULT 0"),
    ]

    try:
        async with get_db() as db:
            await db.execute(query)
            # Backfill missing columns on an existing DB. SQLite has no
            # "ALTER TABLE ADD COLUMN IF NOT EXISTS", so we check the live
            # schema via PRAGMA and skip columns that already exist.
            async with db.execute("PRAGMA table_info(evaluations)") as cur:
                existing_cols = {row[1] async for row in cur}
            for col_name, col_ddl in _MIGRATIONS:
                if col_name not in existing_cols:
                    await db.execute(
                        f"ALTER TABLE evaluations ADD COLUMN {col_name} {col_ddl}"
                    )
                    logger.info(f"Migration: added column {col_name!r}")
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_evaluations_timestamp "
                "ON evaluations (timestamp DESC)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_evaluations_persona "
                "ON evaluations (persona)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_evaluations_agent_model "
                "ON evaluations (agent_model)"
            )

            # ── Dataset-driven benchmark tables ─────────────────────────
            # Kept separate from `evaluations` because the shape differs:
            # benchmark rows carry a sample_id, a ground-truth answer, and
            # EM / F1 columns that only make sense for a dataset run.
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_runs (
                    id            TEXT    PRIMARY KEY,
                    benchmark     TEXT    NOT NULL,
                    n_samples     INTEGER NOT NULL,
                    seed          INTEGER NOT NULL,
                    started_at    TEXT    NOT NULL,
                    completed_at  TEXT,
                    models        TEXT    NOT NULL DEFAULT '[]'
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_results (
                    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_run_id          TEXT    NOT NULL,
                    sample_id               TEXT    NOT NULL,
                    question                TEXT    NOT NULL,
                    ground_truth_answer     TEXT    NOT NULL,
                    predicted_answer        TEXT,
                    answer_f1               REAL    NOT NULL DEFAULT 0.0,
                    answer_exact_match      INTEGER NOT NULL DEFAULT 0,
                    latency_ms              REAL    NOT NULL DEFAULT 0.0,
                    tool_sequence           TEXT    NOT NULL DEFAULT '[]',
                    agent_terminated_reason TEXT    NOT NULL DEFAULT '',
                    agent_iterations        INTEGER NOT NULL DEFAULT 0,
                    agent_total_tokens      INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd      REAL    NOT NULL DEFAULT 0.0,
                    tokens_estimated        INTEGER NOT NULL DEFAULT 0,
                    judge_overall_score     REAL    NOT NULL DEFAULT 0.0,
                    judge_dimensions        TEXT    NOT NULL DEFAULT '{}',
                    judge_reasoning         TEXT    NOT NULL DEFAULT '',
                    judge_model             TEXT    NOT NULL DEFAULT '',
                    judge_cost_usd          REAL    NOT NULL DEFAULT 0.0,
                    judge_parsed            INTEGER NOT NULL DEFAULT 0,
                    judge_error             TEXT,
                    model_display           TEXT    NOT NULL DEFAULT '',
                    model                   TEXT    NOT NULL DEFAULT '',
                    provider                TEXT    NOT NULL DEFAULT '',
                    timestamp               TEXT    NOT NULL,
                    FOREIGN KEY (dataset_run_id) REFERENCES dataset_runs(id)
                )
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_dataset_results_run "
                "ON dataset_results (dataset_run_id)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_dataset_results_model "
                "ON dataset_results (model_display)"
            )
            await db.commit()
        logger.info(f"Database initialized successfully at: {DB_PATH}")
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to initialize database: {e}")


async def insert_evaluation(record: EvaluationRecord) -> int:
    """
    Inserts a single evaluation record into the database.

    Args:
        record: The EvaluationRecord model to persist.

    Returns:
        int: The primary key ID of the newly inserted row.

    Raises:
        DatabaseError: If the insertion fails.
    """
    query = """
    INSERT INTO evaluations (
        persona, persona_display_name, latency_ms, tokens, efficiency_score,
        success_rate, loop_detected, risk, risk_factors, tool_sequence,
        task_completed, notes, timestamp,
        estimated_cost_usd, prompt_tokens, completion_tokens,
        agent_provider, agent_model,
        judge_overall_score, judge_dimensions, judge_reasoning,
        judge_model, judge_cost_usd, judge_parsed
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    try:
        async with get_db() as db:
            cursor = await db.execute(
                query,
                (
                    record.persona,
                    record.persona_display_name,
                    record.latency_ms,
                    record.tokens,
                    record.efficiency_score,
                    record.success_rate,
                    1 if record.loop_detected else 0,
                    record.hallucination_risk,
                    json.dumps(record.risk_factors),
                    json.dumps(record.tool_sequence),
                    1 if record.task_completed else 0,
                    json.dumps(record.notes),
                    record.timestamp.isoformat(),
                    record.estimated_cost_usd,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.agent_provider,
                    record.agent_model,
                    record.judge_overall_score,
                    json.dumps(record.judge_dimensions),
                    record.judge_reasoning,
                    record.judge_model,
                    record.judge_cost_usd,
                    1 if record.judge_parsed else 0,
                ),
            )
            await db.commit()
            return cursor.lastrowid or 0
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to insert record: {e}")


def _map_row_to_record(row: aiosqlite.Row) -> EvaluationRecord:
    """Helper to convert a sqlite3.Row into an EvaluationRecord.

    Reads the cost/token/provider columns via ``row.keys()`` guards so very
    old rows persisted before the migration (hypothetically) would still
    deserialize as 0 / "". After the migration these should always be
    present, but the defensive read costs nothing.
    """
    keys = set(row.keys())

    def _get(key: str, default: Any) -> Any:
        return row[key] if key in keys else default

    raw_judge_dims = _get("judge_dimensions", "{}") or "{}"
    try:
        judge_dims = json.loads(raw_judge_dims)
        if not isinstance(judge_dims, dict):
            judge_dims = {}
    except (json.JSONDecodeError, TypeError):
        judge_dims = {}

    return EvaluationRecord(
        id=row["id"],
        persona=row["persona"],
        persona_display_name=row["persona_display_name"],
        latency_ms=row["latency_ms"],
        tokens=row["tokens"],
        efficiency_score=row["efficiency_score"],
        success_rate=row["success_rate"],
        loop_detected=bool(row["loop_detected"]),
        hallucination_risk=row["risk"],
        risk_factors=json.loads(row["risk_factors"]),
        tool_sequence=json.loads(row["tool_sequence"]),
        task_completed=bool(row["task_completed"]),
        notes=json.loads(row["notes"]),
        estimated_cost_usd=float(_get("estimated_cost_usd", 0.0) or 0.0),
        prompt_tokens=int(_get("prompt_tokens", 0) or 0),
        completion_tokens=int(_get("completion_tokens", 0) or 0),
        agent_provider=_get("agent_provider", "") or "",
        agent_model=_get("agent_model", "") or "",
        judge_overall_score=float(_get("judge_overall_score", 0.0) or 0.0),
        judge_dimensions=judge_dims,
        judge_reasoning=_get("judge_reasoning", "") or "",
        judge_model=_get("judge_model", "") or "",
        judge_cost_usd=float(_get("judge_cost_usd", 0.0) or 0.0),
        judge_parsed=bool(_get("judge_parsed", 0) or 0),
        timestamp=datetime.fromisoformat(row["timestamp"]),
    )


async def get_all_evaluations(limit: int = 100) -> list[EvaluationRecord]:
    """
    Retrieves the most recent evaluation records.

    Args:
        limit: Maximum number of records to return.

    Returns:
        list[EvaluationRecord]: List of validated records.
    """
    query = "SELECT * FROM evaluations ORDER BY timestamp DESC LIMIT ?"
    try:
        async with get_db() as db:
            async with db.execute(query, (limit,)) as cursor:
                rows = await cursor.fetchall()
                return [_map_row_to_record(row) for row in rows]
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to fetch evaluations: {e}")


async def get_evaluations_by_persona(
    persona: str,
    limit: int = 50,
) -> list[EvaluationRecord]:
    """
    Filters evaluation records by persona name.

    Args:
        persona: The persona name to filter by.
        limit: Maximum number of records to return.

    Returns:
        list[EvaluationRecord]: List of matching records.
    """
    query = "SELECT * FROM evaluations WHERE persona = ? ORDER BY timestamp DESC LIMIT ?"
    try:
        async with get_db() as db:
            async with db.execute(query, (persona, limit)) as cursor:
                rows = await cursor.fetchall()
                return [_map_row_to_record(row) for row in rows]
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to fetch evaluations for persona '{persona}': {e}")


async def delete_evaluation(record_id: int) -> bool:
    """
    Deletes an evaluation record by its unique ID.

    Args:
        record_id: The ID of the record to delete.

    Returns:
        bool: True if a row was deleted, False otherwise.
    """
    query = "DELETE FROM evaluations WHERE id = ?"
    try:
        async with get_db() as db:
            cursor = await db.execute(query, (record_id,))
            await db.commit()
            return cursor.rowcount > 0
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to delete record {record_id}: {e}")


# ── Dataset-run CRUD ─────────────────────────────────────────────────────


async def insert_dataset_run(record: DatasetRunRecord) -> str:
    """Create the parent row for a benchmark run and return its id.

    ``models`` is serialized as JSON because the leaderboard roster varies
    per run and binding it as a column list would freeze the schema to
    whatever provider lineup existed when the table was created.
    """
    query = """
    INSERT INTO dataset_runs (id, benchmark, n_samples, seed, started_at, completed_at, models)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    try:
        async with get_db() as db:
            await db.execute(
                query,
                (
                    record.id,
                    record.benchmark,
                    record.n_samples,
                    record.seed,
                    record.started_at.isoformat(),
                    record.completed_at.isoformat() if record.completed_at else None,
                    json.dumps(record.models),
                ),
            )
            await db.commit()
        return record.id
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to insert dataset run: {e}")


async def finalize_dataset_run(run_id: str, completed_at: datetime) -> None:
    """Stamp a dataset_runs row with its completion time."""
    try:
        async with get_db() as db:
            await db.execute(
                "UPDATE dataset_runs SET completed_at = ? WHERE id = ?",
                (completed_at.isoformat(), run_id),
            )
            await db.commit()
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to finalize dataset run: {e}")


async def insert_dataset_result(record: DatasetSampleRecord) -> int:
    """Persist one (sample x model) outcome under a dataset run."""
    query = """
    INSERT INTO dataset_results (
        dataset_run_id, sample_id, question, ground_truth_answer,
        predicted_answer, answer_f1, answer_exact_match,
        latency_ms, tool_sequence,
        agent_terminated_reason, agent_iterations, agent_total_tokens,
        estimated_cost_usd, tokens_estimated,
        judge_overall_score, judge_dimensions, judge_reasoning,
        judge_model, judge_cost_usd, judge_parsed, judge_error,
        model_display, model, provider, timestamp
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    try:
        async with get_db() as db:
            cursor = await db.execute(
                query,
                (
                    record.dataset_run_id,
                    record.sample_id,
                    record.question,
                    record.ground_truth_answer,
                    record.predicted_answer,
                    record.answer_f1,
                    1 if record.answer_exact_match else 0,
                    record.latency_ms,
                    json.dumps(record.tool_sequence),
                    record.agent_terminated_reason,
                    record.agent_iterations,
                    record.agent_total_tokens,
                    record.estimated_cost_usd,
                    1 if record.tokens_estimated else 0,
                    record.judge_overall_score,
                    json.dumps(record.judge_dimensions),
                    record.judge_reasoning,
                    record.judge_model,
                    record.judge_cost_usd,
                    1 if record.judge_parsed else 0,
                    record.judge_error,
                    record.model_display,
                    record.model,
                    record.provider,
                    record.timestamp.isoformat(),
                ),
            )
            await db.commit()
            return cursor.lastrowid or 0
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to insert dataset result: {e}")


async def list_dataset_runs(limit: int = 50) -> list[DatasetRunRecord]:
    """List the most recent dataset runs, newest first."""
    try:
        async with get_db() as db:
            async with db.execute(
                "SELECT * FROM dataset_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ) as cursor:
                rows = await cursor.fetchall()
                out: list[DatasetRunRecord] = []
                for row in rows:
                    out.append(
                        DatasetRunRecord(
                            id=row["id"],
                            benchmark=row["benchmark"],
                            n_samples=row["n_samples"],
                            seed=row["seed"],
                            started_at=datetime.fromisoformat(row["started_at"]),
                            completed_at=(
                                datetime.fromisoformat(row["completed_at"])
                                if row["completed_at"]
                                else None
                            ),
                            models=json.loads(row["models"]),
                        )
                    )
                return out
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to list dataset runs: {e}")


async def get_dataset_run(run_id: str) -> DatasetRunRecord | None:
    try:
        async with get_db() as db:
            async with db.execute(
                "SELECT * FROM dataset_runs WHERE id = ?", (run_id,)
            ) as cursor:
                row = await cursor.fetchone()
                if row is None:
                    return None
                return DatasetRunRecord(
                    id=row["id"],
                    benchmark=row["benchmark"],
                    n_samples=row["n_samples"],
                    seed=row["seed"],
                    started_at=datetime.fromisoformat(row["started_at"]),
                    completed_at=(
                        datetime.fromisoformat(row["completed_at"])
                        if row["completed_at"]
                        else None
                    ),
                    models=json.loads(row["models"]),
                )
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to fetch dataset run: {e}")


async def get_leaderboard(run_id: str) -> list[LeaderboardRow]:
    """Aggregate per-model metrics for a dataset run, ranked for display.

    Ordering: highest F1 wins, cost breaks ties (cheaper better) — matches
    how a human would read the table. ``avg_judge_score`` reads NULL back
    as Python None when no sample for that model had a parsed judge score,
    so the UI can show an em-dash rather than a misleading 0.0.
    """
    query = """
    SELECT
        model_display,
        model,
        provider,
        COUNT(*) AS samples,
        AVG(answer_f1) AS avg_f1,
        SUM(answer_exact_match) AS exact_matches,
        AVG(latency_ms) AS avg_latency_ms,
        SUM(estimated_cost_usd) AS total_cost_usd,
        SUM(agent_total_tokens) AS total_tokens,
        AVG(CASE WHEN judge_parsed = 1 THEN judge_overall_score END) AS avg_judge_score,
        SUM(judge_parsed) AS judge_scored,
        SUM(judge_cost_usd) AS judge_total_cost_usd
    FROM dataset_results
    WHERE dataset_run_id = ?
    GROUP BY model_display, model, provider
    ORDER BY avg_f1 DESC, total_cost_usd ASC
    """
    try:
        async with get_db() as db:
            async with db.execute(query, (run_id,)) as cursor:
                rows = await cursor.fetchall()
                out: list[LeaderboardRow] = []
                for row in rows:
                    samples = int(row["samples"] or 0)
                    exact = int(row["exact_matches"] or 0)
                    out.append(
                        LeaderboardRow(
                            model_display=row["model_display"],
                            model=row["model"],
                            provider=row["provider"],
                            samples=samples,
                            avg_f1=round(float(row["avg_f1"] or 0.0), 4),
                            exact_matches=exact,
                            exact_match_rate=(
                                round(exact / samples, 4) if samples else 0.0
                            ),
                            avg_latency_ms=round(
                                float(row["avg_latency_ms"] or 0.0), 2
                            ),
                            total_cost_usd=round(
                                float(row["total_cost_usd"] or 0.0), 6
                            ),
                            total_tokens=int(row["total_tokens"] or 0),
                            avg_judge_score=(
                                round(float(row["avg_judge_score"]), 2)
                                if row["avg_judge_score"] is not None
                                else None
                            ),
                            judge_scored=int(row["judge_scored"] or 0),
                            judge_total_cost_usd=round(
                                float(row["judge_total_cost_usd"] or 0.0), 6
                            ),
                        )
                    )
                return out
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to build leaderboard: {e}")


async def get_stats() -> dict[str, Any]:
    """
    Returns aggregate dashboard statistics.
    """
    try:
        async with get_db() as db:
            # Total runs
            async with db.execute("SELECT COUNT(*) as count FROM evaluations") as cur:
                row = await cur.fetchone()
                total = row["count"] if row else 0

            if total == 0:
                return {
                    "total_runs": 0,
                    "avg_efficiency": 0.0,
                    "avg_latency_ms": 0.0,
                    "loop_detection_rate": 0.0,
                    "risk_distribution": {"low": 0, "medium": 0, "high": 0},
                    "runs_by_persona": {},
                    "total_cost_usd": 0.0,
                    "avg_cost_per_run_usd": 0.0,
                    "total_tokens": 0,
                    "cost_by_persona": {},
                    "cost_by_model": {},
                    "avg_judge_score": 0.0,
                    "judge_coverage": 0.0,
                    "judge_scored_runs": 0,
                    "judge_total_cost_usd": 0.0,
                    "judge_score_by_persona": {},
                }

            # Averages
            async with db.execute(
                "SELECT AVG(efficiency_score) as avg_eff, AVG(latency_ms) as avg_lat FROM evaluations"
            ) as cur:
                row = await cur.fetchone()
                avg_eff = round(row["avg_eff"] or 0.0, 2)
                avg_lat = round(row["avg_lat"] or 0.0, 2)

            # Loop detection rate
            async with db.execute(
                "SELECT COUNT(*) as count FROM evaluations WHERE loop_detected = 1"
            ) as cur:
                row = await cur.fetchone()
                loop_count = row["count"] if row else 0

            # Risk distribution
            async with db.execute(
                "SELECT risk, COUNT(*) as count FROM evaluations GROUP BY risk"
            ) as cur:
                rows = await cur.fetchall()
                risk_dist: dict[str, int] = {"low": 0, "medium": 0, "high": 0}
                for r in rows:
                    risk_dist[r["risk"]] = r["count"]

            # Runs by persona
            async with db.execute(
                "SELECT persona, COUNT(*) as count FROM evaluations GROUP BY persona"
            ) as cur:
                rows = await cur.fetchall()
                runs_by_persona = {r["persona"]: r["count"] for r in rows}

            # Cost + token aggregates. SUM returns NULL on empty filter;
            # coalesce to 0 so the JSON never contains None.
            async with db.execute(
                "SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost, "
                "       COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens "
                "FROM evaluations"
            ) as cur:
                row = await cur.fetchone()
                total_cost = float(row["total_cost"] or 0.0)
                total_tokens = int(row["total_tokens"] or 0)

            async with db.execute(
                "SELECT persona, COALESCE(SUM(estimated_cost_usd), 0.0) AS cost "
                "FROM evaluations GROUP BY persona"
            ) as cur:
                cost_by_persona = {
                    r["persona"]: round(float(r["cost"] or 0.0), 6)
                    async for r in cur
                }

            async with db.execute(
                "SELECT COALESCE(NULLIF(agent_model, ''), 'simulator') AS model, "
                "       COALESCE(SUM(estimated_cost_usd), 0.0) AS cost "
                "FROM evaluations GROUP BY model"
            ) as cur:
                cost_by_model = {
                    r["model"]: round(float(r["cost"] or 0.0), 6)
                    async for r in cur
                }

            # Judge aggregates. judge_parsed=1 marks the subset of rows whose
            # rubric score is trustworthy; averaging across unparsed rows
            # would pull the mean to zero and hide real behavior.
            async with db.execute(
                "SELECT COUNT(*) AS n, "
                "       COALESCE(AVG(judge_overall_score), 0.0) AS avg_score, "
                "       COALESCE(SUM(judge_cost_usd), 0.0) AS judge_cost "
                "FROM evaluations WHERE judge_parsed = 1"
            ) as cur:
                row = await cur.fetchone()
                scored_runs = int(row["n"] or 0)
                avg_judge = float(row["avg_score"] or 0.0)
                judge_total_cost = float(row["judge_cost"] or 0.0)

            async with db.execute(
                "SELECT persona, AVG(judge_overall_score) AS avg_score "
                "FROM evaluations WHERE judge_parsed = 1 GROUP BY persona"
            ) as cur:
                judge_score_by_persona = {
                    r["persona"]: round(float(r["avg_score"] or 0.0), 2)
                    async for r in cur
                }

            return {
                "total_runs": total,
                "avg_efficiency": avg_eff,
                "avg_latency_ms": avg_lat,
                "loop_detection_rate": round(loop_count / total, 3) if total > 0 else 0.0,
                "risk_distribution": risk_dist,
                "runs_by_persona": runs_by_persona,
                "total_cost_usd": round(total_cost, 6),
                "avg_cost_per_run_usd": round(total_cost / total, 6) if total else 0.0,
                "total_tokens": total_tokens,
                "cost_by_persona": cost_by_persona,
                "cost_by_model": cost_by_model,
                "avg_judge_score": round(avg_judge, 2),
                "judge_coverage": round(scored_runs / total, 3) if total else 0.0,
                "judge_scored_runs": scored_runs,
                "judge_total_cost_usd": round(judge_total_cost, 6),
                "judge_score_by_persona": judge_score_by_persona,
            }
    except aiosqlite.Error as e:
        raise DatabaseError(f"Failed to fetch stats: {e}")