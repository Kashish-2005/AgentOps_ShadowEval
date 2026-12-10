"""
Tests for the dataset-driven benchmark runner and leaderboard aggregation.

Uses a stub provider that answers questions deterministically so one test
doesn't need a real API key. Stub responses are tuned to produce a spread
of F1 scores across the three models so the leaderboard ordering is
verifiable.
"""

from __future__ import annotations

import pytest

from benchmarks import BenchmarkSample, WikiParagraph
from database import (
    DatasetRunRecord,
    DatasetSampleRecord,
    finalize_dataset_run,
    get_dataset_run,
    get_leaderboard,
    init_db,
    insert_dataset_result,
    insert_dataset_run,
    list_dataset_runs,
)
from datetime import datetime, timezone
from llm_providers import (
    ChatMessage,
    ChatResponse,
    LLMProvider,
    ModelSpec,
)
from traffic_engine import (
    DatasetSampleResult,
    parse_model_specs,
    run_benchmark_sample,
)


# ── Stub provider ───────────────────────────────────────────────────────────


class StubProvider(LLMProvider):
    """Returns a scripted final answer; records nothing to the wire.

    Used to make the dataset runner path testable without depending on
    Groq or HuggingFace. The ``answer`` is returned verbatim as the
    model's content on the first call.
    """

    name = "stub"
    supports_native_tools = True

    def __init__(self, model: str, answer: str) -> None:
        self.model = model
        self._answer = answer

    async def chat(
        self,
        messages,
        tools=None,
        max_tokens=512,
        temperature=0.2,
        timeout_seconds=20,
    ) -> ChatResponse:
        return ChatResponse(
            content=self._answer,
            tool_calls=[],
            finish_reason="stop",
            prompt_tokens=50,
            completion_tokens=15,
            total_tokens=65,
            model=self.model,
            provider=self.name,
        )


@pytest.fixture
def simple_sample() -> BenchmarkSample:
    return BenchmarkSample(
        id="test01",
        question="What is the capital of Japan?",
        answer="Tokyo",
        type="bridge",
        supporting_titles=("Japan",),
        context=(
            WikiParagraph(
                title="Japan",
                text=(
                    "Japan is an island country in East Asia. Its capital "
                    "and largest city is Tokyo."
                ),
            ),
        ),
    )


@pytest.fixture(autouse=True)
async def _isolated_db(tmp_path, monkeypatch):
    """Point the DB at a fresh file per test."""
    db_file = tmp_path / "test_dataset.db"
    monkeypatch.setattr("database.DB_PATH", str(db_file))
    await init_db()


# ── parse_model_specs ──────────────────────────────────────────────────────


class TestParseModelSpecs:
    def test_basic_three_part(self) -> None:
        specs = parse_model_specs(["groq:llama-3.3-70b:llama-70b"])
        assert len(specs) == 1
        assert specs[0].provider == "groq"
        assert specs[0].model == "llama-3.3-70b"
        assert specs[0].display_name == "llama-70b"

    def test_two_part_defaults_display_to_model(self) -> None:
        specs = parse_model_specs(["groq:llama-3.3-70b"])
        assert specs[0].display_name == "llama-3.3-70b"

    def test_skips_blank_and_malformed(self) -> None:
        specs = parse_model_specs([
            "",
            "   ",
            "groq:",
            ":llama",
            "groq:llama-3.3-70b",
        ])
        assert len(specs) == 1
        assert specs[0].model == "llama-3.3-70b"

    def test_whitespace_in_parts_stripped(self) -> None:
        specs = parse_model_specs(["  groq  :  llama  :  display  "])
        assert specs[0].provider == "groq"
        assert specs[0].model == "llama"
        assert specs[0].display_name == "display"


# ── run_benchmark_sample ───────────────────────────────────────────────────


class TestRunBenchmarkSample:
    @pytest.mark.asyncio
    async def test_perfect_answer_scores_one(
        self, monkeypatch, simple_sample
    ) -> None:
        def _build(spec):
            return StubProvider(spec.model, "Tokyo")

        monkeypatch.setattr("traffic_engine.build_provider", _build)
        spec = ModelSpec(provider="stub", model="perfect", display_name="perfect")
        result = await run_benchmark_sample(simple_sample, spec)
        assert result.answer_exact_match is True
        assert result.answer_f1 == 1.0
        assert result.predicted_answer == "Tokyo"
        assert result.model_display == "perfect"

    @pytest.mark.asyncio
    async def test_wrong_answer_scores_zero(
        self, monkeypatch, simple_sample
    ) -> None:
        def _build(spec):
            return StubProvider(spec.model, "Paris")

        monkeypatch.setattr("traffic_engine.build_provider", _build)
        spec = ModelSpec(provider="stub", model="wrong")
        result = await run_benchmark_sample(simple_sample, spec)
        assert result.answer_exact_match is False
        assert result.answer_f1 == 0.0

    @pytest.mark.asyncio
    async def test_partial_overlap_scores_between_zero_and_one(
        self, monkeypatch, simple_sample
    ) -> None:
        def _build(spec):
            return StubProvider(
                spec.model, "The capital is Tokyo, in Japan."
            )

        monkeypatch.setattr("traffic_engine.build_provider", _build)
        spec = ModelSpec(provider="stub", model="verbose")
        result = await run_benchmark_sample(simple_sample, spec)
        # "the capital is tokyo in japan" vs "tokyo" — F1 is partial.
        assert 0.0 < result.answer_f1 < 1.0
        # Exact-match is false because the normalized strings don't match.
        assert result.answer_exact_match is False

    @pytest.mark.asyncio
    async def test_provider_error_returns_skipped_row(
        self, monkeypatch, simple_sample
    ) -> None:
        from llm_providers import ProviderError

        def _build(spec):
            raise ProviderError("no api key")

        monkeypatch.setattr("traffic_engine.build_provider", _build)
        spec = ModelSpec(provider="stub", model="broken", display_name="broken")
        result = await run_benchmark_sample(simple_sample, spec)
        assert result.predicted_answer is None
        assert result.answer_f1 == 0.0
        assert result.agent_terminated_reason == "provider_error"
        assert result.judge_error is not None
        assert result.model_display == "broken"


# ── Leaderboard aggregation ────────────────────────────────────────────────


def _mk_sample_record(
    run_id: str,
    sample_id: str,
    model_display: str,
    model: str,
    *,
    f1: float,
    em: bool,
    cost: float,
    latency: float,
    judge_parsed: bool = False,
    judge_score: float = 0.0,
) -> DatasetSampleRecord:
    return DatasetSampleRecord(
        dataset_run_id=run_id,
        sample_id=sample_id,
        question="q",
        ground_truth_answer="gt",
        predicted_answer="p",
        answer_f1=f1,
        answer_exact_match=em,
        latency_ms=latency,
        estimated_cost_usd=cost,
        agent_total_tokens=100,
        judge_overall_score=judge_score,
        judge_parsed=judge_parsed,
        model_display=model_display,
        model=model,
        provider="stub",
    )


@pytest.mark.asyncio
async def test_leaderboard_ranks_highest_f1_first() -> None:
    run_id = "ds_test"
    now = datetime.now(timezone.utc)
    await insert_dataset_run(
        DatasetRunRecord(
            id=run_id,
            benchmark="hotpot",
            n_samples=3,
            seed=42,
            started_at=now,
            models=[],
        )
    )
    # Three models, three samples each. Alpha averages 0.9, Bravo 0.5,
    # Charlie 0.2. Leaderboard order should be alpha → bravo → charlie.
    for i, (display, model, f1) in enumerate([
        ("alpha", "m-alpha", 0.9),
        ("bravo", "m-bravo", 0.5),
        ("charlie", "m-charlie", 0.2),
    ]):
        for s in range(3):
            await insert_dataset_result(
                _mk_sample_record(
                    run_id, f"s{s}", display, model,
                    f1=f1, em=(f1 == 0.9), cost=0.001, latency=200.0,
                )
            )

    board = await get_leaderboard(run_id)
    assert len(board) == 3
    assert [r.model_display for r in board] == ["alpha", "bravo", "charlie"]
    assert board[0].avg_f1 == pytest.approx(0.9)
    assert board[0].exact_matches == 3
    assert board[0].exact_match_rate == pytest.approx(1.0)
    assert board[2].exact_matches == 0


@pytest.mark.asyncio
async def test_leaderboard_cost_breaks_f1_tie() -> None:
    """Two models tied on F1 — cheaper one should rank first."""
    run_id = "ds_tie"
    now = datetime.now(timezone.utc)
    await insert_dataset_run(
        DatasetRunRecord(
            id=run_id, benchmark="hotpot", n_samples=1, seed=0,
            started_at=now, models=[],
        )
    )
    await insert_dataset_result(_mk_sample_record(
        run_id, "s1", "expensive", "m1", f1=0.5, em=False, cost=0.05, latency=100,
    ))
    await insert_dataset_result(_mk_sample_record(
        run_id, "s1", "cheap", "m2", f1=0.5, em=False, cost=0.001, latency=100,
    ))
    board = await get_leaderboard(run_id)
    assert board[0].model_display == "cheap"
    assert board[1].model_display == "expensive"


@pytest.mark.asyncio
async def test_leaderboard_judge_score_null_when_unparsed() -> None:
    """A model with no judge-parsed rows shows null, not 0.0 — the UI
    needs to know the mean came from zero samples so it can render '—'."""
    run_id = "ds_judge"
    now = datetime.now(timezone.utc)
    await insert_dataset_run(DatasetRunRecord(
        id=run_id, benchmark="hotpot", n_samples=2, seed=0,
        started_at=now, models=[],
    ))
    await insert_dataset_result(_mk_sample_record(
        run_id, "s1", "nojudge", "m", f1=0.5, em=False, cost=0.001, latency=100,
        judge_parsed=False, judge_score=0.0,
    ))
    await insert_dataset_result(_mk_sample_record(
        run_id, "s2", "nojudge", "m", f1=0.5, em=False, cost=0.001, latency=100,
        judge_parsed=False, judge_score=0.0,
    ))
    board = await get_leaderboard(run_id)
    assert board[0].avg_judge_score is None
    assert board[0].judge_scored == 0


@pytest.mark.asyncio
async def test_leaderboard_judge_score_averages_parsed_only() -> None:
    run_id = "ds_partial"
    now = datetime.now(timezone.utc)
    await insert_dataset_run(DatasetRunRecord(
        id=run_id, benchmark="hotpot", n_samples=3, seed=0,
        started_at=now, models=[],
    ))
    # 2 parsed (scores 8, 6) + 1 unparsed. Avg should be 7.0, not 4.67.
    await insert_dataset_result(_mk_sample_record(
        run_id, "s1", "m", "m", f1=0.5, em=False, cost=0.001, latency=100,
        judge_parsed=True, judge_score=8.0,
    ))
    await insert_dataset_result(_mk_sample_record(
        run_id, "s2", "m", "m", f1=0.5, em=False, cost=0.001, latency=100,
        judge_parsed=True, judge_score=6.0,
    ))
    await insert_dataset_result(_mk_sample_record(
        run_id, "s3", "m", "m", f1=0.5, em=False, cost=0.001, latency=100,
        judge_parsed=False, judge_score=0.0,
    ))
    board = await get_leaderboard(run_id)
    assert board[0].avg_judge_score == pytest.approx(7.0)
    assert board[0].judge_scored == 2


@pytest.mark.asyncio
async def test_dataset_run_lifecycle() -> None:
    now = datetime.now(timezone.utc)
    await insert_dataset_run(DatasetRunRecord(
        id="ds_lifecycle", benchmark="hotpot", n_samples=5, seed=7,
        started_at=now, models=[{"provider": "groq", "model": "x"}],
    ))

    # Not yet finalized
    parent = await get_dataset_run("ds_lifecycle")
    assert parent is not None
    assert parent.completed_at is None
    assert parent.models[0]["model"] == "x"

    # Finalize and reread
    finished = datetime.now(timezone.utc)
    await finalize_dataset_run("ds_lifecycle", finished)
    parent = await get_dataset_run("ds_lifecycle")
    assert parent is not None
    assert parent.completed_at is not None

    runs = await list_dataset_runs()
    assert any(r.id == "ds_lifecycle" for r in runs)


@pytest.mark.asyncio
async def test_get_dataset_run_unknown_returns_none() -> None:
    assert await get_dataset_run("does-not-exist") is None


@pytest.mark.asyncio
async def test_empty_leaderboard_returns_empty_list() -> None:
    assert await get_leaderboard("nonexistent-run") == []
