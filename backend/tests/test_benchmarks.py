"""
Tests for :mod:`benchmarks` — benchmark loader, answer normalization, and
F1 / exact-match grading utilities.
"""

import pytest

from benchmarks import (
    BenchmarkNotFoundError,
    exact_match,
    f1_score,
    list_benchmarks,
    load_benchmark,
    normalize_answer,
)


class TestLoadBenchmark:
    def test_default_hotpot_loads(self) -> None:
        samples = load_benchmark("hotpot")
        assert len(samples) >= 10
        # Every sample has at least one supporting paragraph and a non-empty
        # ground-truth answer — these are invariants for downstream grading.
        for s in samples:
            assert s.question
            assert s.answer
            assert s.context, f"sample {s.id} has no context paragraphs"

    def test_canonical_and_alias_resolve_to_same_file(self) -> None:
        a = load_benchmark("hotpot")
        b = load_benchmark("hotpot_curated_v1")
        assert len(a) == len(b)
        assert a[0].id == b[0].id

    def test_case_insensitive_name(self) -> None:
        a = load_benchmark("HotPot")
        assert len(a) >= 10

    def test_unknown_benchmark_raises(self) -> None:
        with pytest.raises(BenchmarkNotFoundError):
            load_benchmark("nonexistent-benchmark")

    def test_paragraphs_by_title_is_lowercase(self) -> None:
        samples = load_benchmark("hotpot")
        lookup = samples[0].paragraphs_by_title()
        for title in lookup.keys():
            assert title == title.lower()

    def test_list_benchmarks_hides_aliases(self) -> None:
        names = list_benchmarks()
        # Both 'hotpot' and 'hotpot_curated_v1' resolve to the same file;
        # list_benchmarks collapses them to a single canonical entry.
        assert "hotpot_curated_v1" in names
        assert "hotpot" not in names


class TestNormalizeAnswer:
    def test_strips_articles(self) -> None:
        assert normalize_answer("The Eiffel Tower") == "eiffel tower"
        assert normalize_answer("An apple") == "apple"
        assert normalize_answer("A dog") == "dog"

    def test_strips_punctuation(self) -> None:
        assert normalize_answer("Paris, France.") == "paris france"
        assert normalize_answer("1,000,000") == "1 000 000"

    def test_collapses_whitespace(self) -> None:
        assert normalize_answer("  hello   world  ") == "hello world"

    def test_lowercases(self) -> None:
        assert normalize_answer("TOKYO") == "tokyo"


class TestExactMatch:
    def test_normalizes_before_comparing(self) -> None:
        assert exact_match("The Eiffel Tower", "eiffel tower") is True
        assert exact_match("Paris, France.", "Paris France") is True

    def test_different_answers_dont_match(self) -> None:
        assert exact_match("Paris", "London") is False


class TestF1Score:
    def test_exact_match_scores_one(self) -> None:
        assert f1_score("Paris", "Paris") == 1.0

    def test_no_overlap_scores_zero(self) -> None:
        assert f1_score("Paris", "London") == 0.0

    def test_partial_overlap(self) -> None:
        # "steven spielberg jaws" vs "jaws" → precision 1/3, recall 1/1 → F1 0.5
        score = f1_score("Steven Spielberg Jaws", "Jaws")
        assert 0.4 < score < 0.6

    def test_both_empty_returns_zero(self) -> None:
        assert f1_score("", "") == 0.0

    def test_one_empty_returns_zero(self) -> None:
        assert f1_score("Paris", "") == 0.0
        assert f1_score("", "Paris") == 0.0
