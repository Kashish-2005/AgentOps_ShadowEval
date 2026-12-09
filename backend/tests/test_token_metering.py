"""Tests for token counting + cost estimation.

Covers:
- :func:`count_tokens` — tiktoken happy path, empty string, fallback to the
  default encoding for non-OpenAI models, char-based heuristic when
  tiktoken is monkeypatched to raise.
- :func:`count_message_tokens` — per-message overhead, tool-call payloads,
  reply priming.
- :func:`estimate_cost_usd` — known model, unknown model fallback,
  zero-token zero-cost, negative-token guard, Groq free-tier $0, Haiku rate.
- :data:`PRICING` — spot-checks of a couple of rates and lowercase keys.
"""

from __future__ import annotations

import pytest

from token_metering import (
    PRICING,
    ModelPricing,
    count_message_tokens,
    count_tokens,
    estimate_cost_usd,
    get_pricing,
    is_known_model,
)


class TestCountTokens:
    def test_empty_string_is_zero(self) -> None:
        assert count_tokens("") == 0

    def test_counts_simple_english(self) -> None:
        # "hello world" → 2 tokens with cl100k_base
        assert count_tokens("hello world") == 2

    def test_longer_text_scales_monotonically(self) -> None:
        short = count_tokens("hello world")
        long = count_tokens("hello world " * 100)
        assert long > short
        assert long > 50

    def test_unknown_model_falls_back_to_default_encoding(self) -> None:
        # Llama family isn't in tiktoken's model registry; should still return
        # a positive count via the cl100k_base fallback.
        n = count_tokens("hello world", model="llama-3.3-70b-versatile")
        assert n > 0

    def test_tiktoken_exception_falls_back_to_char_estimate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import token_metering as tm

        def _boom(_m: str) -> None:
            raise RuntimeError("encoding files unavailable")

        # Patch the LRU-cached helper so count_tokens hits the fallback.
        monkeypatch.setattr(tm, "_get_encoding", _boom)
        # ~16 chars / 4 ≈ 4 tokens via the char heuristic.
        assert count_tokens("hello world xxxx", model="anything") == 4

    def test_special_tokens_are_treated_as_text(self) -> None:
        # ``<|endoftext|>`` would raise with the default disallowed_special
        # setting; we pass ``disallowed_special=()`` so it tokenizes as text.
        assert count_tokens("<|endoftext|>") > 0


class TestCountMessageTokens:
    def test_single_message_has_overhead(self) -> None:
        # "hello" is 1 token. Expected: 1 (content) + 4 (per-message) + 2
        # (reply priming) = 7.
        n = count_message_tokens([{"role": "user", "content": "hello"}])
        assert n == 7

    def test_scales_with_message_count(self) -> None:
        one = count_message_tokens([{"role": "user", "content": "hi"}])
        three = count_message_tokens(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "hi"},
            ]
        )
        assert three > one * 2  # per-message overhead is real

    def test_tool_calls_count_towards_total(self) -> None:
        plain = count_message_tokens(
            [{"role": "assistant", "content": "x"}]
        )
        with_tools = count_message_tokens(
            [
                {
                    "role": "assistant",
                    "content": "x",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "query_database",
                                "arguments": '{"table": "users"}',
                            }
                        }
                    ],
                }
            ]
        )
        assert with_tools > plain

    def test_tool_name_counts(self) -> None:
        plain = count_message_tokens(
            [{"role": "tool", "content": "ok"}]
        )
        named = count_message_tokens(
            [{"role": "tool", "content": "ok", "name": "query_database"}]
        )
        assert named > plain

    def test_none_content_does_not_crash(self) -> None:
        # Agent emits assistant messages with content=None when only
        # tool_calls are present — don't explode.
        n = count_message_tokens([{"role": "assistant", "content": None}])
        assert n > 0


class TestEstimateCostUsd:
    def test_known_model_computes_real_rate(self) -> None:
        # gpt-4o-mini: $0.15/M prompt, $0.60/M completion
        # 1M prompt + 1M completion = $0.15 + $0.60 = $0.75
        assert estimate_cost_usd(1_000_000, 1_000_000, "gpt-4o-mini") == 0.75

    def test_case_insensitive_lookup(self) -> None:
        a = estimate_cost_usd(1000, 1000, "GPT-4O-MINI")
        b = estimate_cost_usd(1000, 1000, "gpt-4o-mini")
        assert a == b

    def test_unknown_model_uses_fallback_rate(self) -> None:
        # Unknown providers must never silently report $0.
        cost = estimate_cost_usd(1_000_000, 0, "some-made-up-model")
        assert cost > 0

    def test_zero_tokens_zero_cost(self) -> None:
        assert estimate_cost_usd(0, 0, "gpt-4o-mini") == 0.0

    def test_negative_tokens_treated_as_zero(self) -> None:
        # Guard against arithmetic bugs upstream — negatives clamp to 0.
        assert estimate_cost_usd(-5, -10, "gpt-4o-mini") == 0.0

    def test_groq_free_tier_is_zero(self) -> None:
        assert estimate_cost_usd(10_000, 2_000, "llama-3.3-70b-versatile") == 0.0

    def test_haiku_rate_matches_published(self) -> None:
        # Claude Haiku 5.5: $0.80/M prompt, $4.00/M completion
        # 100k prompt + 50k completion = $0.08 + $0.20 = $0.28
        cost = estimate_cost_usd(100_000, 50_000, "claude-haiku-5-5")
        assert cost == 0.28

    def test_cost_is_rounded_to_six_decimals(self) -> None:
        # A single-token gpt-4o-mini prompt is $0.0000001500 — rounds to $0.0.
        cost = estimate_cost_usd(1, 0, "gpt-4o-mini")
        assert cost == 0.0
        # Three prompt tokens: $0.00000045 → rounds to 0.0 at 6 decimals.
        cost = estimate_cost_usd(1000, 0, "gpt-4o-mini")
        assert cost == 0.00015


class TestPricingTable:
    def test_groq_default_model_is_free_tier(self) -> None:
        p = PRICING["llama-3.3-70b-versatile"]
        assert p.prompt_per_million == 0.0
        assert p.completion_per_million == 0.0

    def test_openai_gpt4o_rate(self) -> None:
        p = PRICING["gpt-4o"]
        assert p.prompt_per_million == 2.50
        assert p.completion_per_million == 10.00

    def test_all_keys_lowercase(self) -> None:
        for key in PRICING:
            assert key == key.lower(), f"{key!r} must be lowercase"

    def test_pricing_cost_matches_estimate(self) -> None:
        p = ModelPricing(1.0, 2.0)
        # 1M prompt + 1M completion = $1 + $2 = $3
        assert p.cost_usd(1_000_000, 1_000_000) == 3.0


class TestGetPricing:
    def test_known_model(self) -> None:
        p = get_pricing("gpt-4o-mini")
        assert p.prompt_per_million == 0.15

    def test_empty_string_returns_fallback(self) -> None:
        p = get_pricing("")
        # Fallback is gpt-4o-mini → prompt_per_million=0.15
        assert p.prompt_per_million == 0.15

    def test_unknown_model_returns_fallback(self) -> None:
        assert get_pricing("totally-made-up").prompt_per_million == 0.15


class TestIsKnownModel:
    def test_known(self) -> None:
        assert is_known_model("gpt-4o-mini") is True
        assert is_known_model("GPT-4O-MINI") is True  # case-insensitive

    def test_unknown(self) -> None:
        assert is_known_model("made-up") is False
        assert is_known_model("") is False
