"""
Module: token_metering.py
Project: AgentOps-ShadowEval

Real token counting and USD cost estimation.

Three capabilities:

- :func:`count_tokens`: tokenize a string with tiktoken. Falls back to a
  character-based approximation if tiktoken cannot load an encoding (e.g.
  download blocked in a sandboxed environment).
- :func:`count_message_tokens`: sum tokens across a chat transcript,
  modeling OpenAI's per-message overhead so the estimate matches
  billing-time behavior closely enough for a cost dashboard.
- :func:`estimate_cost_usd`: look up a model's per-million-token prices and
  compute USD spent on a single call. Unknown models fall back to the
  ``gpt-4o-mini`` rate so cost telemetry is never silently zero.

The pricing table is intentionally conservative — it matches each
provider's **published** list prices at the time of writing. Groq's free
tier is modeled as $0 so hobby demos read as free; swap the values if you
move to a paid plan.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import tiktoken

logger = logging.getLogger(__name__)


# ── Pricing ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelPricing:
    """USD cost per 1 million tokens for one model."""

    prompt_per_million: float
    completion_per_million: float

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (prompt_tokens / 1_000_000.0) * self.prompt_per_million
            + (completion_tokens / 1_000_000.0) * self.completion_per_million
        )


# Keys are lowercased for case-insensitive lookup. Rates are list prices
# published by each vendor; verify before relying on these for billing-grade
# accounting in production.
PRICING: dict[str, ModelPricing] = {
    # Groq — free tier at console.groq.com. Set to $0 so hobby demos read
    # as "free" on the dashboard. Replace with paid-tier rates if you upgrade.
    "llama-3.3-70b-versatile": ModelPricing(0.0, 0.0),
    "llama-3.1-8b-instant": ModelPricing(0.0, 0.0),
    "mixtral-8x7b-32768": ModelPricing(0.0, 0.0),
    # OpenAI list prices (USD per 1M tokens)
    "gpt-4o-mini": ModelPricing(0.15, 0.60),
    "gpt-4o": ModelPricing(2.50, 10.00),
    "gpt-4-turbo": ModelPricing(10.00, 30.00),
    # Anthropic list prices (USD per 1M tokens)
    "claude-haiku-5-5": ModelPricing(0.80, 4.00),
    "claude-sonnet-5-5": ModelPricing(3.00, 15.00),
    "claude-opus-5-5": ModelPricing(15.00, 75.00),
    # HuggingFace Inference — serverless router. Free tier billed at $0 /
    # token; paid Inference Endpoints are priced per hour of compute instead,
    # so a per-token USD rate is a rough proxy. Modeled as $0 for the demo.
    "facebook/bart-large-cnn": ModelPricing(0.0, 0.0),
    "mistralai/mistral-7b-instruct-v0.3": ModelPricing(0.0, 0.0),
    "meta-llama/llama-3.3-70b-instruct": ModelPricing(0.0, 0.0),
}

# Price to use when ``estimate_cost_usd`` sees a model it doesn't recognize.
# Picking gpt-4o-mini (cheap, well-known) means an unknown provider never
# silently reports $0.00 — the number is a sensible lower-ish bound.
_FALLBACK_MODEL = "gpt-4o-mini"
_FALLBACK_PRICING = PRICING[_FALLBACK_MODEL]

_DEFAULT_ENCODING = "cl100k_base"


# ── Token counting ──────────────────────────────────────────────────────────


@lru_cache(maxsize=16)
def _get_encoding(model_or_encoding: str) -> tiktoken.Encoding:
    """Resolve a model name to a tiktoken ``Encoding``.

    tiktoken ships metadata for OpenAI's own models. For other providers
    (Groq's Llama, HF's Mistral, etc.) ``encoding_for_model`` raises
    ``KeyError``; we fall back to ``cl100k_base``, which gives a close
    approximation for Llama/Mistral family tokenizers — close enough for
    cost telemetry, not for billing. If tiktoken's encoding files cannot be
    loaded at all (offline/sandboxed env), the caller will catch and use
    the character-based heuristic.
    """
    try:
        return tiktoken.encoding_for_model(model_or_encoding)
    except KeyError:
        return tiktoken.get_encoding(_DEFAULT_ENCODING)


def _char_based_estimate(text: str) -> int:
    """Rough fallback: ~4 characters per token for English text."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def count_tokens(text: str, model: str = _FALLBACK_MODEL) -> int:
    """Return the token count of ``text`` as tokenized for ``model``.

    Never raises — if tiktoken can't load an encoding, falls back to a
    4-chars-per-token heuristic so cost dashboards still get a number.
    """
    if not text:
        return 0
    try:
        encoding = _get_encoding(model)
        return len(encoding.encode(text, disallowed_special=()))
    except Exception as e:
        logger.debug(f"tiktoken failed for model {model!r}: {e}; using char estimate")
        return _char_based_estimate(text)


# OpenAI's chat format wraps each message as roughly:
#   <|im_start|>{role}\n{content}<|im_end|>\n
# which is 3-4 tokens of overhead per message plus 2-3 for reply priming.
# These constants come from OpenAI's public cookbook and are "close enough"
# for a cost indicator, not for exact invoice reconciliation.
_PER_MESSAGE_OVERHEAD_TOKENS = 4
_REPLY_PRIMING_TOKENS = 2


def count_message_tokens(
    messages: list[dict[str, Any]],
    model: str = _FALLBACK_MODEL,
) -> int:
    """Approximate prompt-token cost of a chat transcript.

    Accepts dicts in either OpenAI format (``{"role": ..., "content": ...}``)
    or Pydantic-serialized :class:`llm_providers.ChatMessage` dumps — the
    function only reads ``role``, ``content``, ``name``, and ``tool_calls``.
    """
    total = 0
    for msg in messages:
        total += _PER_MESSAGE_OVERHEAD_TOKENS
        content = msg.get("content") or ""
        if isinstance(content, list):
            # Multi-part content (rare here but handle gracefully).
            content = " ".join(str(part) for part in content)
        total += count_tokens(str(content), model)
        name = msg.get("name")
        if name:
            total += count_tokens(str(name), model)
        tool_calls = msg.get("tool_calls") or []
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function", {})
                total += count_tokens(str(fn.get("name", "")), model)
                total += count_tokens(str(fn.get("arguments", "")), model)
    return total + _REPLY_PRIMING_TOKENS


# ── Cost ────────────────────────────────────────────────────────────────────


def get_pricing(model: str) -> ModelPricing:
    """Return pricing for ``model`` or the fallback rate if unknown."""
    if not model:
        return _FALLBACK_PRICING
    return PRICING.get(model.lower(), _FALLBACK_PRICING)


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
) -> float:
    """Return the USD cost of one call, rounded to 6 decimals."""
    pricing = get_pricing(model)
    return round(
        pricing.cost_usd(max(0, prompt_tokens), max(0, completion_tokens)), 6
    )


def is_known_model(model: str) -> bool:
    """True when the model has an explicit entry in :data:`PRICING`."""
    return bool(model) and model.lower() in PRICING
