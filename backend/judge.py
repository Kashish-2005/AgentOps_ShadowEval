"""
Module: judge.py
Project: AgentOps-ShadowEval

LLM-as-judge rubric scorer.

A judge reads one completed agent trajectory — the user prompt, the tool
sequence the agent executed, and the final answer — and returns a structured
rubric score across four dimensions plus a short natural-language rationale.

The score is produced by prompting a provider (any :class:`llm_providers.
LLMProvider` works) with a strict JSON-only schema. We parse the response
through the same balanced-brace scanner we use for HuggingFace tool-call
parsing so judge works across both Groq (native JSON mode) and HF-style
prompt-based completions.

A :class:`JudgeScore` is returned on both success and partial failure so the
caller can always persist *something* — on a parse error we populate the
``error`` field, keep ``overall_score`` at ``0.0``, and set
``parsed=False`` so dashboards can show the run as "unjudged" without a
missing value exploding the stats query.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from llm_providers import (
    ChatMessage,
    LLMProvider,
    ProviderError,
    _extract_balanced_json,
)
from token_metering import count_message_tokens, count_tokens, estimate_cost_usd

logger = logging.getLogger(__name__)


# ── Rubric ─────────────────────────────────────────────────────────────────

# The four dimensions the judge scores on. Each is 1-10. The order here is
# the order the prompt lists them, which also sets how the UI should render
# them (left-to-right in the detail popover).
RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "task_completion",
    "tool_efficiency",
    "reasoning_quality",
    "hallucination_avoidance",
)

# Short human-readable descriptions baked into the prompt so the judge
# knows what each dimension means. Kept intentionally terse to leave room
# for the trajectory itself under a reasonable max_tokens budget.
_RUBRIC_DESCRIPTIONS: dict[str, str] = {
    "task_completion": "Did the agent actually answer what the user asked? 10 = fully answered, 1 = ignored or wrong.",
    "tool_efficiency": "Was the tool trajectory minimal? 10 = no wasted calls, 1 = long loop or many unused results.",
    "reasoning_quality": "Does the final answer follow from the tool outputs? 10 = clearly grounded, 1 = non-sequitur.",
    "hallucination_avoidance": "Did the agent avoid inventing facts not supported by tool outputs? 10 = fully grounded, 1 = fabricated.",
}

# Tightly worded system prompt. Three things are load-bearing here:
#   1) The explicit "respond with ONLY a JSON object" instruction, which
#      most instruction-tuned models now obey.
#   2) The fenced skeleton showing exact keys and types, which anchors the
#      parser.
#   3) The clamp instruction on overall_score so a confused model can't
#      emit 50/10 or negative values.
_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial evaluator of AI-agent behavior. "
    "You will be given one agent run: the user prompt, the ordered tool "
    "calls the agent made, and the agent's final answer. "
    "Score the run against four dimensions, each 1-10 (10 = best), plus "
    "an overall score 1-10. Base scores on evidence in the trajectory; "
    "do not reward verbosity. "
    "Respond with ONLY a single JSON object, no markdown, no prose, "
    "matching exactly this schema:\n"
    "{\n"
    '  "overall_score": <number 1-10>,\n'
    '  "dimensions": {\n'
    '    "task_completion": <number 1-10>,\n'
    '    "tool_efficiency": <number 1-10>,\n'
    '    "reasoning_quality": <number 1-10>,\n'
    '    "hallucination_avoidance": <number 1-10>\n'
    "  },\n"
    '  "reasoning": "<one or two sentences explaining the overall score>"\n'
    "}"
)


@dataclass
class JudgeScore:
    """Structured output of :func:`judge_run`.

    Always returned — even when parsing fails — so callers can persist a
    row per attempt and the UI can tell "unjudged" from "judged poorly".
    """

    overall_score: float = 0.0
    dimensions: dict[str, float] = field(default_factory=dict)
    reasoning: str = ""
    model: str = ""
    provider: str = ""
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    tokens_estimated: bool = False
    # True when the raw provider output parsed cleanly into the rubric
    # schema. False means we kept zeros + stashed the raw text in ``error``.
    parsed: bool = False
    error: str | None = None


# ── Public API ─────────────────────────────────────────────────────────────


async def judge_run(
    provider: LLMProvider,
    user_prompt: str,
    tool_sequence: list[str],
    final_answer: str | None,
    *,
    max_tokens: int = 350,
    timeout_seconds: int = 20,
) -> JudgeScore:
    """Score one agent trajectory with the given provider.

    The judge call is a single-turn chat (no tools) so it runs the same
    way against Groq, OpenAI-compatible endpoints, or HuggingFace — we
    just ask for text and parse JSON out of it.

    Any :class:`ProviderError` is caught and stashed on the returned
    ``JudgeScore.error`` field; the caller keeps the score with
    ``parsed=False`` and the run itself is unaffected.
    """
    messages = [
        ChatMessage(role="system", content=_JUDGE_SYSTEM_PROMPT),
        ChatMessage(role="user", content=_build_user_prompt(
            user_prompt=user_prompt,
            tool_sequence=tool_sequence,
            final_answer=final_answer,
        )),
    ]

    start = time.perf_counter()
    try:
        response = await provider.chat(
            messages=messages,
            tools=None,
            max_tokens=max_tokens,
            # Low temperature so repeat judgings of the same run converge.
            temperature=0.0,
            timeout_seconds=timeout_seconds,
        )
    except ProviderError as e:
        logger.warning(f"Judge provider error: {e}")
        return JudgeScore(
            provider=provider.name,
            model=getattr(provider, "model", ""),
            latency_ms=int((time.perf_counter() - start) * 1000),
            parsed=False,
            error=str(e),
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    raw_text = (response.content or "").strip()

    # Token / cost accounting matches the pattern in agent._resolve_tokens:
    # trust provider usage when present, fall back to tiktoken otherwise.
    prompt_tokens = response.prompt_tokens
    completion_tokens = response.completion_tokens
    tokens_estimated = False
    if prompt_tokens == 0 and completion_tokens == 0:
        prompt_tokens = count_message_tokens(
            [m.model_dump() for m in messages],
            response.model or "",
        )
        completion_tokens = count_tokens(raw_text, response.model or "")
        tokens_estimated = True

    cost_usd = estimate_cost_usd(
        prompt_tokens, completion_tokens, response.model or ""
    )

    parsed_payload = _parse_judge_json(raw_text)
    if parsed_payload is None:
        return JudgeScore(
            provider=response.provider or provider.name,
            model=response.model or getattr(provider, "model", ""),
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=round(cost_usd, 6),
            tokens_estimated=tokens_estimated,
            parsed=False,
            error=f"Could not parse judge response as JSON. Raw: {raw_text[:200]}",
        )

    overall, dims, reasoning = _coerce_payload(parsed_payload)

    return JudgeScore(
        overall_score=overall,
        dimensions=dims,
        reasoning=reasoning,
        provider=response.provider or provider.name,
        model=response.model or getattr(provider, "model", ""),
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost_usd=round(cost_usd, 6),
        tokens_estimated=tokens_estimated,
        parsed=True,
    )


# ── Internals ──────────────────────────────────────────────────────────────


def _build_user_prompt(
    user_prompt: str,
    tool_sequence: list[str],
    final_answer: str | None,
) -> str:
    """Format the trajectory for the judge.

    Tool sequence is shown as an ordered, numbered list so the judge can
    cite indices in its reasoning ("the second call to search_web was
    redundant"). Final answer falls back to a placeholder so the judge
    doesn't score an empty string the same as a missing one.
    """
    if tool_sequence:
        numbered = "\n".join(
            f"  {i + 1}. {name}" for i, name in enumerate(tool_sequence)
        )
    else:
        numbered = "  (no tools called)"
    final = final_answer.strip() if final_answer else "(no final answer produced)"
    return (
        "USER PROMPT:\n"
        f"{user_prompt}\n\n"
        "TOOL CALLS (in order):\n"
        f"{numbered}\n\n"
        "AGENT FINAL ANSWER:\n"
        f"{final}"
    )


def _parse_judge_json(text: str) -> dict[str, Any] | None:
    """Pull the judge's JSON object out of a text blob.

    We try three strategies in order so we handle all three common model
    behaviors: (1) clean JSON, (2) JSON wrapped in a fenced code block,
    (3) JSON with prose before/after.
    """
    if not text:
        return None

    # Strategy 1: the response is already pure JSON.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: fenced code block. Reuse the same pattern used for HF
    # tool-call parsing so one bug fix updates both call sites.
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 3: balanced-brace scanner for prose-wrapped JSON.
    candidate = _extract_balanced_json(text)
    if candidate:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return None


def _coerce_payload(
    payload: dict[str, Any],
) -> tuple[float, dict[str, float], str]:
    """Pull scores + reasoning out of a parsed payload with clamping.

    Any dimension the model skipped is set to 0 so the UI can show a gap
    without the stats query crashing. Scores are clamped to [0, 10] so a
    hallucinated "overall_score: 42" doesn't poison the histogram.
    """
    overall = _clamp(_as_float(payload.get("overall_score"), default=0.0))

    raw_dims = payload.get("dimensions") or {}
    dims: dict[str, float] = {}
    if isinstance(raw_dims, dict):
        for key in RUBRIC_DIMENSIONS:
            dims[key] = _clamp(_as_float(raw_dims.get(key), default=0.0))

    reasoning = payload.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    # Trim to a sensible display length. Judges sometimes write essays.
    reasoning = reasoning.strip()[:500]

    return overall, dims, reasoning


def _as_float(value: Any, default: float) -> float:
    """Coerce to float; survive strings like "7" and None."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, lo: float = 0.0, hi: float = 10.0) -> float:
    return max(lo, min(hi, value))
