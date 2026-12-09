"""
Module: agent.py
Project: AgentOps-ShadowEval

Tool-calling agent loop.

An :class:`Agent` wraps an :class:`llm_providers.LLMProvider` and a tool
registry, then runs the classic plan → call → observe → repeat cycle until
the model returns a final text answer, hits ``max_iterations``, or trips the
tracker's loop detector.

The Agent reuses :func:`tracker.tracked_tool_call` for every tool execution,
so every real-agent run emits the same spans, live-feed events, and
infinite-loop safety checks as the random-tool mode. Downstream scoring
(:mod:`validator`) does not need to know whether the run came from the random
engine or the real agent — it only sees the tracker's trajectory.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field

from llm_providers import (
    ChatMessage,
    ChatResponse,
    LLMProvider,
    ProviderError,
    ToolCall,
)
from tool_schemas import TOOL_SCHEMAS
from tracker import InfiniteLoopError, TrajectoryTracker, tracked_tool_call

logger = logging.getLogger(__name__)


TerminationReason = Literal[
    "final_answer",
    "max_iterations",
    "loop_detected",
    "no_content",
    "provider_error",
]


class AgentResult(BaseModel):
    """The outcome of one :meth:`Agent.run` invocation."""

    content: str | None = None
    tool_sequence: list[str] = Field(default_factory=list)
    iterations: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    terminated_reason: TerminationReason = "final_answer"
    provider: str = ""
    model: str = ""
    error: str | None = None


ToolFn = Callable[[dict[str, Any]], Awaitable[Any]]


class Agent:
    """Run a tool-calling LLM against a fixed tool registry and tracker."""

    def __init__(
        self,
        provider: LLMProvider,
        tools_registry: dict[str, ToolFn],
        tracker: TrajectoryTracker,
        tool_schemas: list[dict[str, Any]] | None = None,
        max_iterations: int = 6,
        timeout_seconds: int = 20,
        temperature: float = 0.2,
    ) -> None:
        self.provider = provider
        self.tools_registry = tools_registry
        self.tracker = tracker
        self.tool_schemas = tool_schemas or TOOL_SCHEMAS
        self.max_iterations = max_iterations
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature

    async def run(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> AgentResult:
        """Execute the agent loop until a terminal condition is reached."""
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt),
        ]
        tool_sequence: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        iterations = 0
        reason: TerminationReason = "max_iterations"
        final_content: str | None = None
        last_provider_name = self.provider.name
        last_model = ""

        try:
            for iteration in range(1, self.max_iterations + 1):
                iterations = iteration
                response = await self._chat(messages)
                prompt_tokens += response.prompt_tokens
                completion_tokens += response.completion_tokens
                total_tokens += response.total_tokens
                last_model = response.model or last_model
                last_provider_name = response.provider or last_provider_name

                if not response.tool_calls:
                    final_content = response.content
                    reason = "final_answer" if final_content else "no_content"
                    break

                # Record the model's decision to call tools before we execute
                # them, so the transcript matches what the LLM sees next turn.
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.content or "",
                        tool_calls=response.tool_calls,
                    )
                )

                for tc in response.tool_calls:
                    tool_sequence.append(tc.name)
                    result_text = await self._execute_tool(tc)
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=result_text,
                            tool_call_id=tc.id,
                            name=tc.name,
                        )
                    )
        except InfiniteLoopError as e:
            logger.info(f"Agent loop stopped by tracker: {e}")
            reason = "loop_detected"
        except ProviderError as e:
            logger.error(f"Provider error during agent loop: {e}")
            return AgentResult(
                content=None,
                tool_sequence=tool_sequence,
                iterations=iterations,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                terminated_reason="provider_error",
                provider=last_provider_name,
                model=last_model,
                error=str(e),
            )

        return AgentResult(
            content=final_content,
            tool_sequence=tool_sequence,
            iterations=iterations,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            terminated_reason=reason,
            provider=last_provider_name,
            model=last_model,
        )

    # ── internals ──────────────────────────────────────────────────────

    async def _chat(self, messages: list[ChatMessage]) -> ChatResponse:
        return await self.provider.chat(
            messages=messages,
            tools=self.tool_schemas,
            timeout_seconds=self.timeout_seconds,
            temperature=self.temperature,
        )

    async def _execute_tool(self, tc: ToolCall) -> str:
        """Execute one tool call and return a JSON string of the result.

        The string becomes the content of the ``role=tool`` message we feed
        back into the next iteration, so the LLM can read the outcome.
        Unknown tools and tool-side exceptions are surfaced as structured
        error payloads instead of raising — that way a confused model can
        self-correct on the next turn rather than crashing the run.
        """
        tool_fn = self.tools_registry.get(tc.name)
        if tool_fn is None:
            return json.dumps(
                {"error": f"Unknown tool: {tc.name!r}", "status": "error"}
            )

        try:
            result = await tracked_tool_call(
                self.tracker,
                tool_fn,
                tc.arguments,
                tool_name_hint=tc.name,
            )
        except InfiniteLoopError:
            # Let the outer loop handle this — it's a terminal condition.
            raise
        except Exception as e:
            logger.exception(f"Tool {tc.name} raised an unexpected exception")
            return json.dumps(
                {"error": f"{type(e).__name__}: {e}", "status": "error"}
            )

        # Prefer Pydantic's model_dump when available so nested models
        # serialize cleanly; fall back to str() for anything exotic.
        try:
            if hasattr(result, "model_dump"):
                return json.dumps(result.model_dump(mode="json"))
            return json.dumps(result)
        except (TypeError, ValueError):
            return json.dumps({"result": str(result), "status": "success"})


def build_persona_system_prompt(persona_profile: dict[str, Any]) -> str:
    """Compose the system prompt the Agent uses for a given persona.

    Kept here rather than in :mod:`traffic_engine` so tests can reach it
    without pulling in the whole engine import graph.
    """
    name = persona_profile.get("name", "User")
    behavior = persona_profile.get("behavior", "")
    query_style = persona_profile.get("query_style", "")
    return (
        f"You are an assistant answering a {name}. Their style: {query_style}. "
        f"Behavioral signal: {behavior} "
        "Use the available tools when you need data; prefer a direct answer "
        "once you have enough information. Call at most one tool per turn "
        "unless you need parallel lookups. Keep final answers under 3 sentences."
    )
