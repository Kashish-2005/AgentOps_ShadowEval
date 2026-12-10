"""
Module: llm_providers.py
Project: AgentOps-ShadowEval

Provider-agnostic abstraction over tool-calling LLMs.

Two implementations ship with this module:

- ``GroqProvider`` — Groq Cloud. OpenAI-compatible API. Native tool calling.
  Free tier is generous and inference is the fastest in the industry, which
  makes it the default for the demo.
- ``HuggingFaceProvider`` — HuggingFace Inference router. Uses a prompt-based
  tool-calling convention (JSON fenced code block) that works with any
  instruction-tuned model, trading reliability for provider breadth.

Both share a single contract: ``provider.chat(messages, tools)`` returns a
``ChatResponse`` with either plain-text ``content`` or a list of
``tool_calls`` to execute. The Agent loop in :mod:`agent` consumes that
contract without caring which provider produced the response.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import aiohttp
from pydantic import BaseModel, Field

from config import settings

logger = logging.getLogger(__name__)


# ── Message / response types ────────────────────────────────────────────────


class ToolCall(BaseModel):
    """A single tool invocation the model wants performed."""

    id: str
    name: str
    arguments: dict[str, Any]


class ChatMessage(BaseModel):
    """One message in the conversation transcript sent to the provider."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatResponse(BaseModel):
    """Normalized provider response."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    provider: str = ""


class ProviderError(Exception):
    """Raised on any provider-level failure (HTTP, timeout, parse error)."""


# ── Provider contract ──────────────────────────────────────────────────────


class LLMProvider(ABC):
    """Base class for all LLM providers."""

    name: str = "base"
    supports_native_tools: bool = False

    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        timeout_seconds: int = 20,
    ) -> ChatResponse:
        """Run one chat completion, returning either content or tool calls."""


# ── Groq (native tool calling) ─────────────────────────────────────────────


class GroqProvider(LLMProvider):
    """Groq Cloud — OpenAI-compatible endpoint with native tool calling."""

    name = "groq"
    supports_native_tools = True
    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
    ) -> None:
        if not api_key:
            raise ProviderError(
                "Groq API key is required. Get one free at console.groq.com."
            )
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")

    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        timeout_seconds: int = 20,
    ) -> ChatResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_message_to_openai(m) for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        data = await _post_json(url, headers, payload, timeout_seconds, self.name)
        return _parse_openai_response(data, provider=self.name)


# ── HuggingFace (prompt-based tool calling) ────────────────────────────────


class HuggingFaceProvider(LLMProvider):
    """HuggingFace Inference router with prompt-based tool-call parsing.

    Any instruction-tuned model can be used. The provider builds a system
    prompt that documents the available tools and asks the model to reply
    with a JSON block when it wants to call one. The response text is parsed
    for that block; if found, it becomes a :class:`ToolCall`, otherwise the
    text becomes the final answer.
    """

    name = "huggingface"
    supports_native_tools = False
    DEFAULT_BASE_URL = "https://router.huggingface.co/hf-inference/models"
    # Fenced JSON block; ``[\s\S]*?`` is used instead of ``.*?`` so the match
    # spans newlines even without ``re.DOTALL`` on the group body.
    TOOL_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.DOTALL)

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")

    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        timeout_seconds: int = 20,
    ) -> ChatResponse:
        prompt = self._build_prompt(messages, tools)
        url = f"{self.base_url}/{self.model}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_tokens,
                # HF rejects temperature=0, floor to a small positive.
                "temperature": max(temperature, 0.01),
                "return_full_text": False,
            },
        }

        data = await _post_json(url, headers, payload, timeout_seconds, self.name)
        text = _extract_hf_text(data)
        return self._parse_text_response(text)

    def _build_prompt(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
    ) -> str:
        parts: list[str] = []
        if tools:
            tool_lines = []
            for t in tools:
                fn = t.get("function", {})
                name = fn.get("name", "")
                desc = fn.get("description", "")
                params = fn.get("parameters", {})
                tool_lines.append(
                    f"- {name}: {desc}\n  parameters: {json.dumps(params)}"
                )
            parts.append(
                "You are an assistant with access to tools. To call a tool "
                "respond ONLY with a fenced JSON block of the form:\n"
                "```json\n"
                '{"tool": "<tool_name>", "arguments": {<arguments>}}\n'
                "```\n"
                "When no further tool call is needed, reply with plain text.\n\n"
                "Available tools:\n" + "\n".join(tool_lines)
            )
        for msg in messages:
            role = msg.role.upper()
            if msg.content:
                parts.append(f"{role}: {msg.content}")
            elif msg.tool_calls:
                calls = ", ".join(tc.name for tc in msg.tool_calls)
                parts.append(f"{role}: (called tools: {calls})")
        parts.append("ASSISTANT:")
        return "\n\n".join(parts)

    def _parse_text_response(self, text: str) -> ChatResponse:
        candidate: str | None = None
        m = self.TOOL_BLOCK_RE.search(text)
        if m:
            candidate = m.group(1)
        elif '"tool"' in text:
            # Fallback: scan for the first balanced ``{ ... }`` object. This
            # beats a regex because the object can contain nested braces.
            candidate = _extract_balanced_json(text)

        if candidate:
            try:
                parsed = json.loads(candidate)
                tool_name = parsed.get("tool") or parsed.get("name")
                arguments = parsed.get("arguments") or parsed.get("args") or {}
                if tool_name and isinstance(arguments, dict):
                    return ChatResponse(
                        tool_calls=[
                            ToolCall(
                                id=str(uuid.uuid4()),
                                name=tool_name,
                                arguments=arguments,
                            )
                        ],
                        finish_reason="tool_calls",
                        provider=self.name,
                        model=self.model,
                    )
            except (json.JSONDecodeError, TypeError, ValueError):
                logger.debug("HF provider found a JSON-ish block but failed to parse")

        return ChatResponse(
            content=text.strip(),
            finish_reason="stop",
            provider=self.name,
            model=self.model,
        )


# ── Helpers ─────────────────────────────────────────────────────────────────


def _message_to_openai(msg: ChatMessage) -> dict[str, Any]:
    out: dict[str, Any] = {"role": msg.role}
    # OpenAI spec: content must be present for most roles but can be empty
    # string when tool_calls are set.
    if msg.content is not None:
        out["content"] = msg.content
    elif not msg.tool_calls:
        out["content"] = ""
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments),
                },
            }
            for tc in msg.tool_calls
        ]
    if msg.tool_call_id:
        out["tool_call_id"] = msg.tool_call_id
    if msg.name:
        out["name"] = msg.name
    return out


def _parse_openai_response(data: dict[str, Any], provider: str) -> ChatResponse:
    choices = data.get("choices") or []
    if not choices:
        raise ProviderError("Provider returned no choices")
    msg = choices[0].get("message", {}) or {}
    usage = data.get("usage") or {}

    tool_calls: list[ToolCall] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {}) or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(raw_args)
            except (json.JSONDecodeError, TypeError):
                args = {}
        tool_calls.append(
            ToolCall(
                id=tc.get("id") or str(uuid.uuid4()),
                name=fn.get("name", ""),
                arguments=args,
            )
        )

    return ChatResponse(
        content=msg.get("content"),
        tool_calls=tool_calls,
        finish_reason=choices[0].get("finish_reason", "stop"),
        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        total_tokens=int(usage.get("total_tokens", 0) or 0),
        model=data.get("model", ""),
        provider=provider,
    )


def _extract_balanced_json(text: str) -> str | None:
    """Return the first balanced ``{...}`` substring, or ``None`` if none.

    Strings are brace-aware: a ``{`` or ``}`` inside a quoted string does not
    count, which is why we track whether the scanner is currently inside one.
    """
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    return text[start : i + 1]
    return None


def _extract_hf_text(data: Any) -> str:
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            return first.get("generated_text") or ""
        return str(first)
    if isinstance(data, dict):
        return data.get("generated_text") or ""
    return ""


async def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: int,
    provider_name: str,
) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, headers=headers, json=payload) as resp:
                body = await resp.text()
                if resp.status != 200:
                    raise ProviderError(
                        f"{provider_name} returned HTTP {resp.status}: {body[:300]}"
                    )
                try:
                    return json.loads(body)
                except json.JSONDecodeError as e:
                    raise ProviderError(
                        f"{provider_name} returned invalid JSON: {e}"
                    )
    except asyncio.TimeoutError:
        raise ProviderError(
            f"{provider_name} request timed out after {timeout_seconds}s"
        )
    except aiohttp.ClientError as e:
        raise ProviderError(
            f"{provider_name} HTTP error: {type(e).__name__}: {e}"
        )


# ── Factory ─────────────────────────────────────────────────────────────────


def get_provider(
    preferred: str | None = None,
    model: str | None = None,
) -> LLMProvider:
    """Resolve a provider from settings or an explicit override.

    Args:
        preferred: Provider name — "groq" / "huggingface" (aliased "hf").
            Defaults to :attr:`config.Settings.LLM_PROVIDER`.
        model: Optional model id override. When None, the provider's
            configured default is used. The leaderboard runner uses this
            to swap models within a single provider across samples.

    Raises:
        :class:`ProviderError` with an operator-friendly message when the
        requested provider is missing its API key, so callers can surface
        a 503 cleanly instead of a cryptic traceback.
    """
    name = (preferred or settings.LLM_PROVIDER).lower().strip()
    if name == "groq":
        return GroqProvider(
            api_key=settings.GROQ_API_KEY,
            model=model or settings.GROQ_MODEL,
        )
    if name in ("huggingface", "hf"):
        default_model = settings.HUGGINGFACE_AGENT_MODEL or settings.HUGGINGFACE_MODEL
        return HuggingFaceProvider(
            api_key=settings.HUGGINGFACE_API_KEY,
            model=model or default_model,
        )
    raise ProviderError(
        f"Unknown LLM_PROVIDER {name!r}; expected one of: groq, huggingface"
    )


@dataclass(frozen=True)
class ModelSpec:
    """A provider+model pair used by the leaderboard runner.

    ``display_name`` is what the UI leaderboard shows; keep it short.
    """

    provider: str
    model: str
    display_name: str = ""

    def resolved_display(self) -> str:
        return self.display_name or self.model


def build_provider(spec: ModelSpec) -> LLMProvider:
    """Build an :class:`LLMProvider` from a :class:`ModelSpec`.

    Thin wrapper around :func:`get_provider` so leaderboard code can pass
    around a single opaque "pick this model" object instead of two strings.
    """
    return get_provider(preferred=spec.provider, model=spec.model)
