"""Tests for the LLM provider abstraction.

Covers:
- GroqProvider: construction, OpenAI-compatible request shape, response
  parsing (content + tool calls + usage), error handling.
- HuggingFaceProvider: prompt construction, JSON-fenced tool-call parsing,
  bare-JSON fallback, plain-text responses, HTTP errors.
- get_provider() factory: dispatch, missing API key, unknown names.

All HTTP is mocked at the ``aiohttp.ClientSession`` layer so these tests are
network-free and deterministic.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_providers import (
    ChatMessage,
    ChatResponse,
    GroqProvider,
    HuggingFaceProvider,
    LLMProvider,
    ModelSpec,
    ProviderError,
    ToolCall,
    _message_to_openai,
    _parse_openai_response,
    build_provider,
    get_provider,
)


# ── HTTP mock helpers ──────────────────────────────────────────────────────


def _patch_post(response_status: int, response_body: str | dict[str, Any] | list[Any]):
    """Return a context manager that stubs aiohttp.ClientSession.post.

    The stubbed session yields a response with the given status + body on any
    ``POST`` call, letting tests assert request payloads and simulate failures.
    """
    if isinstance(response_body, (dict, list)):
        body_text = json.dumps(response_body)
    else:
        body_text = response_body

    response_mock = MagicMock()
    response_mock.status = response_status
    response_mock.text = AsyncMock(return_value=body_text)

    @asynccontextmanager
    async def post_cm(*args: Any, **kwargs: Any):
        post_cm.last_call = {"args": args, "kwargs": kwargs}
        yield response_mock

    post_cm.last_call = {}

    session_mock = MagicMock()
    session_mock.post = post_cm

    @asynccontextmanager
    async def session_cm(*_args: Any, **_kwargs: Any):
        yield session_mock

    return patch("llm_providers.aiohttp.ClientSession", session_cm), post_cm


# ── Groq ───────────────────────────────────────────────────────────────────


class TestGroqProvider:
    def test_requires_api_key(self) -> None:
        with pytest.raises(ProviderError, match="API key"):
            GroqProvider(api_key="", model="llama-3.3-70b-versatile")

    def test_registers_native_tool_support(self) -> None:
        p = GroqProvider(api_key="k", model="m")
        assert p.supports_native_tools is True
        assert p.name == "groq"

    @pytest.mark.asyncio
    async def test_returns_plain_content(self) -> None:
        body = {
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hello world"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        }
        ctx, post = _patch_post(200, body)
        with ctx:
            provider = GroqProvider(api_key="k", model="llama-3.3-70b-versatile")
            resp = await provider.chat(
                messages=[ChatMessage(role="user", content="hi")],
            )
        assert resp.content == "hello world"
        assert resp.tool_calls == []
        assert resp.total_tokens == 15
        assert resp.provider == "groq"

    @pytest.mark.asyncio
    async def test_parses_tool_calls(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "query_database",
                                    "arguments": '{"table": "users"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
        ctx, _ = _patch_post(200, body)
        with ctx:
            provider = GroqProvider(api_key="k", model="m")
            resp = await provider.chat(messages=[ChatMessage(role="user", content="list users")])
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "query_database"
        assert resp.tool_calls[0].arguments == {"table": "users"}
        assert resp.tool_calls[0].id == "call_1"
        assert resp.finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_raises_provider_error_on_http_failure(self) -> None:
        ctx, _ = _patch_post(503, "service unavailable")
        with ctx:
            provider = GroqProvider(api_key="k", model="m")
            with pytest.raises(ProviderError, match="HTTP 503"):
                await provider.chat(messages=[ChatMessage(role="user", content="x")])

    @pytest.mark.asyncio
    async def test_sends_tools_when_provided(self) -> None:
        body = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        }
        ctx, post = _patch_post(200, body)
        tools = [{"type": "function", "function": {"name": "foo", "description": "", "parameters": {}}}]
        with ctx:
            provider = GroqProvider(api_key="k", model="m")
            await provider.chat(
                messages=[ChatMessage(role="user", content="x")],
                tools=tools,
            )
        sent_body = post.last_call["kwargs"]["json"]
        assert sent_body["tools"] == tools
        assert sent_body["tool_choice"] == "auto"


# ── HuggingFace ────────────────────────────────────────────────────────────


class TestHuggingFaceProvider:
    def test_identifies_as_prompt_based(self) -> None:
        p = HuggingFaceProvider(api_key="", model="m")
        assert p.supports_native_tools is False
        assert p.name == "huggingface"

    @pytest.mark.asyncio
    async def test_returns_plain_text(self) -> None:
        body = [{"generated_text": "the answer is 42"}]
        ctx, _ = _patch_post(200, body)
        with ctx:
            provider = HuggingFaceProvider(api_key="k", model="m")
            resp = await provider.chat(messages=[ChatMessage(role="user", content="q")])
        assert resp.content == "the answer is 42"
        assert resp.tool_calls == []

    @pytest.mark.asyncio
    async def test_parses_fenced_tool_block(self) -> None:
        body = [
            {
                "generated_text": (
                    "I should look this up.\n"
                    "```json\n"
                    '{"tool": "query_database", "arguments": {"table": "orders"}}\n'
                    "```"
                )
            }
        ]
        ctx, _ = _patch_post(200, body)
        with ctx:
            provider = HuggingFaceProvider(api_key="", model="m")
            resp = await provider.chat(messages=[ChatMessage(role="user", content="list orders")])
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "query_database"
        assert resp.tool_calls[0].arguments == {"table": "orders"}

    @pytest.mark.asyncio
    async def test_parses_bare_json_fallback(self) -> None:
        body = [{"generated_text": '{"tool": "query_llm", "arguments": {"prompt": "x"}}'}]
        ctx, _ = _patch_post(200, body)
        with ctx:
            provider = HuggingFaceProvider(api_key="", model="m")
            resp = await provider.chat(messages=[ChatMessage(role="user", content="x")])
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "query_llm"

    @pytest.mark.asyncio
    async def test_malformed_json_falls_back_to_text(self) -> None:
        body = [{"generated_text": '```json\n{not valid}\n```'}]
        ctx, _ = _patch_post(200, body)
        with ctx:
            provider = HuggingFaceProvider(api_key="", model="m")
            resp = await provider.chat(messages=[ChatMessage(role="user", content="x")])
        assert resp.tool_calls == []
        assert resp.content == "```json\n{not valid}\n```"

    @pytest.mark.asyncio
    async def test_includes_tool_descriptions_in_prompt(self) -> None:
        body = [{"generated_text": "ok"}]
        ctx, post = _patch_post(200, body)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "query_database",
                    "description": "Fetch rows from a table",
                    "parameters": {"type": "object"},
                },
            }
        ]
        with ctx:
            provider = HuggingFaceProvider(api_key="", model="m")
            await provider.chat(
                messages=[ChatMessage(role="user", content="list stuff")],
                tools=tools,
            )
        sent = post.last_call["kwargs"]["json"]
        assert "query_database" in sent["inputs"]
        assert "Fetch rows from a table" in sent["inputs"]


# ── Serialization helpers ──────────────────────────────────────────────────


class TestMessageSerialization:
    def test_plain_user_message(self) -> None:
        out = _message_to_openai(ChatMessage(role="user", content="hi"))
        assert out == {"role": "user", "content": "hi"}

    def test_assistant_tool_call_message(self) -> None:
        msg = ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="foo", arguments={"a": 1})],
        )
        out = _message_to_openai(msg)
        assert out["role"] == "assistant"
        assert out["tool_calls"][0]["function"]["name"] == "foo"
        # Arguments must be JSON-encoded in the OpenAI wire format.
        assert json.loads(out["tool_calls"][0]["function"]["arguments"]) == {"a": 1}

    def test_tool_result_message(self) -> None:
        msg = ChatMessage(
            role="tool",
            content='{"rows": []}',
            tool_call_id="c1",
            name="query_database",
        )
        out = _message_to_openai(msg)
        assert out["tool_call_id"] == "c1"
        assert out["name"] == "query_database"


class TestResponseParsing:
    def test_empty_choices_raises(self) -> None:
        with pytest.raises(ProviderError, match="no choices"):
            _parse_openai_response({"choices": []}, provider="groq")

    def test_tool_call_with_dict_arguments(self) -> None:
        # Some providers return arguments as a dict, not a JSON string.
        data = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "c",
                                "function": {
                                    "name": "x",
                                    "arguments": {"ready": True},
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
        resp = _parse_openai_response(data, provider="test")
        assert resp.tool_calls[0].arguments == {"ready": True}

    def test_unparseable_tool_arguments_default_to_empty(self) -> None:
        data = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "c",
                                "function": {"name": "x", "arguments": "not-json"},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
        resp = _parse_openai_response(data, provider="test")
        assert resp.tool_calls[0].arguments == {}


# ── Factory ────────────────────────────────────────────────────────────────


class TestGetProvider:
    def test_groq_requires_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("llm_providers.settings.LLM_PROVIDER", "groq")
        monkeypatch.setattr("llm_providers.settings.GROQ_API_KEY", "")
        with pytest.raises(ProviderError, match="API key"):
            get_provider()

    def test_groq_builds_correctly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("llm_providers.settings.LLM_PROVIDER", "groq")
        monkeypatch.setattr("llm_providers.settings.GROQ_API_KEY", "sk-test")
        monkeypatch.setattr("llm_providers.settings.GROQ_MODEL", "llama-3.3-70b-versatile")
        provider = get_provider()
        assert isinstance(provider, GroqProvider)
        assert provider.model == "llama-3.3-70b-versatile"

    def test_huggingface_builds_without_api_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("llm_providers.settings.LLM_PROVIDER", "huggingface")
        monkeypatch.setattr("llm_providers.settings.HUGGINGFACE_API_KEY", "")
        monkeypatch.setattr(
            "llm_providers.settings.HUGGINGFACE_AGENT_MODEL",
            "mistralai/Mistral-7B-Instruct-v0.3",
        )
        provider = get_provider()
        assert isinstance(provider, HuggingFaceProvider)

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(ProviderError, match="Unknown LLM_PROVIDER"):
            get_provider("gpt-whatever")

    def test_override_wins_over_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("llm_providers.settings.LLM_PROVIDER", "huggingface")
        monkeypatch.setattr(
            "llm_providers.settings.HUGGINGFACE_AGENT_MODEL",
            "mistralai/Mistral-7B-Instruct-v0.3",
        )
        monkeypatch.setattr("llm_providers.settings.GROQ_API_KEY", "sk-override")
        provider = get_provider("groq")
        assert isinstance(provider, GroqProvider)

    def test_model_override_wins_over_settings_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Explicit `model=` beats settings.GROQ_MODEL, so the leaderboard
        runner can swap models within one provider without mutating globals."""
        monkeypatch.setattr("llm_providers.settings.GROQ_API_KEY", "sk-test")
        monkeypatch.setattr(
            "llm_providers.settings.GROQ_MODEL", "llama-3.3-70b-versatile"
        )
        provider = get_provider("groq", model="llama-3.1-8b-instant")
        assert isinstance(provider, GroqProvider)
        assert provider.model == "llama-3.1-8b-instant"

    def test_model_override_falls_back_to_settings_when_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("llm_providers.settings.GROQ_API_KEY", "sk-test")
        monkeypatch.setattr("llm_providers.settings.GROQ_MODEL", "default-model")
        provider = get_provider("groq", model=None)
        assert isinstance(provider, GroqProvider)
        assert provider.model == "default-model"

    def test_hf_model_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("llm_providers.settings.HUGGINGFACE_API_KEY", "")
        monkeypatch.setattr(
            "llm_providers.settings.HUGGINGFACE_AGENT_MODEL", "default-hf-model"
        )
        provider = get_provider("hf", model="meta-llama/Llama-3-8B-Instruct")
        assert isinstance(provider, HuggingFaceProvider)
        assert provider.model == "meta-llama/Llama-3-8B-Instruct"


class TestModelSpec:
    def test_resolved_display_prefers_explicit(self) -> None:
        spec = ModelSpec(
            provider="groq", model="llama-3.3-70b-versatile", display_name="llama-70b"
        )
        assert spec.resolved_display() == "llama-70b"

    def test_resolved_display_falls_back_to_model(self) -> None:
        spec = ModelSpec(provider="groq", model="llama-3.3-70b-versatile")
        assert spec.resolved_display() == "llama-3.3-70b-versatile"

    def test_build_provider_from_spec(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("llm_providers.settings.GROQ_API_KEY", "sk-test")
        spec = ModelSpec(provider="groq", model="llama-3.1-8b-instant")
        provider = build_provider(spec)
        assert isinstance(provider, GroqProvider)
        assert provider.model == "llama-3.1-8b-instant"

    def test_spec_is_immutable(self) -> None:
        """frozen=True ensures no accidental in-flight mutation during a
        leaderboard run — the spec is the source of truth across many
        async hops."""
        spec = ModelSpec(provider="groq", model="x")
        with pytest.raises(Exception):
            spec.model = "y"  # type: ignore[misc]
