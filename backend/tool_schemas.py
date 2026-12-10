"""
Module: tool_schemas.py
Project: AgentOps-ShadowEval

OpenAI-compatible JSON Schema descriptions for every tool in
:data:`tools.TOOL_REGISTRY`. The :class:`agent.Agent` passes these schemas to
the LLM so the model knows which tools exist, what arguments they take, and
what each tool does.

Keep these in sync with the implementations in :mod:`tools` — the parameter
contract is what the Agent loop verifies when the model emits tool calls.
"""

from __future__ import annotations

from typing import Any


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": (
                "Fetch rows from a simulated database table. Use this when "
                "the user asks for records, counts, or lookups that would "
                "come from a structured data store."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {
                        "type": "string",
                        "enum": ["users", "orders"],
                        "description": "Name of the table to query.",
                    },
                    "filter": {
                        "type": "string",
                        "description": (
                            "Optional SQL-style filter expression, e.g. "
                            "'id > 0'. Ignored by the mock backend but "
                            "logged for trajectory inspection."
                        ),
                    },
                },
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "financial_calculator",
            "description": (
                "Perform a basic financial calculation (sum, average, or "
                "compound interest) on a list of numeric values."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["sum", "avg", "compound_interest"],
                        "description": (
                            "Which operation to run. compound_interest "
                            "expects values=[principal, rate, years]."
                        ),
                    },
                    "values": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The operands.",
                    },
                },
                "required": ["operation", "values"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_llm",
            "description": (
                "Ask a general-purpose language model to summarize, analyze, "
                "or paraphrase a piece of text. Use for open-ended natural-"
                "language subtasks that the other tools cannot answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "The text or question to send to the LLM.",
                    },
                    "max_length": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 500,
                        "default": 100,
                        "description": "Maximum response length in tokens.",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_wiki",
            "description": (
                "Retrieve a Wikipedia-style paragraph by title. Use for "
                "factual lookups and multi-hop questions where you need "
                "specific background on an entity (a person, place, event, "
                "or work). Call once per entity; chain multiple calls to "
                "cover multi-hop questions. The response includes the "
                "paragraph text and the title that was matched."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": (
                            "The Wikipedia-style article title to retrieve, "
                            "e.g. 'Eiffel Tower' or 'George Orwell'. Matching "
                            "is case-insensitive."
                        ),
                    },
                },
                "required": ["title"],
            },
        },
    },
]


def get_tool_schemas(names: list[str] | None = None) -> list[dict[str, Any]]:
    """Return schemas for the given tool names, or all of them if ``None``.

    Unknown names are silently skipped so callers can pass a mixed set without
    needing to pre-filter against :data:`tools.TOOL_REGISTRY`.
    """
    if names is None:
        return list(TOOL_SCHEMAS)
    wanted = set(names)
    return [s for s in TOOL_SCHEMAS if s["function"]["name"] in wanted]
