"""
Tests for the ``search_wiki`` tool and its per-run ContextVar scoping.
"""

import pytest

from tools import TOOL_REGISTRY, reset_wiki_context, search_wiki, set_wiki_context


PARAGRAPHS = {
    "Eiffel Tower": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
    "Statue of Liberty": "The Statue of Liberty is a sculpture on Liberty Island in New York.",
}


@pytest.mark.asyncio
async def test_search_wiki_registered() -> None:
    assert "search_wiki" in TOOL_REGISTRY
    assert TOOL_REGISTRY["search_wiki"] is search_wiki


@pytest.mark.asyncio
async def test_exact_title_match() -> None:
    token = set_wiki_context(PARAGRAPHS)
    try:
        result = await search_wiki({"title": "Eiffel Tower"})
    finally:
        reset_wiki_context(token)
    assert result.status == "success"
    assert "Eiffel Tower" in result.output["paragraph"]
    # Exact-match path echoes the caller's title verbatim; substring
    # fallback would return the context's lowercase key instead.
    assert result.output["title_matched"] == "Eiffel Tower"


@pytest.mark.asyncio
async def test_case_insensitive_lookup() -> None:
    token = set_wiki_context(PARAGRAPHS)
    try:
        result = await search_wiki({"title": "EIFFEL TOWER"})
    finally:
        reset_wiki_context(token)
    assert result.status == "success"


@pytest.mark.asyncio
async def test_substring_fallback_match() -> None:
    # Agent asks for "Statue of Liberty" with trailing qualifier; substring
    # fallback should still find it.
    token = set_wiki_context(PARAGRAPHS)
    try:
        result = await search_wiki({"title": "Statue of Liberty in NY"})
    finally:
        reset_wiki_context(token)
    assert result.status == "success"
    assert "Liberty" in result.output["paragraph"]


@pytest.mark.asyncio
async def test_missing_title_returns_structured_error() -> None:
    token = set_wiki_context(PARAGRAPHS)
    try:
        result = await search_wiki({"title": "Mount Everest"})
    finally:
        reset_wiki_context(token)
    assert result.status == "error"
    assert "available_titles" in result.output
    # Available titles are returned lowercase (ContextVar normalizes them)
    # so the model can retry with an exact match.
    assert "eiffel tower" in result.output["available_titles"]


@pytest.mark.asyncio
async def test_empty_title_rejected() -> None:
    token = set_wiki_context(PARAGRAPHS)
    try:
        result = await search_wiki({"title": "   "})
    finally:
        reset_wiki_context(token)
    assert result.status == "error"
    assert "Missing required key" in result.output["error"]


@pytest.mark.asyncio
async def test_no_context_installed_returns_error() -> None:
    # No set_wiki_context call → context is empty.
    result = await search_wiki({"title": "Anything"})
    assert result.status == "error"
    assert "No wiki context" in result.output["error"]


@pytest.mark.asyncio
async def test_context_is_scoped() -> None:
    """A reset should restore the previous (empty) context."""
    token = set_wiki_context(PARAGRAPHS)
    reset_wiki_context(token)
    result = await search_wiki({"title": "Eiffel Tower"})
    assert result.status == "error"
