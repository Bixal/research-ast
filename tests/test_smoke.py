from __future__ import annotations

import json
from typing import List, Tuple

import pytest

from research_ast.agent import run
from research_ast.core import Settings
import research_ast.web.search as search_mod
import research_ast.web.fetch as fetch_mod
import research_ast.core.llm as llm_mod


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent accidental real network calls by default in tests."""

    # Patch fetch_page to avoid network; individual tests can override further.
    monkeypatch.setattr(fetch_mod, "fetch_page", lambda url: "<html><body>Example Page</body></html>")


def test_agent_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    # Avoid requiring the real 'ollama' package
    monkeypatch.setattr(llm_mod.OllamaLLM, "__init__", lambda self, model, host=None: None)
    # Mock planner, notes, and decider via OllamaLLM.chat
    def fake_chat(self: llm_mod.OllamaLLM, system: str, user: str, temperature: float = 0.2) -> str:
        if "turn goals into focused web search queries" in system:
            return json.dumps(["earth facts atmosphere", "earth orbital period"])
        if "Extract bullet notes" in system:
            return "- Earth orbits the Sun [1]\n- Atmosphere is mostly nitrogen [2]"
        if "Synthesize a final answer" in system:
            return json.dumps(
                {
                    "answer": "Earth is the third planet from the Sun with a nitrogen-rich atmosphere.",
                    "confidence": 0.8,
                    "needs_more_search": False,
                    "missing": "",
                    "suggested_queries": [],
                    "used_source_indexes": [1, 2],
                }
            )
        return ""

    monkeypatch.setattr(llm_mod.OllamaLLM, "chat", fake_chat)

    # Mock search to avoid hitting DuckDuckGo
    def fake_search(q: str, limit: int) -> List[Tuple[str, str]]:
        return [(f"Result for {q}", f"https://example.com/{q.replace(' ', '-')}")]

    monkeypatch.setattr(search_mod, "search_duckduckgo", fake_search)

    s = Settings(
        max_rounds=1,
        queries_per_round=2,
        pages_per_query=1,
        min_confidence=0.5,
    )
    out = run(goal="Describe Earth in one sentence", settings=s, logger=lambda m: None)
    assert "Sources" in out
