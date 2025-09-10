from __future__ import annotations

import json

from research_ast.agents.base import plan_queries, _normalize_url, render_answer
from research_ast.core.types import RunState, SourceDoc
from research_ast.core.config import Settings


class FakeLLM:
    def __init__(self, responses: list[str]):
        self._responses = responses
        self._i = 0

    def chat(self, system: str, user: str, temperature: float = 0.2) -> str:  # signature match
        out = self._responses[self._i]
        self._i = min(self._i + 1, len(self._responses) - 1)
        return out


def test_plan_queries_parses_json_and_fences():
    arr = json.dumps([" Foo ", "bar", "foo"])  # duplicate + spacing
    fenced = f"""```json\n{arr}\n```"""
    llm = FakeLLM([fenced])
    out = plan_queries(llm, goal="x", k=5)
    # normalized and deduped, order preserved
    assert out == ["Foo", "bar"]


def test_plan_queries_falls_back_to_bullets_and_quotes():
    bullets = "- apple\n* banana\n1) 'Cherry'\n```ignore```\n"
    llm = FakeLLM([bullets])
    out = plan_queries(llm, goal="x", k=3)
    # Quotes around inner words are partially preserved due to normalization
    # that trims trailing quotes in the pre-processing step.
    assert out == ["apple", "banana", "'Cherry"]


def test_normalize_url_removes_tracking_and_fragments():
    u = "HTTPS://Example.com/Path/?utm_source=x&ref=abc#section"
    # Lowercased, tracking params and fragment removed, trailing slash trimmed
    assert _normalize_url(u) == "https://example.com/path"


def test_render_answer_uses_used_indexes_only():
    state = RunState(
        goal="g",
        round_idx=1,
        sources=[
            SourceDoc(index=1, title="t1", url="u1", text="x"),
            SourceDoc(index=2, title="t2", url="u2", text="y"),
        ],
        answer="Done",
        used_source_indexes=[2],
    )
    out = render_answer(state)
    assert out.strip().endswith("- [2] u2")
