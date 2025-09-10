from __future__ import annotations

import json
import importlib

decide_mod = importlib.import_module("research_ast.summarize.decide")
from research_ast.summarize.notes import make_sources_payload, take_notes
from research_ast.core.types import SourceDoc


class FakeLLM:
    def __init__(self, out: str):
        self._out = out

    def chat(self, system: str, user: str, temperature: float = 0.2) -> str:
        return self._out


def test_extract_json_from_fences_and_raw():
    obj = {"answer": "ok", "confidence": 0.9, "needs_more_search": False, "missing": "", "suggested_queries": [], "used_source_indexes": [1]}
    fenced = f"```json\n{json.dumps(obj)}\n```"
    assert decide_mod._extract_json(fenced).startswith("{")
    raw = json.dumps(obj)
    assert decide_mod._extract_json(raw) == raw


def test_safe_decision_defaults_missing_fields():
    partial = {"answer": "a"}  # missing others
    d = decide_mod._safe_decision(partial)
    assert d.answer == "a"
    assert d.needs_more_search is True
    assert d.confidence == 0.0


def test_decide_success_and_parse_error():
    ok = json.dumps({
        "answer": "A",
        "confidence": 0.7,
        "needs_more_search": False,
        "missing": "",
        "suggested_queries": [],
        "used_source_indexes": [1, 2],
    })
    d1 = decide_mod.decide(FakeLLM(ok), goal="g", notes="n")
    assert d1.answer == "A" and d1.needs_more_search is False

    bad = "not json"
    d2 = decide_mod.decide(FakeLLM(bad), goal="g", notes="n")
    assert d2.missing == "parse_error" and d2.needs_more_search is True


def test_make_sources_payload_truncates_snippet():
    srcs = [SourceDoc(index=1, title="t", url="u", text="x" * 1000)]
    payload = make_sources_payload(srcs)
    assert payload[0]["snippet"] == "x" * 800


def test_take_notes_uses_llm_and_strips():
    srcs = [SourceDoc(index=1, title="t1", url="u1", text="hello")]
    llm = FakeLLM("- note [1] \n\n")
    out = take_notes(llm, srcs)
    assert out == "- note [1]"
