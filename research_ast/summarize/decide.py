"""Decision synthesis from notes."""

from __future__ import annotations

import json
import re
from typing import Any

from ..core.llm import OllamaLLM
from ..core.types import Decision


DECIDER_SYS: str = (
    "Synthesize a final answer using notes. Be concise and cite sources by index."
)

DECIDER_USER_TMPL: str = (
    "You are given bullet notes with citations like [3].\n"
    "Return a JSON object with fields: \n"
    "answer: string, confidence: float in [0,1], needs_more_search: bool, missing: string, "
    "suggested_queries: list[str], used_source_indexes: list[int].\n\n"
    "Notes:\n{notes}"
)


def _extract_json(text: str) -> str:
    """Attempt to extract a JSON object from free-form text.

    Args:
        text (str): Raw response string that may include fenced code or extra text.

    Returns:
        str: A substring that looks like a JSON object, or the original ``text``.
    """

    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if fence:
        return fence.group(1)
    obj = re.search(r"(\{[\s\S]*\})", text)
    return obj.group(1) if obj else text


def _safe_decision(parsed: dict[str, Any]) -> Decision:
    """Construct a Decision model with safe defaults.

    Args:
        parsed (dict[str, Any]): Partially parsed dictionary from the LLM.

    Returns:
        Decision: A ``Decision`` instance with missing fields defaulted.
    """
    try:
        return Decision(**parsed)
    except Exception:
        return Decision(
            answer=parsed.get("answer", ""),
            confidence=float(parsed.get("confidence", 0.0) or 0.0),
            needs_more_search=True,
            missing=str(parsed.get("missing", "")),
            suggested_queries=list(parsed.get("suggested_queries", [])),
            used_source_indexes=list(parsed.get("used_source_indexes", [])),
        )


def decide(llm: OllamaLLM, goal: str, notes: str) -> Decision:
    """Ask the decider to produce an answer and control signals.

    Args:
        llm (OllamaLLM): LLM instance used for the decision prompt.
        goal (str): Research objective for context.
        notes (str): Bullet notes with source citations.

    Returns:
        Decision: A populated ``Decision`` including answer text, confidence, and flags.
    """

    user = DECIDER_USER_TMPL.format(notes=notes)
    raw = llm.chat(system=DECIDER_SYS, user=user, temperature=0.2).strip()
    blob = _extract_json(raw)
    try:
        parsed = json.loads(blob)
    except Exception:
        return Decision(
            answer="",
            confidence=0.0,
            needs_more_search=True,
            missing="parse_error",
            suggested_queries=[],
            used_source_indexes=[],
        )
    return _safe_decision(parsed)
