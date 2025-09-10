"""Notes generation prompts and helpers."""

from __future__ import annotations

from typing import Dict, List

from ..core.llm import OllamaLLM
from ..core.types import SourceDoc


NOTES_SYS: str = (
    "Extract bullet notes with key facts, numbers, names, and short quotes. "
    "Attach source_index in brackets like [1]."
)

NOTES_USER_TMPL: str = (
    "You are given a JSON array of sources, each with index, title, url, and snippet.\n"
    "Write 8-15 dense bullet points summarizing the most relevant facts.\n"
    "Each bullet must end with a bracketed source index like [3].\n\n"
    "Sources JSON:\n{sources_json}"
)


def make_sources_payload(sources: List[SourceDoc]) -> List[Dict[str, str]]:
    """Create a compact sources payload for the notes prompt.

    Args:
        sources (List[SourceDoc]): Source documents to summarize.

    Returns:
        List[Dict[str, str]]: A list of JSON-serializable dicts with ``index``, ``title``, ``url``, and
        a truncated ``snippet``.
    """

    payload: List[Dict[str, str]] = []
    for s in sources:
        snippet = s.text[:800]
        payload.append(
            {
                "index": str(s.index),
                "title": s.title,
                "url": s.url,
                "snippet": snippet,
            }
        )
    return payload


def take_notes(llm: OllamaLLM, sources: List[SourceDoc]) -> str:
    """Ask the LLM to produce concise notes with citations.

    Args:
        llm (OllamaLLM): LLM instance to call.
        sources (List[SourceDoc]): Source documents to summarize.

    Returns:
        str: A newline-separated bullet list of notes with citations like ``[3]``.
    """

    import json

    payload = make_sources_payload(sources)
    user = NOTES_USER_TMPL.format(sources_json=json.dumps(payload, ensure_ascii=False))
    notes = llm.chat(system=NOTES_SYS, user=user, temperature=0.2)
    return notes.strip()
