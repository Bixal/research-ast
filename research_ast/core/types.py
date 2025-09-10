"""Typed models used across the research agent."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class SourceDoc(BaseModel):
    """A fetched and extracted source document.

    Args:
        index (int): Stable index used for citations.
        title (str): Page or item title.
        url (str): Canonical URL.
        text (str): Extracted text content (not shown in repr).
    """

    index: int
    title: str
    url: str
    text: str = Field(repr=False)


class Decision(BaseModel):
    """Result of the decider LLM.

    Args:
        answer (str): Final answer text.
        confidence (float): Confidence in [0,1].
        needs_more_search (bool): Whether more searching is needed.
        missing (str): Short description of missing information.
        suggested_queries (List[str]): Follow-up queries to try.
        used_source_indexes (List[int]): Source indexes used for the answer.
    """

    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_more_search: bool
    missing: str
    suggested_queries: List[str]
    used_source_indexes: List[int] = Field(default_factory=list)


class RunState(BaseModel):
    """State accumulated across rounds.

    Tracks the evolving set of sources, notes, and the latest decision.
    """

    goal: str
    round_idx: int
    sources: List[SourceDoc] = Field(default_factory=list)
    notes: str = ""
    answer: str = ""
    confidence: float = 0.0
    used_source_indexes: List[int] = Field(default_factory=list)
