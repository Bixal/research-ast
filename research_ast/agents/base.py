"""Agent base class and common helpers."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from typing import Callable, List, Tuple

from rapidfuzz import fuzz

from ..core.config import Settings, set_runtime_settings
from ..core.llm import OllamaLLM
from ..core.types import Decision, RunState, SourceDoc
from ..summarize.decide import decide as decide_fn
from ..summarize.notes import take_notes as take_notes_fn
from ..web.search import PLANNER_SYS, PLANNER_USER_TMPL


def plan_queries(llm: OllamaLLM, goal: str, k: int) -> List[str]:
    """Plan focused search queries for a goal.

    Args:
        llm (OllamaLLM): LLM instance used to transform the goal into queries.
        goal (str): The research objective, potentially including time bounds.
        k (int): The maximum number of queries to return.

    Returns:
        List[str]: A list of up to ``k`` deduplicated, normalized web search queries.

    Notes:
        The function is robust to markdown code fences and non-strict JSON by
        attempting to extract an array segment or quoted strings, and falling
        back to bullet-parsed lines when necessary.
    """

    import json
    import re as _re
    from datetime import date

    def _normalize(s: str) -> str:
        s = _re.sub(r"\s+", " ", s).strip()
        s = s.strip("`\"'")
        return s

    def _extract_array_text(text: str) -> str | None:
        m = _re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text, _re.IGNORECASE)
        if m:
            return m.group(1)
        m = _re.search(r"(\[[\s\S]*\])", text)
        if m:
            return m.group(1)
        return None

    today = date.today()
    user = PLANNER_USER_TMPL.format(
        goal=goal, k=k, today=today.isoformat(), today_year=today.year
    )
    raw = llm.chat(system=PLANNER_SYS, user=user, temperature=0.2).strip()

    try:
        arr = json.loads(raw)
        if isinstance(arr, list):
            out = []
            seen = set()
            for x in arr:
                q = _normalize(str(x))
                if q and q.lower() not in seen:
                    out.append(q)
                    seen.add(q.lower())
            return out[:k]
    except Exception:
        pass

    segment = _extract_array_text(raw)
    if segment:
        try:
            arr = json.loads(segment)
            if isinstance(arr, list):
                out = []
                seen = set()
                for x in arr:
                    q = _normalize(str(x))
                    if q and q.lower() not in seen:
                        out.append(q)
                        seen.add(q.lower())
                if out:
                    return out[:k]
        except Exception:
            items = _re.findall(r'"([\s\S]*?)"', segment)
            out = []
            seen = set()
            for item in items:
                q = _normalize(item)
                if q and q.lower() not in seen:
                    out.append(q)
                    seen.add(q.lower())
            if out:
                return out[:k]

    bad_prefixes = ("```", "[", "]")
    lines = [
        _normalize(ln)
        for ln in raw.splitlines()
        if ln.strip() and not ln.strip().startswith(bad_prefixes)
    ]
    lines = [ln.rstrip(",") for ln in lines if ln not in (",",)]
    out: List[str] = []
    seen: set[str] = set()
    for ln in lines:
        ln = _re.sub(r"^(?:[-*•\d.\)\(]+\s*)", "", ln).strip()
        if ln and ln.lower() not in seen:
            out.append(ln)
            seen.add(ln.lower())
    return out[:k]


def _normalize_url(url: str) -> str:
    """Normalize a URL for stable comparisons.

    Args:
        url (str): The URL to normalize.

    Returns:
        str: A lowercased URL without trailing slash, fragment, or common tracking
        parameters (e.g., ``utm_*``, ``ref``).
    """

    url = url.strip().lower()
    url = re.sub(r"#[\w\-]*$", "", url)
    url = re.sub(r"[?&](utm_[^=&]+|ref|referrer)=[^&]*", "", url)
    url = url.rstrip("/")
    return url


def _dedupe_sources(existing: List[SourceDoc], candidates: List[SourceDoc]) -> List[SourceDoc]:
    """Deduplicate sources by normalized URL and fuzzy-matched title.

    Args:
        existing (List[SourceDoc]): Sources already collected.
        candidates (List[SourceDoc]): New candidate sources to consider.

    Returns:
        List[SourceDoc]: A new list containing ``existing`` plus non-duplicate items from
        ``candidates``. Duplicates are detected by normalized URL equality
        and by high-similarity title matches (RapidFuzz ratio >= 90).
    """

    url_seen = {_normalize_url(s.url): s.index for s in existing}
    titles = [(s.title, s.index) for s in existing]

    out = list(existing)
    for cand in candidates:
        nurl = _normalize_url(cand.url)
        if nurl in url_seen:
            continue
        dup_by_title = False
        for title, _ in titles:
            if fuzz.ratio(title, cand.title) >= 90:
                dup_by_title = True
                break
        if dup_by_title:
            continue
        out.append(cand)
        url_seen[nurl] = cand.index
        titles.append((cand.title, cand.index))
    return out


def render_answer(state: RunState) -> str:
    """Render the final answer with a Sources section.

    Args:
        state (RunState): Run state including the answer, sources, and used indexes.

    Returns:
        str: A newline-terminated string with the answer text followed by a
        ``Sources`` list listing only the used source indexes (or all sources
        if no used list is present).
    """

    lines: List[str] = []
    lines.append(state.answer.strip())
    lines.append("")
    lines.append("Sources")
    used = state.used_source_indexes or [s.index for s in state.sources]
    used_set = set(used)
    for s in state.sources:
        if s.index in used_set:
            lines.append(f"- [{s.index}] {s.url}")
    return "\n".join(lines).strip() + "\n"


class Agent(ABC):
    """Extensible base Agent for different source domains.

    Subclasses should implement minimal source hooks (``search`` and ``fetch``)
    and optionally override ``extract``, ``dedupe``, ``render``, or the overall
    ``run`` method for specialized workflows.
    """

    def __init__(self, settings: Settings, llm: OllamaLLM | None = None) -> None:
        self.settings = settings
        self.llm = llm or OllamaLLM(model=settings.ollama_model, host=settings.ollama_host)

    # Planning and synthesis hooks
    def plan_queries(self, goal: str, k: int) -> List[str]:
        """Plan queries using the shared prompt.

        Args:
            goal (str): The research goal.
            k (int): Maximum number of queries to return.

        Returns:
            List[str]: A list of queries to search.
        """

        return plan_queries(self.llm, goal, k)

    def take_notes(self, sources: List[SourceDoc]) -> str:
        """Summarize sources into concise notes with citations."""
        return take_notes_fn(self.llm, sources)

    def decide(self, goal: str, notes: str) -> Decision:
        """Produce a decision from notes, including confidence and follow-ups."""
        return decide_fn(self.llm, goal, notes)

    # Source handling hooks
    @abstractmethod
    def search(self, query: str, limit: int) -> List[Tuple[str, str]]:
        """Return list of (title, url) for a query."""

    @abstractmethod
    def fetch(self, url: str) -> str | None:
        """Fetch raw content from a URL-like identifier."""

    def extract(self, html_or_text: str) -> str:
        """Default extraction is identity; override for HTML parsing when needed."""
        return html_or_text

    def dedupe(self, existing: List[SourceDoc], candidates: List[SourceDoc]) -> List[SourceDoc]:
        """Deduplicate candidate sources by URL and title similarity."""
        return _dedupe_sources(existing, candidates)

    def render(self, state: RunState) -> str:
        """Render the final answer text with sources."""
        return render_answer(state)

    def run(self, goal: str, logger: Callable[[str], None] | None = None) -> str:
        """Default multi-round plan/search/fetch/summarize/decide loop.

        Args:
            goal (str): Research task or question.
            logger (Callable[[str], None] | None): Optional callable to receive progress messages.

        Returns:
            str: The rendered answer including a Sources section.
        """
        set_runtime_settings(self.settings)
        log = logger or (lambda msg: None)

        state = RunState(goal=goal, round_idx=0)
        seen_queries: set[str] = set()
        next_index = 1

        for r in range(1, self.settings.max_rounds + 1):
            state.round_idx = r
            planned = self.plan_queries(goal, self.settings.queries_per_round)
            planned = [q for q in planned if q and q.lower() not in seen_queries]
            for q in planned:
                seen_queries.add(q.lower())
            log(f"Round {r}: planned queries -> {planned}")

            all_new: List[SourceDoc] = []
            for q in planned:
                try:
                    results = self.search(q, self.settings.pages_per_query)
                except Exception:
                    results = []
                log(f"Links for '{q}': {len(results)}")
                new_batch: List[SourceDoc] = []
                for title, url in results[: self.settings.pages_per_query]:
                    try:
                        raw = self.fetch(url)
                    except Exception:
                        raw = None
                    if not raw:
                        continue
                    text = self.extract(raw)
                    if not text:
                        continue
                    new_batch.append(
                        SourceDoc(index=next_index, title=title, url=url, text=text)
                    )
                    next_index += 1
                all_new = self.dedupe(all_new, new_batch)
                time.sleep(self.settings.rate_limit_sleep_s)

            before = len(state.sources)
            state.sources = self.dedupe(state.sources, all_new)
            after = len(state.sources)
            log(f"Collected {after - before} new sources (total={after})")

            if not state.sources:
                continue

            state.notes = self.take_notes(state.sources)
            decision = self.decide(goal, state.notes)
            state.answer = decision.answer
            state.confidence = float(decision.confidence)
            state.used_source_indexes = list(decision.used_source_indexes)

            log(
                f"Decision: confidence={state.confidence:.2f}, needs_more_search={decision.needs_more_search}"
            )
            if decision.needs_more_search is False and state.confidence >= self.settings.min_confidence:
                break

            sug = [q for q in decision.suggested_queries if q and q.lower() not in seen_queries]
            for q in sug:
                seen_queries.add(q.lower())
            if decision.needs_more_search:
                miss = (decision.missing or "").strip()
                if miss or sug:
                    log(f"Continuing: missing='{miss}' suggested={sug}")
            if not sug:
                break

        return self.render(state)
