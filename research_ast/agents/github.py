"""GitHub-focused research agent (RSS only).

Removes generic web search. Instead, it scrapes the official GitHub
Changelog RSS feed (with pagination via ``?paged=``) and collects all
items within the requested time window (default 30 days). For each feed
item, it fetches the article page to extract text; if fetching fails, it
falls back to the feed description. The output is a Markdown table with
one row per feed item in range, followed by a Sources list.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import re
from datetime import date, timedelta
from xml.etree import ElementTree as ET
from email.utils import parsedate_to_datetime
import time

from ..core.config import Settings
from ..core.llm import OllamaLLM
from ..core.types import RunState, SourceDoc
from ..summarize.format import (
    changes_table_markdown,
    changes_table_grouped_markdown,
    changes_table_grouped_csv,
)
from ..web.fetch import fetch_page
from ..web.extract import clean_html_to_text
from .base import Agent


_CHANGELOG_URL = "https://github.blog/changelog/"


def _list_changelog(days: int, limit: int) -> List[Tuple[str, str]]:
    """Deprecated helper retained for compatibility; use GitHubAgent._load_feed()."""
    return []


# No enterprise/newsroom scraping; RSS-only approach for determinism.


class GitHubAgent(Agent):
    """Collect GitHub updates via RSS and summarize changes.

    Args:
        settings (Settings): Runtime settings controlling LLM/model and pacing.
        days (int): Rolling time window in days (default 30).
        llm (OllamaLLM | None): Optional LLM instance. If omitted, one is created from settings.
    """

    def __init__(self, settings: Settings, days: int = 30, llm: OllamaLLM | None = None) -> None:
        super().__init__(settings=settings, llm=llm)
        self.days = days
        self._feed_cache: dict[str, dict[str, str]] = {}

    # No month tokens required; time window applied from RSS pubDate.

    def plan_queries(self, goal: str, k: int) -> List[str]:  # type: ignore[override]
        """Return a deterministic token; the agent reads the RSS feed directly."""
        return [f"github-changelog-feed-last-{self.days}-days"]

    def _fetch_xml(self, url: str) -> str | None:
        """Fetch raw XML/text for RSS endpoints.

        Args:
            url (str): RSS endpoint URL.

        Returns:
            str | None: The response text for a successful request; otherwise ``None``.
        """
        try:
            import httpx  # local import
            from ..core.config import get_settings

            s = get_settings()
            headers = {"User-Agent": s.user_agent}
            with httpx.Client(
                follow_redirects=True,
                timeout=s.request_timeout_s,
                headers=headers,
            ) as client:
                resp = client.get(url)
                time.sleep(s.rate_limit_sleep_s)
                resp.raise_for_status()
                return resp.text
        except Exception:
            return None

    def _load_feed(self) -> List[Tuple[str, str]]:
        """Load paginated RSS feed and cache meta for items within the window.

        Returns:
            List[Tuple[str, str]]: A list of ``(title, url)`` tuples sorted descending by date. Pagination
            stops once a page contains an item older than the window start.
        """
        end = date.today()
        start = end - timedelta(days=max(1, self.days))

        items: list[tuple[str, str, date, str]] = []
        seen_links: set[str] = set()

        # Iterate pages until we cross outside the date window
        page = 1
        max_pages = 50  # safety valve
        while page <= max_pages:
            feed_url = f"{_CHANGELOG_URL}feed/?paged={page}"
            xml = self._fetch_xml(feed_url)
            if not xml:
                break
            try:
                root = ET.fromstring(xml)
            except Exception:
                break

            page_items = root.findall(".//item")
            if not page_items:
                break

            hit_older = False
            for item in page_items:
                title_el = item.find("title")
                link_el = item.find("link")
                pub_el = item.find("pubDate")
                desc_el = item.find("description")
                title = (title_el.text or "").strip() if title_el is not None else ""
                link = (link_el.text or "").strip() if link_el is not None else ""
                pub_raw = (pub_el.text or "").strip() if pub_el is not None else ""
                desc = (desc_el.text or "").strip() if desc_el is not None else ""
                if not title or not link:
                    continue
                dt: date | None = None
                try:
                    dt_full = parsedate_to_datetime(pub_raw)
                    if dt_full is not None:
                        dt = dt_full.date()
                except Exception:
                    dt = None

                if dt is not None and dt < start:
                    # We have crossed outside the window; mark so we can stop after this page
                    hit_older = True
                # Include items only within window or without a parseable date (conservative include)
                if dt is None or (start <= dt <= end):
                    if link not in seen_links:
                        items.append((title, link, dt or end, desc))
                        seen_links.add(link)

            if hit_older:
                break
            page += 1

        # Sort by date desc
        items.sort(key=lambda x: x[2], reverse=True)

        # Populate cache and shape output tuples
        out: list[Tuple[str, str]] = []
        for title, link, d, desc in items:
            self._feed_cache[link] = {
                "title": title,
                "date": d.isoformat(),
                "description": desc,
            }
            out.append((title, link))
        return out

    def search(self, query: str, limit: int) -> List[Tuple[str, str]]:
        """Return recent changelog items; retained for abstract compatibility."""
        return self._load_feed()[:limit]

    def fetch(self, url: str) -> str | None:
        """Fetch article HTML; fall back to feed description content when missing.

        Args:
            url (str): Article URL from the RSS item.

        Returns:
            str | None: Raw HTML, or a minimal HTML wrapper around the feed description, or ``None``.
        """
        html: str | None
        try:
            html = fetch_page(url)
        except Exception:
            html = None
        if not html:
            meta = self._feed_cache.get(url)
            if meta:
                title = meta.get("title", "")
                date_s = meta.get("date", "")
                desc = meta.get("description", "")
                # Wrap description in simple HTML so extractor yields readable text with date present
                return f"<html><body><h1>{title}</h1><p>Date: {date_s}</p><div>{desc}</div></body></html>"
        return html

    def extract(self, html_or_text: str) -> str:
        """Extract readable text from fetched HTML."""
        return clean_html_to_text(html_or_text)

    def render(self, state: RunState) -> str:
        """Render a Markdown table followed by a Sources list."""
        goal = f"Important GitHub updates in the past {self.days} days"
        md = changes_table_markdown(self.llm, state.sources, goal=goal, days=self.days)
        # Append sources list for traceability
        sources_lines = ["\n\nSources"] + [f"- [{s.index}] {s.url}" for s in state.sources]
        return md.strip() + "\n" + "\n".join(sources_lines) + "\n"

    # Override the generic plan/search/decide loop: RSS-only collection
    def run(self, goal: str, logger: Callable[[str], None] | None = None) -> str:  # type: ignore[override]
        """Collect, extract, group, and summarize GitHub changelog items.

        Args:
            goal (str): User-facing goal used only for prompt context.
            logger (Callable[[str], None] | None): Optional callable to receive progress messages.

        Returns:
            str: Grouped CSV text with header ``Date,Services,Description,Impact,URL``.
        """
        from ..core.config import set_runtime_settings

        set_runtime_settings(self.settings)
        log = logger or (lambda msg: None)

        # Load all items within the date window via paged RSS
        pairs = self._load_feed()
        log(f"Collected {len(pairs)} feed items in {self.days}-day window")

        # Fetch and extract each item
        sources: List[SourceDoc] = []
        next_index = 1
        total = len(pairs)
        for i, (title, url) in enumerate(pairs, start=1):
            log(f"[{i}/{total}] Fetching: {title}")
            try:
                raw = self.fetch(url)
            except Exception:
                raw = None
            if not raw:
                continue
            text = self.extract(raw)
            if not text:
                continue
            sources.append(SourceDoc(index=next_index, title=title, url=url, text=text))
            next_index += 1

        # Group by (date, category) and render CSV with one row per group
        grouped = self._group_sources(sources)
        goal = f"Important GitHub updates in the past {self.days} days"
        csv_text = changes_table_grouped_csv(self.llm, grouped, goal=goal, days=self.days)
        return csv_text

    def _group_sources(self, sources: List[SourceDoc]) -> List[dict]:
        """Group sources by (date, category) to reduce rows.

        Notes:
            - Date is taken from feed cache if available; otherwise parsed from text fallback.
            - Category is derived from title/text using simple keyword heuristics.

        Returns:
            List[dict]: A list of group dicts: ``{"date", "category", "items"}``.
        """
        def parse_date_iso(text: str) -> str | None:
            m = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", text)
            if m:
                return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
            return None

        def categorize(title: str, text: str) -> str:
            s = f"{title}\n{text}".lower()
            # Specific first
            if "dependabot" in s:
                return "Dependabot"
            if "codespaces" in s:
                return "Codespaces"
            if "copilot" in s:
                return "Copilot"
            if "actions" in s:
                return "Actions"
            if "security" in s or "secret" in s:
                return "Security"
            if "issues" in s:
                return "Issues"
            if "pull request" in s or re.search(r"\bprs?\b", s):
                return "Pull Requests"
            if "enterprise" in s:
                return "Enterprise"
            if re.search(r"\bapi\b", s):
                return "API"
            if "packages" in s:
                return "Packages"
            if "pages" in s:
                return "Pages"
            if re.search(r"\brepository|repositories\b", s):
                return "Repositories"
            if "organization" in s or "orgs" in s:
                return "Organizations"
            if re.search(r"\bmobile|android|ios\b", s):
                return "Mobile"
            if re.search(r"\bgit\b", s):
                return "Git"
            if "apps" in s or "github app" in s:
                return "Apps"
            return "General"

        groups: dict[tuple[str, str], list[SourceDoc]] = {}
        for doc in sources:
            feed_meta = self._feed_cache.get(doc.url) or {}
            date_iso = feed_meta.get("date") or parse_date_iso(doc.text) or ""
            cat = categorize(doc.title, doc.text)
            key = (date_iso, cat)
            groups.setdefault(key, []).append(doc)

        # Build LLM payload
        out: list[dict] = []
        def _sort_key(k: tuple[str, str]):
            return (k[0], k[1])
        for (date_iso, category) in sorted(groups.keys(), key=_sort_key, reverse=True):
            items = []
            for d in groups[(date_iso, category)]:
                items.append(
                    {
                        "index": d.index,
                        "title": d.title,
                        "url": d.url,
                        "snippet": d.text[:1000],
                    }
                )
            out.append({"date": date_iso, "category": category, "items": items})
        return out

    # Date filtering on candidates before dedupe
    def dedupe(self, existing: List["SourceDoc"], candidates: List["SourceDoc"]):  # type: ignore[override]
        """Filter candidates to the time window and then dedupe normally."""
        from ..core.types import SourceDoc

        def parse_date(text: str) -> date | None:
            # ISO date
            m = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", text)
            if m:
                try:
                    return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                except Exception:
                    pass
            # Month name day, year
            months = {
                "january": 1,
                "february": 2,
                "march": 3,
                "april": 4,
                "may": 5,
                "june": 6,
                "july": 7,
                "august": 8,
                "september": 9,
                "october": 10,
                "november": 11,
                "december": 12,
                "jan": 1,
                "feb": 2,
                "mar": 3,
                "apr": 4,
                "jun": 6,
                "jul": 7,
                "aug": 8,
                "sep": 9,
                "sept": 9,
                "oct": 10,
                "nov": 11,
                "dec": 12,
            }
            m = re.search(
                r"\b(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2}),\s*(20\d{2})\b",
                text,
                re.IGNORECASE,
            )
            if m:
                try:
                    mon = months[m.group(1).lower()]
                    day = int(m.group(2))
                    year = int(m.group(3))
                    return date(year, mon, day)
                except Exception:
                    pass
            # Month name year (fallback day=1)
            m = re.search(
                r"\b(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(20\d{2})\b",
                text,
                re.IGNORECASE,
            )
            if m:
                try:
                    mon = months[m.group(1).lower()]
                    year = int(m.group(2))
                    return date(year, mon, 1)
                except Exception:
                    pass
            return None

        end = date.today()
        start = end.fromordinal(end.toordinal() - max(1, self.days))

        filtered: List[SourceDoc] = []
        for doc in candidates:
            dt = parse_date(doc.text)
            if dt is None:
                filtered.append(doc)  # keep unknowns
            elif start <= dt <= end:
                filtered.append(doc)
            else:
                continue
        # Now dedupe normally
        return super().dedupe(existing, filtered)
