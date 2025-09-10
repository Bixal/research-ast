"""Databricks-focused agent (RSS feed only).

Parses the Databricks docs RSS feed (no pagination) and collects items
within a rolling time window (default 30 days). For each item, it fetches
the article page and extracts readable text; if fetching fails, it falls
back to the feed description. Output is a grouped CSV with columns
Date,Services,Description,Impact,URL using the existing summarizer.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import re
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET
import time

from ..core.config import Settings
from ..core.llm import OllamaLLM
from ..core.types import SourceDoc
from ..summarize.format import changes_table_grouped_csv
from ..web.fetch import fetch_page
from ..web.extract import clean_html_to_text
from .base import Agent


_FEED_URL = "https://docs.databricks.com/aws/en/feed.xml"


class DatabricksAgent(Agent):
    """Collect Databricks release notes via RSS and summarize changes.

    Args:
        settings (Settings): Runtime settings controlling LLM/model and pacing.
        days (int): Rolling time window in days (default 30).
        llm (OllamaLLM | None): Optional LLM instance. If omitted, one is created from settings.
    """

    def __init__(self, settings: Settings, days: int = 30, llm: OllamaLLM | None = None) -> None:
        super().__init__(settings=settings, llm=llm)
        self.days = max(1, int(days))
        # Cache some feed metadata for fallback extraction
        self._feed_cache: dict[str, dict[str, str | list[str]]] = {}

    # Compatibility with base Agent API — deterministic token, no search engine
    def plan_queries(self, goal: str, k: int) -> List[str]:  # type: ignore[override]
        return [f"databricks-release-notes-last-{self.days}-days"]

    def search(self, query: str, limit: int) -> List[Tuple[str, str]]:  # type: ignore[override]
        # We do not use generic search; we read the RSS feed directly.
        return self._load_feed()[:limit]

    def fetch(self, url: str) -> str | None:  # type: ignore[override]
        # Fetch article HTML and fall back to feed description if needed.
        html: str | None
        try:
            html = fetch_page(url)
        except Exception:
            html = None
        if not html:
            meta = self._feed_cache.get(url)
            if meta:
                title = str(meta.get("title", ""))
                date_s = str(meta.get("date", ""))
                desc = str(meta.get("description", ""))
                return f"<html><body><h1>{title}</h1><p>Date: {date_s}</p><div>{desc}</div></body></html>"
        return html

    def extract(self, html_or_text: str) -> str:  # type: ignore[override]
        return clean_html_to_text(html_or_text)

    # Internal helpers
    def _fetch_xml(self, url: str) -> str | None:
        try:
            import httpx  # local import to avoid global dependency at import time
            from ..core.config import get_settings

            s = get_settings()
            headers = {"User-Agent": s.user_agent}
            with httpx.Client(
                follow_redirects=True, timeout=s.request_timeout_s, headers=headers
            ) as client:
                resp = client.get(url)
                time.sleep(s.rate_limit_sleep_s)
                resp.raise_for_status()
                return resp.text
        except Exception:
            return None

    def _load_feed(self) -> List[Tuple[str, str]]:
        """Load the RSS feed and return items within the date window.

        Returns:
            List[Tuple[str, str]]: A list of ``(title, url)`` pairs sorted by date(desc).
        """
        end = date.today()
        start = end - timedelta(days=self.days)

        xml = self._fetch_xml(_FEED_URL)
        if not xml:
            return []
        try:
            root = ET.fromstring(xml)
        except Exception:
            return []

        items: list[tuple[str, str, date, str, list[str]]] = []
        for item in root.findall(".//item"):
            title_el = item.find("title")
            link_el = item.find("link")
            pub_el = item.find("pubDate")
            desc_el = item.find("description")
            cat_els = item.findall("category")

            title = (title_el.text or "").strip() if title_el is not None else ""
            link = (link_el.text or "").strip() if link_el is not None else ""
            pub_raw = (pub_el.text or "").strip() if pub_el is not None else ""
            desc = (desc_el.text or "").strip() if desc_el is not None else ""
            cats = [((c.text or "").strip()) for c in cat_els if (c.text or "").strip()]

            if not title or not link:
                continue

            d: date | None = None
            try:
                dt_full = parsedate_to_datetime(pub_raw)
                if dt_full is not None:
                    d = dt_full.date()
            except Exception:
                d = None

            # Filter by window; allow unknown dates conservatively
            if d is not None and d < start:
                continue

            items.append((title, link, d or end, desc, cats))

        # Sort newest first
        items.sort(key=lambda x: x[2], reverse=True)

        out: list[Tuple[str, str]] = []
        for title, link, d, desc, cats in items:
            self._feed_cache[link] = {
                "title": title,
                "date": d.isoformat(),
                "description": desc,
                "categories": cats,
            }
            out.append((title, link))
        return out

    def _pick_primary_category(self, cats: List[str], title: str, text: str) -> str:
        """Choose a primary category from feed categories or heuristics.

        - Prefer specific categories over generic 'Product'.
        - Normalize known tokens like 'aibi' -> 'AI/BI', 'whatscoming' -> "What's Coming".
        - Fall back to heuristics based on title/text keywords.
        """

        def norm(cat: str) -> str:
            c = cat.strip().lower()
            mapping = {
                "aibi": "AI/BI",
                "genie": "Genie",
                "whatscoming": "What's Coming",
                "delta sharing": "Delta Sharing",
                "assistant": "Assistant",
                "notebooks": "Notebooks",
                "product": "Product",
            }
            return mapping.get(c, cat.strip().title())

        # Prefer non-generic first
        specific = [c for c in cats if c.lower() not in {"product"}]
        if specific:
            return norm(specific[0])
        if cats:
            return norm(cats[0])

        s = f"{title}\n{text}".lower()
        if "delta sharing" in s:
            return "Delta Sharing"
        if "assistant" in s:
            return "Assistant"
        if "notebook" in s or "notebooks" in s:
            return "Notebooks"
        if re.search(r"\bai/bi|aibi\b", s):
            return "AI/BI"
        if "genie" in s:
            return "Genie"
        if "security" in s:
            return "Security"
        if "unity catalog" in s:
            return "Unity Catalog"
        return "Product"

    def _group_sources(self, sources: List[SourceDoc]) -> List[dict]:
        """Group sources by (date, category) for CSV summarization."""
        groups: dict[tuple[str, str], list[SourceDoc]] = {}
        for doc in sources:
            meta = self._feed_cache.get(doc.url) or {}
            date_iso = str(meta.get("date", ""))
            cats = list(meta.get("categories", []) or [])  # type: ignore[arg-type]
            category = self._pick_primary_category([str(c) for c in cats], doc.title, doc.text)
            key = (date_iso, category)
            groups.setdefault(key, []).append(doc)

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

    def run(self, goal: str, logger: Callable[[str], None] | None = None) -> str:  # type: ignore[override]
        """Collect, extract, group, and summarize Databricks release notes.

        Args:
            goal (str): User-facing goal used only for prompt context.
            logger (Callable[[str], None] | None): Optional callable to receive progress messages.

        Returns:
            str: CSV with header ``Date,Services,Description,Impact,URL``.
        """
        from ..core.config import set_runtime_settings

        set_runtime_settings(self.settings)
        log = logger or (lambda msg: None)

        pairs = self._load_feed()
        log(f"Collected {len(pairs)} feed items in {self.days}-day window")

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

        grouped = self._group_sources(sources)
        goal_text = f"Important Databricks updates in the past {self.days} days"
        csv_text = changes_table_grouped_csv(self.llm, grouped, goal=goal_text, days=self.days)
        return csv_text
