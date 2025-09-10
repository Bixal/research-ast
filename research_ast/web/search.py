"""Search utilities and planner prompt templates."""

from __future__ import annotations

import time
import urllib.parse
from typing import List, Tuple

import httpx
from bs4 import BeautifulSoup

from ..core.config import get_settings

# Planner prompts
PLANNER_SYS: str = (
    "You turn goals into focused web search queries. Prefer specific entities and "
    "disambiguation. Return a JSON array of strings. "
    "For general knowledge questions, use simple, direct queries without site filters. "
    "For research about recent developments, use site filters like site:github.blog, "
    "site:github.com, site:azure.microsoft.com when helpful. For changelog/update queries, "
    "prefer synonyms such as 'changelog', 'release notes', 'what's new', 'announcements', "
    "'roadmap', and include time bounds when given."
)

PLANNER_USER_TMPL: str = (
    "Today is {today}.\n"
    "Goal: {goal}\n"
    "Return at most {k} non-overlapping, specific web search queries as a JSON array of strings.\n"
    "For general questions about concepts/technologies, use simple queries without site filters or dates.\n"
    "For recent updates/changes, convert relative timeframes into explicit dates and use appropriate site filters.\n"
    "Examples:\n"
    "- General: 'What is TypeScript?' -> ['TypeScript programming language', 'TypeScript tutorial', 'TypeScript vs JavaScript']\n"
    "- Updates: 'Python 3.13 changes' -> ['Python 3.13 release notes site:python.org', 'Python 3.13 new features {today_year}']\n"
    "Prefer proper nouns and disambiguation when needed."
)


def _resolve_duckduckgo_href(href: str) -> str:
    """Resolve DuckDuckGo redirector links to final URLs.

    Args:
        href (str): The raw hyperlink from the results page.

    Returns:
        str: A direct URL if the link is a DuckDuckGo redirector; otherwise the
        original input ``href``.
    """

    try:
        parsed = urllib.parse.urlparse(href)
        # DDG link redirector commonly at /l/?uddg=<url>
        if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
            qs = urllib.parse.parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                return urllib.parse.unquote(qs["uddg"][0])
    except Exception:
        pass
    return href


def search_duckduckgo(query: str, limit: int) -> List[Tuple[str, str]]:
    """Search DuckDuckGo HTML endpoint and return results.

    Args:
        query (str): Search query string.
        limit (int): Maximum number of search results to return.

    Returns:
        List[Tuple[str, str]]: A list of ``(title, url)`` tuples.

    Notes:
        Uses a conservative timeout, a polite user-agent, and a small sleep
        for rate limiting.
    """

    settings = get_settings()
    headers = {"User-Agent": settings.user_agent}
    params = {"q": query}

    with httpx.Client(follow_redirects=True, timeout=settings.request_timeout_s, headers=headers) as client:
        resp = client.get(settings.search_url, params=params)
        resp.raise_for_status()
        time.sleep(settings.rate_limit_sleep_s)

    soup = BeautifulSoup(resp.text, "html.parser")
    results: List[Tuple[str, str]] = []
    for a in soup.select("a.result__a"):
        title = a.get_text(strip=True)
        href = a.get("href") or ""
        if not href or not title:
            continue
        url = _resolve_duckduckgo_href(href)
        results.append((title, url))
        if len(results) >= limit:
            break
    return results
