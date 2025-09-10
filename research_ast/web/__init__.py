"""Web-specific utilities: search, fetch, extract."""

from .search import PLANNER_SYS, PLANNER_USER_TMPL, search_duckduckgo
from .fetch import fetch_page
from .extract import clean_html_to_text

__all__ = [
    "PLANNER_SYS",
    "PLANNER_USER_TMPL",
    "search_duckduckgo",
    "fetch_page",
    "clean_html_to_text",
]

