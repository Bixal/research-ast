"""HTTP fetching with polite defaults and retries."""

from __future__ import annotations

import time
from typing import Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from ..core.config import get_settings


class NonHtmlContent(Exception):
    """Raised when a response is not HTML."""


def _is_html(response: httpx.Response) -> bool:
    """Return True if the response is HTML or XHTML-like content."""

    ctype = response.headers.get("content-type", "").lower()
    return "text/html" in ctype or "application/xhtml" in ctype


@retry(
    retry=retry_if_exception_type((httpx.HTTPError, NonHtmlContent)),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    stop=stop_after_attempt(3),
    reraise=True,
)
def fetch_page(url: str) -> Optional[str]:
    """Fetch a URL and return HTML text.

    Args:
        url (str): The URL to fetch.

    Returns:
        Optional[str]: The HTML response text trimmed to ``read_max_chars`` if content is HTML,
        or ``None`` if the response is not HTML.

    Raises:
        httpx.HTTPError: On HTTP errors (retries applied).
        NonHtmlContent: When the response content-type is not HTML (retries applied).

    Notes:
        Applies a small sleep for rate limiting between requests.
    """

    settings = get_settings()
    headers = {"User-Agent": settings.user_agent}

    with httpx.Client(follow_redirects=True, timeout=settings.request_timeout_s, headers=headers) as client:
        resp = client.get(url)
        # Rate limit between requests
        time.sleep(settings.rate_limit_sleep_s)
        resp.raise_for_status()
        if not _is_html(resp):
            # Not HTML, skip without raising further on retry
            raise NonHtmlContent("Non-HTML content")

        text = resp.text
        if len(text) > settings.read_max_chars:
            text = text[: settings.read_max_chars]
        return text
