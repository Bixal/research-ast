"""HTML to text extraction utilities."""

from __future__ import annotations

import re
from bs4 import BeautifulSoup


def clean_html_to_text(html: str) -> str:
    """Convert HTML to readable plain text.

    Args:
        html (str): Raw HTML text.

    Returns:
        str: A whitespace-collapsed string with scripts/styles removed.

    Notes:
        - Removes ``script``, ``style``, and ``noscript`` tags.
        - Collapses whitespace spans into single spaces.
    """

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text
