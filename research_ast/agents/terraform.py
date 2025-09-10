"""Terraform-focused research agent (CHANGELOG parser).

Fetches Terraform CLI CHANGELOG.md from version branches starting at a
given minor version (default 1.12) and incrementing (1.13, 1.14, ...) until
the branch is missing (404). Parses release sections, categories, and bullet
items, filters by a days-back window, and renders a grouped CSV via LLM.
"""

from __future__ import annotations

from typing import Callable, List, Tuple, Optional, Dict, Any

import re
from datetime import date, datetime, timedelta
import time

from ..core.config import Settings
from ..core.llm import OllamaLLM
from ..core.types import SourceDoc
from ..summarize.format import changes_table_grouped_csv
from .base import Agent


_RAW_URL_TMPL = (
    "https://raw.githubusercontent.com/hashicorp/terraform/refs/heads/v{minor}/CHANGELOG.md"
)
_GITHUB_BLOB_URL_TMPL = (
    "https://github.com/hashicorp/terraform/blob/refs/heads/v{minor}/CHANGELOG.md"
)


def _parse_month_date(txt: str) -> Optional[date]:
    """Parse dates like 'June 11, 2025' or 'May 14, 2025'.

    Args:
        txt (str): Date text to parse.

    Returns:
        date | None: Parsed date or ``None`` if not parseable.
    """
    try:
        dt = datetime.strptime(txt.strip(), "%B %d, %Y").date()
        return dt
    except Exception:
        return None


class TerraformAgent(Agent):
    """Parse Terraform CHANGELOG entries across versions and summarize updates.

    Args:
        settings (Settings): Runtime settings for networking and LLM.
        days (int): Rolling time window to include, in days.
        start_version (str): Minor series to start at (e.g., ``"1.12"``).
        llm (OllamaLLM | None): Optional LLM instance; one is created from settings if omitted.
    """

    def __init__(
        self, settings: Settings, days: int = 30, start_version: str = "1.12", llm: OllamaLLM | None = None
    ) -> None:
        super().__init__(settings=settings, llm=llm)
        self.days = max(1, int(days))
        # start_version like '1.12'
        self.start_version = start_version.strip()

    # Compatibility no-op methods with base Agent
    def plan_queries(self, goal: str, k: int) -> List[str]:  # type: ignore[override]
        return [f"terraform-changelog-since-{self.days}-days-from-{self.start_version}"]

    def search(self, query: str, limit: int) -> List[Tuple[str, str]]:  # type: ignore[override]
        return []

    def fetch(self, url: str) -> str | None:  # type: ignore[override]
        return None

    def extract(self, html_or_text: str) -> str:  # type: ignore[override]
        return html_or_text

    def _fetch_text(self, url: str) -> tuple[Optional[str], Optional[int]]:
        """Fetch raw text with httpx using runtime settings.

        Args:
            url (str): URL to fetch.

        Returns:
            tuple[str | None, int | None]: A tuple of ``(text, status_code)`` where either element may be ``None``
            on error.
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
                code = resp.status_code
                if code == 200:
                    return resp.text, code
                return None, code
        except Exception:
            return None, None

    def _iter_version_texts(self) -> List[tuple[str, str]]:
        """Fetch CHANGELOG.md for each minor version until a 404 is encountered.

        Returns:
            List[tuple[str, str]]: A list of ``(minor_version, markdown)`` pairs in ascending version order.
        """
        m = re.match(r"^(\d+)\.(\d+)$", self.start_version)
        if not m:
            # Fallback to 1.12 if malformed
            major, minor = 1, 12
        else:
            major, minor = int(m.group(1)), int(m.group(2))

        out: list[tuple[str, str]] = []
        while True:
            vstr = f"{major}.{minor}"
            url = _RAW_URL_TMPL.format(minor=vstr)
            text, code = self._fetch_text(url)
            if code == 404:
                break
            if code != 200 or not text:
                # Stop on other errors to avoid infinite loop
                break
            out.append((vstr, text))
            minor += 1
            # Safety valve
            if minor - int(m.group(2) if m else 12) > 50:
                break
        return out

    def _parse_items(self, minor: str, md: str) -> List[Dict[str, Any]]:
        """Parse a CHANGELOG.md for a minor branch into item dicts.

        Args:
            minor (str): Minor version string (e.g., ``"1.14"``).
            md (str): Markdown contents of the changelog file.

        Returns:
            List[Dict[str, Any]]: A list of dicts with keys: ``date`` (date), ``version`` (str),
            ``category`` (str), ``title`` (str), and ``url`` (str).
        """
        items: list[Dict[str, Any]] = []

        # Split into release sections by '## x.y.z (Date)' heading
        rel_re = re.compile(r"^##\s+(\d+\.\d+\.\d+)\s*\(([^)]*)\)\s*$", re.MULTILINE)
        matches = list(rel_re.finditer(md))
        if not matches:
            return items

        def section_text(i: int) -> str:
            start = matches[i].end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
            return md[start:end]

        for i, m in enumerate(matches):
            version = m.group(1)
            date_raw = (m.group(2) or "").strip()
            if not date_raw or date_raw.lower() == "unreleased":
                rel_date: Optional[date] = None
            else:
                rel_date = _parse_month_date(date_raw)

            sec = section_text(i)
            # Find category blocks by uppercase lines ending with ':'
            cat_re = re.compile(r"^([A-Z][A-Z\s/+'`-]+):\s*$", re.MULTILINE)
            cat_matches = list(cat_re.finditer(sec))
            # If no explicit categories, treat whole section as "General"
            if not cat_matches:
                cat_matches = []
                # Create a single pseudo block covering whole section
                class _Pseudo:
                    def __init__(self, start: int, end: int) -> None:
                        self._start = start
                        self._end = end

                    def start(self) -> int:  # type: ignore[no-untyped-def]
                        return self._start

                    def end(self) -> int:  # type: ignore[no-untyped-def]
                        return self._end

                    def group(self, _: int) -> str:  # type: ignore[no-untyped-def]
                        return "GENERAL"

                cat_matches = [_Pseudo(0, len(sec))]  # type: ignore[assignment]

            def cat_block_text(j: int) -> str:
                start = cat_matches[j].end()
                end = cat_matches[j + 1].start() if j + 1 < len(cat_matches) else len(sec)
                return sec[start:end]

            for j, cm in enumerate(cat_matches):
                cat_raw = cm.group(1) if hasattr(cm, "group") else "GENERAL"
                cat_name = cat_raw.strip().title().replace("`", "")
                block = cat_block_text(j)
                # Extract bullet paragraphs
                bullets: list[str] = []
                current: list[str] = []
                for ln in block.splitlines():
                    if re.match(r"^\s*[\-*]\s+", ln):
                        if current:
                            bullets.append(" ".join(current).strip())
                            current = []
                        current.append(re.sub(r"^\s*[\-*]\s+", "", ln).strip())
                    else:
                        if ln.strip() == "":
                            if current:
                                bullets.append(" ".join(current).strip())
                                current = []
                        else:
                            if current:
                                current.append(ln.strip())
                if current:
                    bullets.append(" ".join(current).strip())

                for b in bullets:
                    # Extract first URL if present (markdown links or bare URLs)
                    url = None
                    m1 = re.search(r"\((https?://[^)\s]+)\)", b)
                    if m1:
                        url = m1.group(1)
                    else:
                        m2 = re.search(r"(https?://[^\s)]+)", b)
                        if m2:
                            url = m2.group(1)
                    if not url:
                        url = _GITHUB_BLOB_URL_TMPL.format(minor=minor)

                    title = f"{version} - {cat_name}: {b}"
                    items.append({
                        "date": rel_date,
                        "version": version,
                        "category": cat_name,
                        "title": title,
                        "url": url,
                    })

        return items

    def _group_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Group by (date, version, category) for CSV summarization.

        Returns:
            List[Dict[str, Any]]: A list of groups with keys: ``date``, ``version``, ``category``, and
            ``items`` (a compact list suitable for prompting).
        """
        groups: dict[tuple[str, str, str], list[Dict[str, Any]]] = {}
        for it in items:
            d: Optional[date] = it.get("date")
            date_iso = d.isoformat() if isinstance(d, date) else ""
            ver = str(it.get("version", "") or "")
            cat = str(it.get("category", "General") or "General")
            key = (date_iso, ver, cat)
            groups.setdefault(key, []).append(it)

        # Build output groups sorted by date desc
        out: list[Dict[str, Any]] = []
        def _sort_key(k: tuple[str, str, str]):
            return (k[0], k[1], k[2])
        for (date_iso, version, category) in sorted(groups.keys(), key=_sort_key, reverse=True):
            items_payload = []
            for idx, it in enumerate(groups[(date_iso, version, category)], start=1):
                items_payload.append({
                    "index": str(idx),
                    "title": it["title"],
                    "url": it["url"],
                })
            out.append({"date": date_iso, "version": version, "category": category, "items": items_payload})
        return out

    def run(self, goal: str, logger: Callable[[str], None] | None = None) -> str:  # type: ignore[override]
        """Collect, parse, filter, group, and summarize Terraform CHANGELOG items.

        Args:
            goal (str): User-facing goal used for prompt context only.
            logger (Callable[[str], None] | None): Optional callable to receive progress messages.

        Returns:
            str: CSV text with header ``Date,Version,Services,Description,Impact,URL``.
        """
        from ..core.config import set_runtime_settings

        set_runtime_settings(self.settings)
        log = logger or (lambda msg: None)

        # Fetch changelogs across minor versions
        version_texts = self._iter_version_texts()
        log(f"Fetched {len(version_texts)} minor version changelogs starting from {self.start_version}")

        # Parse and filter items by date window
        end = date.today()
        start = end - timedelta(days=self.days)
        raw_items: list[Dict[str, Any]] = []
        for minor, md in version_texts:
            parsed = self._parse_items(minor, md)
            for it in parsed:
                d: Optional[date] = it.get("date")
                if d is None:
                    continue  # skip unreleased
                if start <= d <= end:
                    raw_items.append(it)
        log(f"Collected {len(raw_items)} items within {self.days}-day window")

        # Group and summarize via LLM
        grouped = self._group_items(raw_items)
        goal = f"Important Terraform updates in the past {self.days} days"
        # Use Terraform-specific CSV with Version column
        from ..summarize.format import changes_table_grouped_csv_with_version
        csv_text = changes_table_grouped_csv_with_version(self.llm, grouped, goal=goal, days=self.days)
        return csv_text
