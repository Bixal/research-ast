"""Formatting helpers: produce Markdown tables for change logs."""

from __future__ import annotations

from typing import List, Dict, Any

from ..core.llm import OllamaLLM
from ..core.types import SourceDoc


CHANGES_TABLE_SYS = (
    "You write concise change logs as Markdown tables. "
    "Return only a Markdown table with columns: Date | Services | Description | Impact | URL. "
    "Generate exactly one row per input source item; do not omit items. "
    "Sort rows by Date descending when possible. "
    "Services is a short category like 'Copilot', 'Git', 'Issues', 'Security', 'Actions', 'New Feature'. "
    "Description is a one-sentence summary of what changed and why it matters. "
    "Impact must call out enterprise and FedRAMP/security implications clearly."
)

CHANGES_TABLE_USER_TMPL = (
    "Goal: {goal}\n"
    "Use only the following sources (index, title, url, snippet). "
    "Produce exactly one table row per source. If a publication date is present, put it in Date as YYYY-MM-DD; otherwise leave Date blank. "
    "Set URL to the source url. Keep Services concise.\n\n"
    "Sources JSON:\n{sources_json}"
)


def changes_table_markdown(llm: OllamaLLM, sources: List[SourceDoc], goal: str, days: int) -> str:
    """Generate a Markdown table with one row per source item.

    Args:
        llm (OllamaLLM): LLM instance used to render the table.
        sources (List[SourceDoc]): Source documents to include (one row per item).
        goal (str): Prompt context describing the target summary.
        days (int): Rolling time window used for context only.

    Returns:
        str: Markdown table text with columns ``Date | Services | Description | Impact | URL``.
    """

    import json

    payload: List[Dict[str, str]] = []
    for s in sources:
        payload.append(
            {
                "index": str(s.index),
                "title": s.title,
                "url": s.url,
                "snippet": s.text[:1000],
            }
        )

    user = CHANGES_TABLE_USER_TMPL.format(
        goal=goal, days=days, sources_json=json.dumps(payload, ensure_ascii=False)
    )
    table = llm.chat(system=CHANGES_TABLE_SYS, user=user, temperature=0.2)
    return table.strip()


# Grouped table generation: one row per (date, category) group
CHANGES_TABLE_GROUPED_SYS = (
    "You write concise change logs as Markdown tables. "
    "Return only a Markdown table with columns: Date | Services | Description | Impact | URL. "
    "Generate exactly one row per input group; do not omit groups. "
    "Sort rows by Date descending when possible. "
    "Use the provided group Date and Services values as-is. "
    "Description should briefly summarize all items in the group, highlighting the common theme. "
    "Impact must call out enterprise and FedRAMP/security implications clearly. "
    "Set URL to the first item URL in the group."
)

CHANGES_TABLE_GROUPED_USER_TMPL = (
    "Goal: {goal}\n"
    "You are given grouped sources by date and category. "
    "Produce exactly one table row per group using the group 'date' and 'category' for Date and Services.\n\n"
    "Groups JSON:\n{groups_json}"
)


def changes_table_grouped_markdown(
    llm: OllamaLLM, groups: List[Dict[str, Any]], goal: str, days: int
) -> str:
    """Generate a Markdown table with one row per (date, category) group.

    Args:
        llm (OllamaLLM): LLM instance used to render the table.
        groups (List[Dict[str, Any]]): Grouped items containing ``date``, ``category``, and compact ``items``.
        goal (str): Prompt context describing the target summary.
        days (int): Rolling time window used for context only.

    Returns:
        str: Markdown table text with columns ``Date | Services | Description | Impact | URL``.
    """

    import json

    # Keep payload reasonably small per item
    compact_groups: List[Dict[str, Any]] = []
    for g in groups:
        items = []
        for it in g.get("items", []):
            items.append(
                {
                    "index": str(it.get("index")),
                    "title": it.get("title", ""),
                    "url": it.get("url", ""),
                    "snippet": (it.get("snippet", "") or "")[:800],
                }
            )
        compact_groups.append({"date": g.get("date", ""), "category": g.get("category", ""), "items": items})

    user = CHANGES_TABLE_GROUPED_USER_TMPL.format(
        goal=goal, days=days, groups_json=json.dumps(compact_groups, ensure_ascii=False)
    )
    table = llm.chat(system=CHANGES_TABLE_GROUPED_SYS, user=user, temperature=0.2)
    return table.strip()


# CSV generation: one row per (date, category) group
CHANGES_TABLE_GROUPED_CSV_SYS = (
    "You write concise change logs as CSV. "
    "Return only CSV with header: Date,Services,Description,Impact,URL. "
    "Generate exactly one row per input group; do not omit groups. "
    "Use the provided group 'date' as Date and 'category' as Services. "
    "Description should summarize all items in the group; Impact must call out enterprise and FedRAMP/security implications clearly. "
    "Set URL to the first item URL in the group. "
    "Groups include 'count' and a possibly truncated 'items' list; if 'omitted' > 0, you may write 'plus N more updates' in Description. "
    "Escape double quotes by doubling them; wrap all fields in double quotes. No markdown, no commentary."
)

CHANGES_TABLE_GROUPED_CSV_USER_TMPL = (
    "Goal: {goal}\n"
    "You are given grouped sources by date and category. "
    "Produce a CSV with header Date,Services,Description,Impact,URL and one row per group.\n\n"
    "Groups JSON:\n{groups_json}"
)


def changes_table_grouped_csv(llm: OllamaLLM, groups: List[Dict[str, Any]], goal: str, days: int) -> str:
    """Generate CSV with one row per (date, category) group.

    Args:
        llm (OllamaLLM): LLM instance used to render the CSV.
        groups (List[Dict[str, Any]]): Grouped items containing ``date``, ``category``, ``count``, ``omitted``, and ``items``.
        goal (str): Prompt context describing the target summary.
        days (int): Rolling time window used for context only.

    Returns:
        str: CSV text with header ``Date,Services,Description,Impact,URL``.
    """

    import json

    compact_groups: List[Dict[str, Any]] = []
    for g in groups:
        # Reduce payload: include only the first few items with title+url, track omitted count
        full_items = g.get("items", []) or []
        max_items = 5
        trimmed = full_items[:max_items]
        items: List[Dict[str, str]] = []
        for it in trimmed:
            items.append(
                {
                    "index": str(it.get("index")),
                    "title": it.get("title", ""),
                    "url": it.get("url", ""),
                }
            )
        compact_groups.append(
            {
                "date": g.get("date", ""),
                "category": g.get("category", ""),
                "count": len(full_items),
                "omitted": max(0, len(full_items) - len(items)),
                "items": items,
            }
        )

    user = CHANGES_TABLE_GROUPED_CSV_USER_TMPL.format(
        goal=goal, days=days, groups_json=json.dumps(compact_groups, ensure_ascii=False)
    )
    csv_text = llm.chat(system=CHANGES_TABLE_GROUPED_CSV_SYS, user=user, temperature=0.2)
    return csv_text.strip()


# CSV generation with Version column: one row per (date, version, category) group
CHANGES_TABLE_GROUPED_CSV_WITH_VERSION_SYS = (
    "You write concise change logs as CSV. "
    "Return only CSV with header: Date,Version,Services,Description,Impact,URL. "
    "Generate exactly one row per input group; do not omit groups. "
    "Use the provided group 'date' as Date, 'version' as Version, and 'category' as Services. "
    "Description should summarize all items in the group; Impact must call out enterprise and FedRAMP/security implications clearly. "
    "Set URL to the first item URL in the group. "
    "Groups include 'count' and a possibly truncated 'items' list; if 'omitted' > 0, you may write 'plus N more updates' in Description. "
    "Escape double quotes by doubling them; wrap all fields in double quotes. No markdown, no commentary."
)

CHANGES_TABLE_GROUPED_CSV_WITH_VERSION_USER_TMPL = (
    "Goal: {goal}\n"
    "You are given grouped sources by date, version, and category. "
    "Produce a CSV with header Date,Version,Services,Description,Impact,URL and one row per group.\n\n"
    "Groups JSON:\n{groups_json}"
)


def changes_table_grouped_csv_with_version(
    llm: OllamaLLM, groups: List[Dict[str, Any]], goal: str, days: int
) -> str:
    """Generate CSV with one row per (date, version, category) group.

    Args:
        llm (OllamaLLM): LLM instance used to render the CSV.
        groups (List[Dict[str, Any]]): Grouped items containing ``date``, ``version``, ``category``,
            ``count``, ``omitted``, and compact ``items``.
        goal (str): Prompt context describing the target summary.
        days (int): Rolling time window used for context only.

    Returns:
        str: CSV text with header ``Date,Version,Services,Description,Impact,URL``.
    """

    import json

    compact_groups: List[Dict[str, Any]] = []
    for g in groups:
        # Reduce payload similarly to the non-versioned variant
        full_items = g.get("items", []) or []
        max_items = 5
        trimmed = full_items[:max_items]
        items: List[Dict[str, str]] = []
        for it in trimmed:
            items.append(
                {
                    "index": str(it.get("index")),
                    "title": it.get("title", ""),
                    "url": it.get("url", ""),
                }
            )
        compact_groups.append(
            {
                "date": g.get("date", ""),
                "version": g.get("version", ""),
                "category": g.get("category", ""),
                "count": len(full_items),
                "omitted": max(0, len(full_items) - len(items)),
                "items": items,
            }
        )

    user = CHANGES_TABLE_GROUPED_CSV_WITH_VERSION_USER_TMPL.format(
        goal=goal, days=days, groups_json=json.dumps(compact_groups, ensure_ascii=False)
    )
    csv_text = llm.chat(
        system=CHANGES_TABLE_GROUPED_CSV_WITH_VERSION_SYS, user=user, temperature=0.2
    )
    return csv_text.strip()


# Per-item CSV row generation: one row per source
ITEM_ROW_CSV_SYS = (
    "You write concise change log entries as CSV. "
    "Return only a single CSV row with columns: Date,Services,Description,Impact,URL. "
    "Always output exactly one row and nothing else. "
    "Use the provided Date (YYYY-MM-DD) and Services exactly as given. "
    "Description: one sentence summary of what changed and why it matters. "
    "Impact: call out security, compliance, availability/region, cost, or performance implications. "
    "Escape double quotes by doubling them; wrap all fields in double quotes. No markdown, no commentary."
)

ITEM_ROW_CSV_USER_TMPL = (
    "You are given a single item to summarize into one CSV row.\n"
    "Date: {date}\n"
    "Services: {service}\n"
    "Title: {title}\n"
    "URL: {url}\n"
    "Snippet:\n{snippet}\n"
)


def single_change_row_csv(
    llm: OllamaLLM, *, date: str, service: str, title: str, url: str, snippet: str
) -> str:
    """Generate a single CSV row for one change item.

    Args:
        llm: LLM instance for summarization.
        date: ISO date string (YYYY-MM-DD).
        service: Primary service/category name.
        title: Item title.
        url: Canonical item URL.
        snippet: Short text snippet from the page.

    Returns:
        A single CSV row string with 5 quoted fields.
    """

    user = ITEM_ROW_CSV_USER_TMPL.format(
        date=date, service=service, title=title, url=url, snippet=(snippet or "")[:1200]
    )
    row = llm.chat(system=ITEM_ROW_CSV_SYS, user=user, temperature=0.2)
    return row.strip()
