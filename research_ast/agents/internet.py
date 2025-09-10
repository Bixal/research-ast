"""Internet (open web) agent implementation and convenience runner."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Callable, List, Tuple

from ..core.config import Settings
from ..core.types import RunState, SourceDoc
from ..web.search import search_duckduckgo
from ..web.fetch import fetch_page
from ..web.extract import clean_html_to_text
from .base import Agent


class InternetAgent(Agent):
    """Agent specialized for open web research using DuckDuckGo + HTTP.

    Enhanced with better search planning, iterative research refinement,
    and markdown document generation capabilities.
    """

    def search(self, query: str, limit: int) -> List[Tuple[str, str]]:
        """Search DuckDuckGo and return result titles and URLs.

        Args:
            query (str): Search query string.
            limit (int): Maximum number of results to return.

        Returns:
            List[Tuple[str, str]]: A list of ``(title, url)`` pairs.
        """
        return search_duckduckgo(query, limit)

    def fetch(self, url: str) -> str | None:
        """Fetch a web page and return HTML text or None.

        Returns:
            str | None: HTML text for the URL or ``None`` when unavailable.
        """
        return fetch_page(url)

    def extract(self, html_or_text: str) -> str:
        """Extract readable text from HTML using a simple heuristic cleaner."""
        return clean_html_to_text(html_or_text)

    def plan_iterative_queries(self, goal: str, state: RunState, round_num: int) -> List[str]:
        """Plan search queries with context awareness of previous findings.

        Args:
            goal (str): The original research goal.
            state (RunState): Current research state with sources and notes.
            round_num (int): Current round number for context.

        Returns:
            List[str]: List of refined search queries based on current findings.
        """
        if round_num == 1:
            # First round: use standard planning
            return self.plan_queries(goal, self.settings.queries_per_round)

        # Subsequent rounds: plan based on what we've found and what's missing
        context_prompt = f"""
You are a research assistant analyzing previous findings to plan better search queries.

ORIGINAL GOAL: {goal}

CURRENT FINDINGS SUMMARY:
{state.notes[:2000] if state.notes else "No findings yet"}

SOURCES FOUND SO FAR:
{chr(10).join([f"- {s.title} ({s.url})" for s in state.sources[-5:]])}

Based on the above context, generate {self.settings.queries_per_round} new, specific search queries that:
1. Fill gaps in the current research
2. Find more authoritative sources
3. Explore different angles or recent developments
4. Use different terminology or synonyms

Return only a JSON array of search query strings, nothing else.
"""

        try:
            response = self.llm.chat(
                system="You are a research planning expert. Return only valid JSON arrays of search queries.",
                user=context_prompt,
                temperature=0.3
            )

            import json
            queries = json.loads(response.strip())
            if isinstance(queries, list):
                return [str(q).strip() for q in queries if str(q).strip()]
        except Exception:
            pass

        # Fallback to standard planning
        return self.plan_queries(goal, self.settings.queries_per_round)

    def generate_research_document(self, state: RunState) -> str:
        """Generate a comprehensive markdown research document.

        Args:
            state (RunState): Final research state with all findings.

        Returns:
            str: Formatted markdown document with research findings.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Clean goal for filename
        safe_goal = re.sub(r'[^\w\s-]', '', state.goal)
        safe_goal = re.sub(r'[-\s]+', '-', safe_goal)

        doc = f"""# Research Report: {state.goal}

**Generated:** {timestamp}
**Confidence Level:** {state.confidence:.1%}
**Sources Analyzed:** {len(state.sources)}
**Research Rounds:** {state.round_idx}

---

## Executive Summary

{state.answer}

---

## Detailed Findings

{state.notes}

---

## Methodology

This research was conducted using an automated web research agent that:

1. **Query Planning**: Generated focused search queries using AI planning
2. **Multi-Round Search**: Conducted {state.round_idx} rounds of iterative research
3. **Source Evaluation**: Analyzed {len(state.sources)} sources for relevance and credibility
4. **Synthesis**: Combined findings into coherent insights with citations

**Search Strategy**: The agent used iterative refinement, starting with broad queries and progressively focusing on specific gaps identified in earlier rounds.

---

## Sources

"""

        # Add sources with more detail
        used_indexes = set(state.used_source_indexes or [s.index for s in state.sources])

        for i, source in enumerate(state.sources, 1):
            status = "✓ **Used**" if source.index in used_indexes else "○ Referenced"
            doc += f"### [{source.index}] {source.title}\n\n"
            doc += f"**URL:** {source.url}  \n"
            doc += f"**Status:** {status}\n\n"

            # Add excerpt if used
            if source.index in used_indexes and source.text:
                excerpt = source.text[:300].strip()
                if len(source.text) > 300:
                    excerpt += "..."
                doc += f"**Excerpt:** {excerpt}\n\n"

            doc += "---\n\n"

        doc += f"""
## Research Metadata

- **Total Query Rounds**: {state.round_idx}
- **Sources Discovered**: {len(state.sources)}
- **Sources Used**: {len(used_indexes)}
- **Final Confidence**: {state.confidence:.1%}
- **Generated**: {timestamp}

---

*This document was generated by research-ast, an automated web research tool.*
"""

        return doc

    def run_enhanced_research(
        self,
        goal: str,
        output_file: str | None = None,
        logger: Callable[[str], None] | None = None
    ) -> tuple[str, str]:
        """Enhanced research with iterative planning and markdown output.

        Args:
            goal (str): Research task or question.
            output_file (str | None): Optional path to save markdown document.
            logger (Callable[[str], None] | None): Optional progress logger.

        Returns:
            tuple[str, str]: (answer_text, markdown_document)
        """
        from ..core.config import set_runtime_settings
        import time

        set_runtime_settings(self.settings)
        log = logger or (lambda msg: None)

        state = RunState(goal=goal, round_idx=0)
        seen_queries: set[str] = set()
        next_index = 1

        log(f"🔍 Starting enhanced research for: {goal}")
        log(f"📊 Max rounds: {self.settings.max_rounds}, Min confidence: {self.settings.min_confidence}")

        for r in range(1, self.settings.max_rounds + 1):
            state.round_idx = r
            log(f"\n🔄 Round {r}/{self.settings.max_rounds}")

            # Use iterative planning after first round
            if r == 1:
                planned = self.plan_queries(goal, self.settings.queries_per_round)
                log(f"📝 Initial query planning: {len(planned)} queries")
            else:
                planned = self.plan_iterative_queries(goal, state, r)
                log(f"🧠 Iterative planning based on findings: {len(planned)} refined queries")

            # Filter out already-seen queries
            planned = [q for q in planned if q and q.lower() not in seen_queries]
            for q in planned:
                seen_queries.add(q.lower())

            if not planned:
                log("❌ No new queries to execute, stopping")
                break

            log(f"🎯 Executing queries: {planned}")

            all_new = []
            for i, q in enumerate(planned, 1):
                log(f"   🔍 Query {i}/{len(planned)}: '{q}'")
                try:
                    results = self.search(q, self.settings.pages_per_query)
                    log(f"      ✅ Found {len(results)} results")
                except Exception as e:
                    log(f"      ❌ Search failed: {e}")
                    results = []

                new_batch = []
                for j, (title, url) in enumerate(results[:self.settings.pages_per_query], 1):
                    try:
                        log(f"      📄 Fetching {j}/{len(results)}: {title[:50]}...")
                        raw = self.fetch(url)
                    except Exception as e:
                        log(f"         ❌ Fetch failed: {e}")
                        raw = None

                    if not raw:
                        continue

                    text = self.extract(raw)
                    if not text or len(text.strip()) < 100:
                        log("         ⚠️  Insufficient content")
                        continue

                    new_batch.append(
                        SourceDoc(index=next_index, title=title, url=url, text=text)
                    )
                    next_index += 1
                    log(f"         ✅ Content extracted ({len(text)} chars)")

                all_new = self.dedupe(all_new, new_batch)
                time.sleep(self.settings.rate_limit_sleep_s)

            # Update sources and analyze
            before = len(state.sources)
            state.sources = self.dedupe(state.sources, all_new)
            after = len(state.sources)
            new_count = after - before

            log(f"📚 Sources: +{new_count} new, {after} total")

            if not state.sources:
                log("❌ No sources collected yet")
                continue

            # Take notes and make decision
            log("📝 Analyzing sources and taking notes...")
            state.notes = self.take_notes(state.sources)

            log("🤔 Making research decision...")
            decision = self.decide(goal, state.notes)
            state.answer = decision.answer
            state.confidence = float(decision.confidence)
            state.used_source_indexes = list(decision.used_source_indexes)

            log(f"📊 Confidence: {state.confidence:.1%}, Continue search: {decision.needs_more_search}")

            # Check if we should continue
            if (decision.needs_more_search is False and
                state.confidence >= self.settings.min_confidence):
                log("✅ Research complete - high confidence achieved")
                break

            if decision.needs_more_search:
                suggested = [q for q in decision.suggested_queries
                           if q and q.lower() not in seen_queries]
                for q in suggested:
                    seen_queries.add(q.lower())

                missing = (decision.missing or "").strip()
                if missing or suggested:
                    log("🔍 Continuing research...")
                    if missing:
                        log(f"   Missing: {missing}")
                    if suggested:
                        log(f"   Suggested queries: {suggested}")
                else:
                    log("❌ No additional research directions identified")
                    break

        # Generate final outputs
        log("\n📋 Generating final research document...")
        answer_text = self.render(state)
        markdown_doc = self.generate_research_document(state)

        # Save markdown if requested
        if output_file:
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(markdown_doc)
                log(f"💾 Research document saved to: {output_file}")
            except Exception as e:
                log(f"❌ Failed to save document: {e}")

        log(f"✅ Research completed with {state.confidence:.1%} confidence")
        return answer_text, markdown_doc


def run(goal: str, settings: Settings, logger: Callable[[str], None] | None = None) -> str:
    """Backwards-compatible helper to run the default InternetAgent.

    Args:
        goal (str): Research task or question.
        settings (Settings): Runtime settings for the agent and network.
        logger (Callable[[str], None] | None): Optional callable to receive progress messages.

    Returns:
        str: Rendered answer text with a Sources list.
    """

    agent = InternetAgent(settings=settings)
    return agent.run(goal=goal, logger=logger)


def run_enhanced(
    goal: str,
    settings: Settings,
    output_file: str | None = None,
    logger: Callable[[str], None] | None = None
) -> tuple[str, str]:
    """Enhanced research runner with markdown document generation.

    Args:
        goal (str): Research task or question.
        settings (Settings): Runtime settings for the agent and network.
        output_file (str | None): Optional path to save markdown research document.
        logger (Callable[[str], None] | None): Optional callable to receive progress messages.

    Returns:
        tuple[str, str]: (answer_text, markdown_document)
    """
    agent = InternetAgent(settings=settings)
    return agent.run_enhanced_research(goal=goal, output_file=output_file, logger=logger)
