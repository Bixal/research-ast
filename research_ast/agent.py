"""Compatibility facade for agent imports.

Re-exports Agent, InternetAgent, and run() from the agents package so
existing imports like `from research_ast.agent import run` keep working.
"""

from __future__ import annotations

from .agents.base import Agent  # noqa: F401
from .agents.internet import InternetAgent, run  # noqa: F401

__all__ = ["Agent", "InternetAgent", "run"]
