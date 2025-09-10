"""research_ast package.

CLI and utilities for the research-ast project.
"""

from .agents import Agent, InternetAgent, GitHubAgent, run  # re-export convenience
from .core import Settings

__all__ = [
    "__version__",
    "Agent",
    "InternetAgent",
    "GitHubAgent",
    "Settings",
    "run",
]
__version__ = "0.1.0"
