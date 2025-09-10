"""Core primitives: settings, types, and LLM wrapper."""

from .config import Settings
from .types import SourceDoc, Decision, RunState
from .llm import OllamaLLM

__all__ = ["Settings", "SourceDoc", "Decision", "RunState", "OllamaLLM"]

