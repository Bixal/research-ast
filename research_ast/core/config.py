"""Configuration settings for research_ast.

Defines a Pydantic BaseSettings model with sensible defaults and
support for environment variable overrides using the prefix ``REAST_``.
"""

from __future__ import annotations

from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the research agent.

    Environment variable prefix: ``REAST_``. For example ``REAST_MAX_ROUNDS=2``.
    """

    model_config = SettingsConfigDict(env_prefix="REAST_", extra="ignore")

    # Core behavior
    max_rounds: int = Field(3, ge=1, description="Maximum search/decide rounds")
    queries_per_round: int = Field(3, ge=1, description="Queries to plan each round")
    pages_per_query: int = Field(3, ge=1, description="Pages to fetch per query")
    min_confidence: float = Field(0.65, ge=0.0, le=1.0, description="Confidence threshold")

    # Networking and scraping
    request_timeout_s: float = Field(15.0, gt=0, description="HTTP request timeout seconds")
    read_max_chars: int = Field(35_000, gt=100, description="Max characters to read per page")
    user_agent: str = Field(
        "research-ast/0.1 (+local)", description="HTTP user agent string"
    )
    search_url: str = Field(
        "https://html.duckduckgo.com/html/", description="DuckDuckGo HTML endpoint"
    )
    rate_limit_sleep_s: float = Field(0.8, ge=0.0, description="Sleep between requests")

    # Ollama settings
    ollama_model: str = Field(
        "gpt-oss:20b",
        description="Default Ollama model name to use for chat()",
    )
    ollama_host: Optional[str] = Field(
        default=None, description="Optional Ollama server host URL"
    )


_RUNTIME_SETTINGS: Optional[Settings] = None


def set_runtime_settings(settings: Settings) -> None:
    """Register active settings for modules that read shared configuration.

    Args:
        settings (Settings): Settings to make available to helper modules.

    Notes:
        The agent should call this at startup so helpers (search, fetch) can
        read consistent runtime configuration without threading parameters
        through every function.
    """

    global _RUNTIME_SETTINGS
    _RUNTIME_SETTINGS = settings


def get_settings() -> Settings:
    """Return active settings or instantiate defaults.

    Returns:
        Settings: The active ``Settings`` instance, or a default instance if not set.
    """

    return _RUNTIME_SETTINGS or Settings()
