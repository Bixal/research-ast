from __future__ import annotations

import pytest

import research_ast.web.search as search_mod
from research_ast.core.config import Settings


class _Resp:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        return None


class _Client:
    def __init__(self, *, html: str):
        self._html = html

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url: str, params: dict | None = None):  # type: ignore[override]
        return _Resp(self._html)


def test_resolve_duckduckgo_href_redirect_and_passthrough():
    redir = "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fabc%3Fx%3D1"
    out = search_mod._resolve_duckduckgo_href(redir)
    assert out == "https://example.com/abc?x=1"
    # Non-DDG link is returned as-is
    direct = "https://example.com/xyz"
    assert search_mod._resolve_duckduckgo_href(direct) == direct


def test_search_duckduckgo_parses_results_and_limits(monkeypatch: pytest.MonkeyPatch):
    # Disable internal sleep
    monkeypatch.setattr(search_mod.time, "sleep", lambda s: None)
    # Static settings
    monkeypatch.setattr(search_mod, "get_settings", lambda: Settings(rate_limit_sleep_s=0))

    html = (
        '<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fone">One</a>'
        '<a class="result__a" href="https://example.com/two">Two</a>'
        '<a class="result__a" href="">Ignore</a>'
    )
    monkeypatch.setattr(search_mod.httpx, "Client", lambda **kw: _Client(html=html))

    out = search_mod.search_duckduckgo("q", limit=2)
    assert out == [
        ("One", "https://example.com/one"),
        ("Two", "https://example.com/two"),
    ]

