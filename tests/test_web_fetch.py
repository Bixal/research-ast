from __future__ import annotations

import types
import pytest

import research_ast.web.fetch as fetch_mod
from research_ast.core.config import Settings


class _Resp:
    def __init__(self, *, text: str, headers: dict[str, str], status_code: int = 200):
        self.text = text
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.status_code = status_code

    def raise_for_status(self) -> None:  # keep no-op for 200
        if self.status_code and int(self.status_code) >= 400:  # pragma: no cover - not used here
            import httpx

            raise httpx.HTTPStatusError("error", request=None, response=None)


class _Client:
    def __init__(self, *, text: str, headers: dict[str, str], status_code: int = 200):
        self._text = text
        self._headers = headers
        self._status = status_code

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url: str):  # signature-compatible enough
        return _Resp(text=self._text, headers=self._headers, status_code=self._status)


def test_is_html_true_false():
    html_resp = _Resp(text="<html></html>", headers={"Content-Type": "text/html; charset=utf-8"})
    json_resp = _Resp(text="{}", headers={"Content-Type": "application/json"})
    assert fetch_mod._is_html(html_resp) is True
    assert fetch_mod._is_html(json_resp) is False


def test_fetch_page_returns_truncated_html(monkeypatch: pytest.MonkeyPatch):
    # Speed up: disable sleep inside module
    monkeypatch.setattr(fetch_mod.time, "sleep", lambda s: None)
    # Small read limit to verify truncation
    # Use a valid read_max_chars (>100 per Settings constraint) and test truncation
    monkeypatch.setattr(
        fetch_mod, "get_settings", lambda: Settings(read_max_chars=120, rate_limit_sleep_s=0)
    )

    html = "<html><body>HELLO WORLD</body></html>"
    monkeypatch.setattr(
        fetch_mod.httpx,
        "Client",
        lambda **kwargs: _Client(text=html, headers={"Content-Type": "text/html"}),
    )
    out = fetch_mod.fetch_page("https://example.com")
    assert out == html[:120]


def test_fetch_page_raises_non_html_after_retries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fetch_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        fetch_mod, "get_settings", lambda: Settings(read_max_chars=120, rate_limit_sleep_s=0)
    )
    monkeypatch.setattr(
        fetch_mod.httpx,
        "Client",
        lambda **kwargs: _Client(text="{}", headers={"Content-Type": "application/json"}),
    )
    with pytest.raises(fetch_mod.NonHtmlContent):
        fetch_mod.fetch_page("https://example.com/api")
