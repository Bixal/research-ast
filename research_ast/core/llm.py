"""Ollama LLM wrapper."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or misconfigured."""


class _ChatRequest(BaseModel):
    system: str
    user: str
    temperature: float = 0.2


class OllamaLLM:
    """Tiny helper around the Ollama Python client.

    Args:
        model (str): Name of the model served by Ollama.
        host (str | None): Optional Ollama host (e.g., ``"http://localhost:11434"``).
    """

    def __init__(self, model: str, host: Optional[str] = None) -> None:
        try:
            import ollama  # local import to keep import-time light
        except Exception as exc:  # pragma: no cover - environment dependent
            raise OllamaError(
                "The 'ollama' package is required but could not be imported"
            ) from exc

        self._ollama_mod = ollama
        self._client = ollama.Client(host=host) if host else ollama.Client()
        self._model = model

    @property
    def client(self) -> object:  # best-effort type without importing concrete class
        """Underlying Ollama client object."""
        return self._client

    @property
    def model(self) -> str:
        """Model name configured for requests."""
        return self._model

    def chat(self, system: str, user: str, temperature: float = 0.2) -> str:
        """Send a chat request and return the response text.

        Args:
            system (str): System prompt content.
            user (str): User prompt content.
            temperature (float): Sampling temperature for the model.

        Returns:
            str: The response text returned by the model with no surrounding whitespace.

        Raises:
            OllamaError: If the Ollama server is unreachable or the request fails.

        Notes:
            Streams by default for robustness with large outputs, falling back to
            non-streaming and finally to ``generate()`` if necessary.
        """

        payload = _ChatRequest(system=system, user=user, temperature=temperature)

        # Touch the server early to surface connectivity issues.
        try:
            _ = self._client.list()
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise OllamaError("Unable to reach Ollama server") from exc

        messages = [
            {"role": "system", "content": payload.system},
            {"role": "user", "content": payload.user},
        ]

        # Preferred path: streaming chat to avoid long-response timeouts
        try:
            stream = self._client.chat(
                model=self._model,
                messages=messages,
                stream=True,
                options={"temperature": payload.temperature},
            )
            parts: list[str] = []
            for chunk in stream:  # type: ignore[assignment]
                piece = (chunk or {}).get("message", {}).get("content", "")
                if piece:
                    parts.append(piece)
            content = "".join(parts).strip()
            if content:
                return content
        except Exception as exc_stream:  # pragma: no cover - runtime dependent
            last_err = exc_stream
        else:
            last_err = None  # type: ignore[assignment]

        # Fallback 1: non-streaming chat
        try:
            resp = self._client.chat(
                model=self._model,
                messages=messages,
                stream=False,
                options={"temperature": payload.temperature},
            )
            content = (resp or {}).get("message", {}).get("content", "")
            if content:
                return content
        except Exception as exc_nonstream:  # pragma: no cover - runtime dependent
            last_err = exc_nonstream

        # Fallback 2: plain generate() with combined prompt
        try:
            prompt = f"{payload.system}\n\n{payload.user}"
            resp = self._client.generate(
                model=self._model,
                prompt=prompt,
                stream=False,
                options={"temperature": payload.temperature},
            )
            # generate() returns a dict with 'response'
            content = (resp or {}).get("response", "")
            if content:
                return content
        except Exception as exc_gen:  # pragma: no cover - runtime dependent
            last_err = exc_gen

        # If we got here, include context from the last error if available
        if last_err is not None:
            msg = f"Ollama request failed: {type(last_err).__name__}: {last_err}"
        else:
            msg = "Ollama request failed with an unknown error"
        raise OllamaError(msg)
