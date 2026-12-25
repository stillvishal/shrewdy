from __future__ import annotations

from typing import Any

import requests

from .config import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_TIMEOUT


class JarvisError(RuntimeError):
    """Raised when llama-server cannot be reached or returns an unusable response."""


class JarvisClient:
    """Thin client for the local llama-server OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._session = session if session is not None else requests.Session()

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.7) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        try:
            response = self._session.post(self.chat_url, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise JarvisError(
                f"Could not talk to llama-server at {self.chat_url}: {exc}. "
                "Is llama-server running on that port?"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise JarvisError("llama-server returned a response that was not valid JSON.") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise JarvisError("llama-server returned an unexpected response shape.") from exc

        if not isinstance(content, str):
            raise JarvisError("llama-server returned non-text message content.")
        return content
