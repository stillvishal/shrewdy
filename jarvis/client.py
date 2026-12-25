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

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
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
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise JarvisError("llama-server returned an unexpected response shape.") from exc
        if not isinstance(message, dict):
            raise JarvisError("llama-server returned an unexpected response shape.")

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise JarvisError("llama-server returned non-text message content.")

        tool_calls = message.get("tool_calls")
        if tool_calls is not None:
            if not isinstance(tool_calls, list):
                raise JarvisError("llama-server returned malformed tool_calls.")
            if not tool_calls:
                tool_calls = None

        if not tool_calls and not isinstance(content, str):
            raise JarvisError("llama-server returned an unexpected response shape.")

        result: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            result["tool_calls"] = tool_calls
        return result

    def chat(self, messages: list[dict[str, Any]], *, temperature: float = 0.7) -> str:
        message = self.complete(messages, temperature=temperature)
        content = message.get("content")
        if not isinstance(content, str):
            raise JarvisError("llama-server returned non-text message content.")
        return content
