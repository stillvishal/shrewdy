from __future__ import annotations

import json
from collections.abc import Callable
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
        # Populated from llama-server's final response/chunk when available so
        # callers can display generation speed without re-parsing the stream.
        self.last_timings: dict[str, Any] | None = None
        self.last_usage: dict[str, Any] | None = None

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        enable_thinking: bool = False,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        self.last_timings = None
        self.last_usage = None
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = False
        if stream or on_token is not None:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
            return self._complete_streaming(payload, on_token)

        response = self._post(payload)
        try:
            data = response.json()
        except ValueError as exc:
            raise JarvisError(
                "llama-server returned a response that was not valid JSON."
            ) from exc
        self._record_metrics(data)
        return self._extract_message(data)

    def _record_metrics(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        timings = data.get("timings")
        if isinstance(timings, dict) and timings:
            self.last_timings = dict(timings)
        usage = data.get("usage")
        if isinstance(usage, dict) and usage:
            self.last_usage = dict(usage)

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        enable_thinking: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        return self.complete(
            messages,
            tools=tools,
            temperature=temperature,
            enable_thinking=enable_thinking,
            stream=True,
            on_token=on_token,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.7,
        enable_thinking: bool = False,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        message = self.complete(
            messages,
            temperature=temperature,
            enable_thinking=enable_thinking,
            stream=stream,
            on_token=on_token,
        )
        content = message.get("content")
        if not isinstance(content, str):
            raise JarvisError("llama-server returned non-text message content.")
        return content

    def _post(
        self, payload: dict[str, Any], *, stream: bool = False
    ) -> requests.Response:
        try:
            if stream:
                response = self._session.post(
                    self.chat_url,
                    json=payload,
                    timeout=self.timeout,
                    stream=True,
                )
            else:
                response = self._session.post(
                    self.chat_url, json=payload, timeout=self.timeout
                )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise JarvisError(
                f"Could not talk to llama-server at {self.chat_url}: {exc}. "
                "Is llama-server running on that port?"
            ) from exc
        return response

    @staticmethod
    def _extract_message(data: Any) -> dict[str, Any]:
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

    def _complete_streaming(
        self,
        payload: dict[str, Any],
        on_token: Callable[[str], None] | None,
    ) -> dict[str, Any]:
        response = self._post(payload, stream=True)
        try:
            return self._consume_stream(response, on_token)
        except requests.RequestException as exc:
            raise JarvisError(
                f"Could not talk to llama-server at {self.chat_url}: {exc}. "
                "Is llama-server running on that port?"
            ) from exc
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()

    @staticmethod
    def _accumulate_tool_call(
        accumulator: dict[int, dict[str, Any]],
        raw_call: Any,
        fallback_index: int,
    ) -> None:
        if not isinstance(raw_call, dict):
            raise JarvisError("llama-server returned malformed tool_calls.")
        index = raw_call.get("index", fallback_index)
        if not isinstance(index, int) or index < 0:
            raise JarvisError("llama-server returned malformed tool_calls.")

        current = accumulator.get(index)
        if current is None:
            current = {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            }
            accumulator[index] = current

        call_id = raw_call.get("id")
        if isinstance(call_id, str) and call_id:
            current["id"] = call_id
        call_type = raw_call.get("type")
        if isinstance(call_type, str) and call_type:
            current["type"] = call_type

        function = raw_call.get("function")
        if function is None:
            return
        if not isinstance(function, dict):
            raise JarvisError("llama-server returned malformed tool_calls.")

        name = function.get("name")
        if name is not None:
            if not isinstance(name, str):
                raise JarvisError("llama-server returned malformed tool_calls.")
            if name:
                existing_name = current["function"]["name"]
                if not existing_name:
                    current["function"]["name"] = name
                elif name != existing_name:
                    current["function"]["name"] = existing_name + name

        arguments = function.get("arguments")
        if arguments is not None:
            if isinstance(arguments, str):
                current["function"]["arguments"] += arguments
            elif isinstance(arguments, dict):
                current["function"]["arguments"] = json.dumps(arguments)
            else:
                raise JarvisError("llama-server returned malformed tool_calls.")

    def _consume_stream(
        self,
        response: Any,
        on_token: Callable[[str], None] | None,
    ) -> dict[str, Any]:
        content_parts: list[str] = []
        tool_call_parts: dict[int, dict[str, Any]] = {}

        for raw_line in response.iter_lines():
            if isinstance(raw_line, bytes):
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise JarvisError(
                        "llama-server returned a malformed streaming response."
                    ) from exc
            elif isinstance(raw_line, str):
                line = raw_line
            else:
                raise JarvisError(
                    "llama-server returned a malformed streaming response."
                )
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue

            data_text = line[len("data:") :].strip()
            if not data_text:
                continue
            if data_text == "[DONE]":
                break
            try:
                data = json.loads(data_text)
            except ValueError as exc:
                raise JarvisError(
                    "llama-server returned a malformed streaming response."
                ) from exc
            if not isinstance(data, dict):
                raise JarvisError(
                    "llama-server returned an unexpected response shape."
                )

            self._record_metrics(data)
            choices = data.get("choices")
            if choices is None:
                if "error" in data:
                    raise JarvisError(
                        f"llama-server streaming error: {data['error']}"
                    )
                continue
            if not isinstance(choices, list):
                raise JarvisError(
                    "llama-server returned an unexpected response shape."
                )
            if not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                raise JarvisError(
                    "llama-server returned an unexpected response shape."
                )
            delta = choice.get("delta")
            if delta is None:
                delta = choice.get("message")
            if delta is None:
                continue
            if not isinstance(delta, dict):
                raise JarvisError(
                    "llama-server returned an unexpected response shape."
                )

            content = delta.get("content")
            if content is not None:
                if not isinstance(content, str):
                    raise JarvisError(
                        "llama-server returned non-text message content."
                    )
                if content:
                    content_parts.append(content)
                    if on_token is not None:
                        on_token(content)

            raw_tool_calls = delta.get("tool_calls")
            if raw_tool_calls is not None:
                if not isinstance(raw_tool_calls, list):
                    raise JarvisError("llama-server returned malformed tool_calls.")
                for fallback_index, raw_call in enumerate(raw_tool_calls):
                    self._accumulate_tool_call(
                        tool_call_parts, raw_call, fallback_index
                    )

        final_tool_calls: list[dict[str, Any]] = []
        for index in sorted(tool_call_parts):
            accumulated = tool_call_parts[index]
            function = accumulated["function"]
            call: dict[str, Any] = {
                "type": accumulated["type"],
                "function": {
                    "name": function["name"],
                    "arguments": function["arguments"] or "{}",
                },
            }
            if accumulated["id"]:
                call["id"] = accumulated["id"]
            final_tool_calls.append(call)

        content = "".join(content_parts)
        if final_tool_calls:
            result: dict[str, Any] = {
                "role": "assistant",
                "content": content if content_parts else None,
                "tool_calls": final_tool_calls,
            }
            return result
        if not content_parts:
            raise JarvisError("llama-server returned an empty streaming response.")
        return {"role": "assistant", "content": content}
