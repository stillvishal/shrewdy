import json

import pytest
import requests

from shrewdy.client import ShrewdyClient, ShrewdyError, resolve_backend_config


class FakeResponse:
    def __init__(self, payload=None, *, json_error=None, http_error=None):
        self.payload = payload
        self.json_error = json_error
        self.http_error = http_error

    def raise_for_status(self):
        if self.http_error is not None:
            raise self.http_error

    def json(self):
        if self.json_error is not None:
            raise self.json_error
        return self.payload


class FakeStreamResponse:
    def __init__(self, lines, *, http_error=None):
        self.lines = lines
        self.http_error = http_error
        self.closed = False

    def raise_for_status(self):
        if self.http_error is not None:
            raise self.http_error

    def iter_lines(self):
        yield from self.lines

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, response=None, exception=None):
        self.response = response
        self.exception = exception
        self.calls = []

    def post(self, url, json=None, timeout=None, stream=False, headers=None):
        call = {"url": url, "json": json, "timeout": timeout}
        if stream:
            call["stream"] = True
        if headers:
            call["headers"] = headers
        self.calls.append(call)
        if self.exception is not None:
            raise self.exception
        return self.response


def sse(payload):
    return f"data: {json.dumps(payload)}"


def ok_response(content="Evening, sir."):
    return FakeResponse(
        {"choices": [{"message": {"role": "assistant", "content": content}}]}
    )


def test_default_base_url_uses_ipv4_loopback():
    client = ShrewdyClient(session=FakeSession(ok_response()))

    assert client.base_url == "http://127.0.0.1:9931"
    assert client.chat_url == "http://127.0.0.1:9931/v1/chat/completions"


def test_chat_posts_messages_and_returns_assistant_content():
    session = FakeSession(ok_response("Evening, sir."))
    client = ShrewdyClient(
        base_url="http://127.0.0.1:9931/",
        model="test-model",
        timeout=12,
        session=session,
    )
    messages = [
        {"role": "system", "content": "You are Shrewdy."},
        {"role": "user", "content": "Hello"},
    ]

    reply = client.chat(messages, temperature=0.2)

    assert reply == "Evening, sir."
    assert session.calls == [
        {
            "url": "http://127.0.0.1:9931/v1/chat/completions",
            "json": {
                "model": "test-model",
                "messages": messages,
                "temperature": 0.2,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "timeout": 12,
        }
    ]


def test_complete_defaults_to_disabling_thinking():
    session = FakeSession(ok_response("Hello"))
    client = ShrewdyClient(session=session)

    client.complete([{"role": "user", "content": "Hello"}])

    assert session.calls[0]["json"]["chat_template_kwargs"] == {
        "enable_thinking": False
    }


def test_complete_can_enable_thinking():
    session = FakeSession(ok_response("Thinking..."))
    client = ShrewdyClient(session=session)

    client.complete(
        [{"role": "user", "content": "Explain attention"}], enable_thinking=True
    )

    assert session.calls[0]["json"]["chat_template_kwargs"] == {
        "enable_thinking": True
    }


def test_chat_wraps_connection_errors():
    session = FakeSession(exception=requests.ConnectionError("connection refused"))
    client = ShrewdyClient(base_url="http://127.0.0.1:9931", session=session)

    with pytest.raises(ShrewdyError, match="llama-server"):
        client.chat([{"role": "user", "content": "Hello"}])


def test_chat_wraps_http_errors():
    response = FakeResponse(http_error=requests.HTTPError("500 Server Error"))
    client = ShrewdyClient(session=FakeSession(response))

    with pytest.raises(ShrewdyError, match="llama-server"):
        client.chat([{"role": "user", "content": "Hello"}])


def test_chat_rejects_invalid_json():
    response = FakeResponse(json_error=ValueError("not json"))
    client = ShrewdyClient(session=FakeSession(response))

    with pytest.raises(ShrewdyError, match="JSON"):
        client.chat([{"role": "user", "content": "Hello"}])


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": 123}}]},
    ],
)
def test_chat_rejects_unexpected_response_shapes(payload):
    client = ShrewdyClient(session=FakeSession(FakeResponse(payload)))

    with pytest.raises(ShrewdyError):
        client.chat([{"role": "user", "content": "Hello"}])


def test_complete_sends_tools_and_returns_tool_calls():
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "launch_app", "arguments": '{"app": "chrome"}'},
        }
    ]
    payload = {
        "choices": [
            {"message": {"role": "assistant", "content": None, "tool_calls": tool_calls}}
        ]
    }
    session = FakeSession(FakeResponse(payload))
    client = ShrewdyClient(session=session)
    tools = [
        {
            "type": "function",
            "function": {"name": "launch_app", "parameters": {"type": "object"}},
        }
    ]
    messages = [{"role": "user", "content": "open chrome"}]

    message = client.complete(messages, tools=tools, temperature=0.1)

    assert session.calls[0]["json"] == {
        "model": client.model,
        "messages": messages,
        "temperature": 0.1,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
    }
    assert message == {
        "role": "assistant",
        "content": None,
        "tool_calls": tool_calls,
    }


def test_complete_omits_tools_when_not_provided():
    session = FakeSession(ok_response("hi"))
    client = ShrewdyClient(session=session)

    client.complete([{"role": "user", "content": "hi"}])

    assert "tools" not in session.calls[0]["json"]


@pytest.mark.parametrize("tool_calls", ["not-a-list", {"name": "launch_app"}])
def test_complete_rejects_malformed_tool_calls_field(tool_calls):
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tool_calls,
                }
            }
        ]
    }
    client = ShrewdyClient(session=FakeSession(FakeResponse(payload)))

    with pytest.raises(ShrewdyError, match="tool_calls"):
        client.complete([{"role": "user", "content": "hi"}])


def test_complete_passes_tool_call_items_to_caller():
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [None],
                }
            }
        ]
    }
    client = ShrewdyClient(session=FakeSession(FakeResponse(payload)))

    message = client.complete([{"role": "user", "content": "hi"}])

    assert message["tool_calls"] == [None]


def test_stream_complete_parses_sse_and_calls_token_callback():
    lines = [
        b"",
        b": keep-alive",
        sse({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
        sse({"choices": [{"delta": {"content": "Hello"}}]}).encode("utf-8"),
        sse({"choices": [{"delta": {"content": " world"}}]}).encode("utf-8"),
        sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}).encode("utf-8"),
        b"data: [DONE]",
    ]
    response = FakeStreamResponse(lines)
    session = FakeSession(response)
    client = ShrewdyClient(session=session)
    chunks = []

    message = client.stream_complete(
        [{"role": "user", "content": "Hi"}],
        enable_thinking=True,
        on_token=chunks.append,
    )

    assert chunks == ["Hello", " world"]
    assert message == {"role": "assistant", "content": "Hello world"}
    assert session.calls[0]["url"] == "http://127.0.0.1:9931/v1/chat/completions"
    assert session.calls[0]["stream"] is True
    assert session.calls[0]["json"]["stream"] is True
    assert session.calls[0]["json"]["chat_template_kwargs"] == {
        "enable_thinking": True
    }
    assert response.closed is True


def test_complete_with_stream_true_returns_text_without_callback():
    lines = [
        b'data: {"choices":[{"delta":{"content":"Hi"}}]}',
        b'data: {"choices":[{"delta":{"content":" there"}}]}',
        b"data: [DONE]",
    ]
    session = FakeSession(FakeStreamResponse(lines))
    client = ShrewdyClient(session=session)

    message = client.complete(
        [{"role": "user", "content": "Hello"}], stream=True
    )

    assert message == {"role": "assistant", "content": "Hi there"}


def test_stream_complete_buffers_split_tool_call_deltas():
    first_tool_chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "launch_app", "arguments": '{"app":'},
                        }
                    ]
                }
            }
        ]
    }
    second_tool_chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": ' "chrome"}'},
                        },
                        {
                            "index": 1,
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "list_reminders", "arguments": "{}"},
                        },
                    ]
                }
            }
        ]
    }
    lines = [
        sse(first_tool_chunk).encode("utf-8"),
        sse(second_tool_chunk).encode("utf-8"),
        b"data: [DONE]",
    ]
    session = FakeSession(FakeStreamResponse(lines))
    client = ShrewdyClient(session=session)
    chunks = []

    message = client.stream_complete(
        [{"role": "user", "content": "open chrome"}], on_token=chunks.append
    )

    assert chunks == []
    assert message == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "launch_app",
                    "arguments": '{"app": "chrome"}',
                },
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "list_reminders", "arguments": "{}"},
            },
        ],
    }


def test_stream_complete_rejects_malformed_sse_json():
    session = FakeSession(FakeStreamResponse([b"data: not-json"]))
    client = ShrewdyClient(session=session)

    with pytest.raises(ShrewdyError, match="streaming"):
        client.stream_complete([{"role": "user", "content": "hi"}])


def test_stream_complete_captures_timings_and_usage_from_final_chunk():
    timings = {
        "predicted_n": 112,
        "predicted_ms": 2916.0,
        "predicted_per_second": 38.4,
    }
    lines = [
        sse({"choices": [{"delta": {"content": "Hello"}}]})
        .encode("utf-8"),
        sse(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "timings": timings,
                "usage": {"completion_tokens": 112},
            }
        ).encode("utf-8"),
        sse(
            {
                "choices": [],
                "timings": timings,
                "usage": {"completion_tokens": 112},
            }
        ).encode("utf-8"),
        b"data: [DONE]",
    ]
    session = FakeSession(FakeStreamResponse(lines))
    client = ShrewdyClient(session=session)

    message = client.stream_complete([{"role": "user", "content": "Hi"}])

    assert message == {"role": "assistant", "content": "Hello"}
    assert client.last_timings == timings
    assert client.last_usage == {"completion_tokens": 112}
    assert session.calls[0]["json"]["stream_options"] == {
        "include_usage": True
    }


def test_complete_captures_timings_and_usage_from_non_stream_response():
    timings = {"predicted_n": 48, "predicted_per_second": 31.25}
    payload = {
        "choices": [{"message": {"role": "assistant", "content": "Done."}}],
        "timings": timings,
        "usage": {"completion_tokens": 48},
    }
    client = ShrewdyClient(session=FakeSession(FakeResponse(payload)))

    message = client.complete(
        [{"role": "user", "content": "Hi"}], enable_thinking=True
    )

    assert message == {"role": "assistant", "content": "Done."}
    assert client.last_timings == timings
    assert client.last_usage == {"completion_tokens": 48}


def test_complete_resets_stale_timings_between_requests():
    timed_payload = {
        "choices": [{"message": {"role": "assistant", "content": "First"}}],
        "timings": {"predicted_n": 5, "predicted_per_second": 10.0},
    }
    session = FakeSession(FakeResponse(timed_payload))
    client = ShrewdyClient(session=session)
    client.complete([{"role": "user", "content": "One"}])
    assert client.last_timings is not None

    session.response = ok_response("Second")
    client.complete([{"role": "user", "content": "Two"}])

    assert client.last_timings is None
    assert client.last_usage is None


def make_cloud_client(session=None, **overrides):
    kwargs = {
        "base_url": "https://api.example.com/v1/",
        "model": "cloud-model",
        "timeout": 15,
        "backend_mode": "cloud",
        "api_key": "sk-test-key",
        "session": session or FakeSession(ok_response("Cloud reply.")),
    }
    kwargs.update(overrides)
    return ShrewdyClient(**kwargs)


def test_cloud_client_uses_openai_compatible_url_and_bearer_auth():
    session = FakeSession(ok_response("Cloud reply."))
    client = make_cloud_client(session)

    reply = client.chat(
        [{"role": "user", "content": "Hello"}],
        temperature=0.3,
        enable_thinking=True,
    )

    assert reply == "Cloud reply."
    assert client.chat_url == "https://api.example.com/v1/chat/completions"
    assert session.calls == [
        {
            "url": "https://api.example.com/v1/chat/completions",
            "json": {
                "model": "cloud-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "temperature": 0.3,
            },
            "timeout": 15,
            "headers": {"Authorization": "Bearer sk-test-key"},
        }
    ]


def test_cloud_client_omits_llama_specific_tool_fields():
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "launch_app", "arguments": '{"app": "chrome"}'},
        }
    ]
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tool_calls,
                }
            }
        ]
    }
    session = FakeSession(FakeResponse(payload))
    client = make_cloud_client(session)
    tools = [
        {
            "type": "function",
            "function": {"name": "launch_app", "parameters": {"type": "object"}},
        }
    ]

    message = client.complete(
        [{"role": "user", "content": "open chrome"}],
        tools=tools,
        temperature=0.1,
    )

    request_json = session.calls[0]["json"]
    assert request_json == {
        "model": "cloud-model",
        "messages": [{"role": "user", "content": "open chrome"}],
        "temperature": 0.1,
        "tools": tools,
        "tool_choice": "auto",
    }
    assert "chat_template_kwargs" not in request_json
    assert "parallel_tool_calls" not in request_json
    assert message["tool_calls"] == tool_calls


def test_cloud_streaming_omits_thinking_and_stream_options_and_buffers_tools():
    lines = [
        sse(
            {
                "choices": [
                    {
                        "delta": {
                            "content": "Checking"
                        }
                    }
                ]
            }
        ).encode("utf-8"),
        sse(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_9",
                                    "type": "function",
                                    "function": {
                                        "name": "list_reminders",
                                        "arguments": "{}",
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        ).encode("utf-8"),
        b"data: [DONE]",
    ]
    response = FakeStreamResponse(lines)
    session = FakeSession(response)
    client = make_cloud_client(session)
    chunks = []

    message = client.stream_complete(
        [{"role": "user", "content": "list reminders"}],
        enable_thinking=True,
        on_token=chunks.append,
    )

    assert chunks == ["Checking"]
    assert session.calls[0]["url"] == (
        "https://api.example.com/v1/chat/completions"
    )
    assert session.calls[0]["headers"] == {
        "Authorization": "Bearer sk-test-key"
    }
    request_json = session.calls[0]["json"]
    assert request_json["stream"] is True
    assert "chat_template_kwargs" not in request_json
    assert "stream_options" not in request_json
    assert message == {
        "role": "assistant",
        "content": "Checking",
        "tool_calls": [
            {
                "id": "call_9",
                "type": "function",
                "function": {"name": "list_reminders", "arguments": "{}"},
            }
        ],
    }
    assert response.closed is True


def test_cloud_client_records_usage_without_llama_timings():
    payload = {
        "choices": [{"message": {"role": "assistant", "content": "Done."}}],
        "usage": {"completion_tokens": 12},
    }
    client = make_cloud_client(FakeSession(FakeResponse(payload)))

    message = client.complete([{"role": "user", "content": "Hi"}])

    assert message == {"role": "assistant", "content": "Done."}
    assert client.last_timings is None
    assert client.last_usage == {"completion_tokens": 12}


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"base_url": ""}, "base URL"),
        ({"api_key": ""}, "API key"),
        ({"model": ""}, "model"),
    ],
)
def test_cloud_client_requires_configured_endpoint_fields(overrides, fragment):
    client = make_cloud_client(**overrides)

    with pytest.raises(ShrewdyError, match=fragment):
        client.complete([{"role": "user", "content": "Hi"}])


def test_cloud_client_connection_errors_mention_cloud_api():
    session = FakeSession(exception=requests.ConnectionError("offline"))
    client = make_cloud_client(session)

    with pytest.raises(ShrewdyError, match="Cloud API"):
        client.complete([{"role": "user", "content": "Hi"}])


def test_resolve_backend_config_defaults_local_and_uses_cloud_settings():
    local = resolve_backend_config(
        {"backend_mode": "local"},
        timeout=7,
        fallback_base_url="http://127.0.0.1:9999/",
        fallback_model="local-model",
    )
    assert local == {
        "backend_mode": "local",
        "base_url": "http://127.0.0.1:9999",
        "model": "local-model",
        "timeout": 7,
        "api_key": "",
    }

    cloud = resolve_backend_config(
        {
            "backend_mode": "cloud",
            "api_base_url": "https://openrouter.ai/api/v1/",
            "api_key": " sk-or-key ",
            "api_model": "openai/gpt-4o-mini",
        },
        timeout=7,
    )
    assert cloud == {
        "backend_mode": "cloud",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
        "timeout": 7,
        "api_key": "sk-or-key",
    }

    class Store:
        def backend_mode(self):
            return "cloud"

        def api_base_url(self):
            return "https://api.openai.com/v1"

        def api_key(self):
            return "sk-store"

        def api_model(self):
            return "gpt-4o-mini"

    from_store = resolve_backend_config(Store())
    assert from_store["backend_mode"] == "cloud"
    assert from_store["base_url"] == "https://api.openai.com/v1"
    assert from_store["api_key"] == "sk-store"
    assert from_store["model"] == "gpt-4o-mini"
