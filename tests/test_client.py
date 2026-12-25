import pytest
import requests

from jarvis.client import JarvisClient, JarvisError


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


class FakeSession:
    def __init__(self, response=None, exception=None):
        self.response = response
        self.exception = exception
        self.calls = []

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        if self.exception is not None:
            raise self.exception
        return self.response


def ok_response(content="Evening, sir."):
    return FakeResponse(
        {"choices": [{"message": {"role": "assistant", "content": content}}]}
    )


def test_chat_posts_messages_and_returns_assistant_content():
    session = FakeSession(ok_response("Evening, sir."))
    client = JarvisClient(
        base_url="http://localhost:9931/",
        model="test-model",
        timeout=12,
        session=session,
    )
    messages = [
        {"role": "system", "content": "You are Jarvis."},
        {"role": "user", "content": "Hello"},
    ]

    reply = client.chat(messages, temperature=0.2)

    assert reply == "Evening, sir."
    assert session.calls == [
        {
            "url": "http://localhost:9931/v1/chat/completions",
            "json": {
                "model": "test-model",
                "messages": messages,
                "temperature": 0.2,
            },
            "timeout": 12,
        }
    ]


def test_chat_wraps_connection_errors():
    session = FakeSession(exception=requests.ConnectionError("connection refused"))
    client = JarvisClient(base_url="http://localhost:9931", session=session)

    with pytest.raises(JarvisError, match="llama-server"):
        client.chat([{"role": "user", "content": "Hello"}])


def test_chat_wraps_http_errors():
    response = FakeResponse(http_error=requests.HTTPError("500 Server Error"))
    client = JarvisClient(session=FakeSession(response))

    with pytest.raises(JarvisError, match="llama-server"):
        client.chat([{"role": "user", "content": "Hello"}])


def test_chat_rejects_invalid_json():
    response = FakeResponse(json_error=ValueError("not json"))
    client = JarvisClient(session=FakeSession(response))

    with pytest.raises(JarvisError, match="JSON"):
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
    client = JarvisClient(session=FakeSession(FakeResponse(payload)))

    with pytest.raises(JarvisError):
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
    client = JarvisClient(session=session)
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
        "tools": tools,
    }
    assert message == {
        "role": "assistant",
        "content": None,
        "tool_calls": tool_calls,
    }


def test_complete_omits_tools_when_not_provided():
    session = FakeSession(ok_response("hi"))
    client = JarvisClient(session=session)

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
    client = JarvisClient(session=FakeSession(FakeResponse(payload)))

    with pytest.raises(JarvisError, match="tool_calls"):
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
    client = JarvisClient(session=FakeSession(FakeResponse(payload)))

    message = client.complete([{"role": "user", "content": "hi"}])

    assert message["tool_calls"] == [None]
