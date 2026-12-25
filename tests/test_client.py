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
