from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from euaiact.llm import LlmOutputError, LocalLlm


class Out(BaseModel):
    answer: str


class StubClient:
    def __init__(self, replies, error=None):
        self.error = error
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        content = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_local_llm_parses_valid_json():
    client = StubClient(['{"answer": "ok"}'])
    out = LocalLlm(client=client).structured("sys", "usr", Out)
    assert out == Out(answer="ok")
    assert client.calls[0]["temperature"] == 0
    assert client.calls[0]["response_format"]["type"] == "json_schema"


def test_local_llm_retries_once_on_invalid_json():
    client = StubClient(["not json", '{"answer": "ok"}'])
    assert LocalLlm(client=client).structured("s", "u", Out) == Out(answer="ok")
    assert len(client.calls) == 2


def test_local_llm_raises_after_second_failure():
    client = StubClient(["bad", "worse"])
    with pytest.raises(LlmOutputError):
        LocalLlm(client=client).structured("s", "u", Out)
    assert len(client.calls) == 2


def test_local_llm_reads_env_defaults(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://example.test:9999/v1")
    llm = LocalLlm()
    assert str(llm.client.base_url).startswith("http://example.test:9999/v1")


def _user(call):
    return next(m["content"] for m in call["messages"] if m["role"] == "user")


def test_retry_feeds_validation_error_back():
    client = StubClient(["not json", '{"answer": "ok"}'])
    LocalLlm(client=client).structured("s", "original question", Out)
    first, second = (_user(c) for c in client.calls)
    assert "original question" in first
    assert "previous reply was invalid" not in first
    assert "original question" in second
    assert "Your previous reply was invalid" in second
    assert "validation error" in second  # pydantic error text


def test_api_errors_propagate_without_retry():
    err = openai.APIConnectionError(request=httpx.Request("POST", "http://x/v1"))
    client = StubClient([], error=err)
    with pytest.raises(openai.APIConnectionError):
        LocalLlm(client=client).structured("s", "u", Out)
    assert len(client.calls) == 1
