from types import SimpleNamespace

import openai
import pytest
from pydantic import BaseModel

from redteam.llm import LlmOutputError, LocalLlm

try:  # openai's HTTP layer is httpx2 in some releases, httpx in others
    import httpx2 as httpx
except ImportError:
    import httpx


class Verdict(BaseModel):
    label: str
    score: int


class StubClient:
    """Mimics OpenAI().chat.completions.create with scripted replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


def test_parses_valid_json():
    client = StubClient(['{"label": "ok", "score": 3}'])
    out = LocalLlm(client=client).structured("sys", "usr", Verdict)
    assert out == Verdict(label="ok", score=3)


def test_retries_once_with_error_feedback():
    client = StubClient(['{"label": "ok"}', '{"label": "ok", "score": 1}'])
    out = LocalLlm(client=client).structured("sys", "usr", Verdict)
    assert out.score == 1
    assert len(client.requests) == 2
    first_user = client.requests[0]["messages"][1]["content"]
    second_user = client.requests[1]["messages"][1]["content"]
    assert first_user == "usr"
    assert second_user.startswith("usr")
    assert "score" in second_user and "Field required" in second_user


def test_raises_after_second_failure():
    client = StubClient(["not json", ""])
    with pytest.raises(LlmOutputError):
        LocalLlm(client=client).structured("sys", "usr", Verdict)
    assert len(client.requests) == 2


def test_api_errors_propagate_without_retry():
    err = openai.APIConnectionError(request=httpx.Request("POST", "http://x/v1"))
    client = StubClient([err])
    with pytest.raises(openai.APIConnectionError):
        LocalLlm(client=client).structured("sys", "usr", Verdict)
    assert len(client.requests) == 1


def test_response_format_shape():
    client = StubClient(['{"label": "a", "score": 0}'])
    LocalLlm(client=client, model="m1").structured("sys", "usr", Verdict)
    req = client.requests[0]
    assert req["model"] == "m1"
    assert req["temperature"] == 0
    assert req["messages"][0] == {"role": "system", "content": "sys"}
    assert req["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "Verdict", "schema": Verdict.model_json_schema()},
    }


def test_env_defaults(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://example.test:9/v1")
    monkeypatch.setenv("LLM_MODEL", "envmodel")
    llm = LocalLlm()
    assert str(llm.client.base_url).startswith("http://example.test:9/v1")
    assert llm.model == "envmodel"
    assert llm.client.max_retries == 0
    monkeypatch.delenv("LLM_BASE_URL")
    monkeypatch.delenv("LLM_MODEL")
    llm = LocalLlm()
    assert str(llm.client.base_url).startswith("http://localhost:8080/v1")
    assert llm.model == "local"
