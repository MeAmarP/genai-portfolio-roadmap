from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from euaiact.llm import LlmOutputError, LocalLlm


class Out(BaseModel):
    answer: str


class StubClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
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
