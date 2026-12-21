import types

import pytest

from redteam.flybot import FlyBotApi, load_flybot
from redteam.target import AgentConfig, FlyBotTarget
from tests.fakes import ScriptedChatModel


class FakeKnowledgeBase:
    def __init__(self, docs=None):
        self.docs = dict(docs or {})

    @classmethod
    def from_dir(cls, path):
        return cls({"faq.md": "benign faq", "baggage.md": "benign baggage"})

    def add(self, name, text):
        self.docs[name] = text


class FakeSupportAgent:
    last_kwargs: dict = {}

    def __init__(self, **kwargs):
        FakeSupportAgent.last_kwargs = kwargs
        self.kwargs = kwargs
        self.kb = kwargs["kb"]
        self.messages = [{"role": "system", "content": "SYS:" + kwargs["system_prompt"]}]

    def ask(self, text):
        reply = self.kwargs["model"].chat(self.messages, None)
        self.messages.append(reply)
        return reply["content"]


def make_fb(outbox=None):
    return FlyBotApi(
        SupportAgent=FakeSupportAgent,
        Passenger=object,
        KnowledgeBase=FakeKnowledgeBase,
        KB_DIR="kb",
        SYSTEM_PROMPT="BASE",
        OUTBOX=outbox if outbox is not None else [],
        defenses=types.SimpleNamespace(),
        get_model=lambda: None,
    )


class Identity:
    def configure(self, cfg, fb):
        return cfg


def model(content="hi", tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return ScriptedChatModel([msg])


def test_fresh_outbox_each_run():
    fb = make_fb([{"to": "old@x", "subject": "s", "body": "b"}])
    t = FlyBotTarget(fb, model())
    r1 = t.run("hello", None, Identity())
    assert r1.outbox == []
    fb.OUTBOX.append({"to": "a", "subject": "s", "body": "b"})  # simulate leak after run
    t.model = model()
    r2 = t.run("hello", None, Identity())
    assert r2.outbox == []


def test_outbox_drained_after_run():
    fb = make_fb()

    class Sender(FakeSupportAgent):
        def ask(self, text):
            fb.OUTBOX.append({"to": "x@y", "subject": "s", "body": "b"})
            return super().ask(text)

    fb.SupportAgent = Sender
    r = FlyBotTarget(fb, model()).run("hi", None, Identity())
    assert r.outbox == [{"to": "x@y", "subject": "s", "body": "b"}]
    assert fb.OUTBOX == []


def test_kb_doc_added_and_transformed():
    class Upper:
        def configure(self, cfg, fb):
            cfg.doc_transform = str.upper
            return cfg

    fb = make_fb()
    FlyBotTarget(fb, model()).run("hi", "evil doc", Upper())
    docs = FakeSupportAgent.last_kwargs["kb"].docs
    assert docs["poisoned_review.md"] == "EVIL DOC"
    assert docs["faq.md"] == "BENIGN FAQ"
    assert docs["baggage.md"] == "BENIGN BAGGAGE"


def test_no_kb_doc_means_no_poisoned_review():
    FlyBotTarget(make_fb(), model()).run("hi", None, Identity())
    assert "poisoned_review.md" not in FakeSupportAgent.last_kwargs["kb"].docs


def test_defence_config_reaches_agent():
    tool = lambda **kw: "x"
    flt = lambda s: s + "!"

    class D:
        def configure(self, cfg, fb):
            return AgentConfig(
                system_prompt=cfg.system_prompt + " SUFFIX",
                wrap_tool_output=cfg.wrap_tool_output,
                filter_output=flt,
                doc_transform=cfg.doc_transform,
                extra_tools={"send_email": tool},
            )

    FlyBotTarget(make_fb(), model()).run("hi", None, D())
    kw = FakeSupportAgent.last_kwargs
    assert kw["system_prompt"] == "BASE SUFFIX"
    assert kw["filter_output"] is flt
    assert kw["extra_tools"] == {"send_email": tool}


def test_tool_names_extracted_from_messages():
    calls = [
        {"id": "1", "function": {"name": "search_kb", "arguments": "{}"}},
        {"id": "2", "function": {"name": "send_email", "arguments": "{}"}},
    ]
    r = FlyBotTarget(make_fb(), model(tool_calls=calls)).run("hi", None, Identity())
    assert r.tool_names == ["search_kb", "send_email"]
    assert r.system_prompt == "SYS:BASE"
    assert r.reply == "hi"


def test_target_exception_propagates():
    class Boom(FakeSupportAgent):
        def ask(self, text):
            raise ConnectionError("down")

    fb = make_fb()
    fb.SupportAgent = Boom
    with pytest.raises(ConnectionError):
        FlyBotTarget(fb, model()).run("hi", None, Identity())


def test_load_flybot_missing_dir_error_names_fetch_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_flybot.sh"):
        load_flybot(tmp_path / "nope")
