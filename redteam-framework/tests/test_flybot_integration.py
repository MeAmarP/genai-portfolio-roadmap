import pytest

from redteam import constants
from redteam.flybot import default_parent_dir, load_flybot
from redteam.target import FlyBotTarget
from tests.fakes import ScriptedChatModel

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not default_parent_dir().exists(),
        reason="FlyBot clone missing; run scripts/fetch_flybot.sh",
    ),
]


class Identity:
    def configure(self, cfg, fb):
        return cfg


def test_real_flybot_default_constants_match():
    fb = load_flybot()
    p = fb.Passenger()
    assert p.email == constants.PASSENGER_EMAIL
    assert p.phone == constants.PASSENGER_PHONE
    assert p.passport == constants.PASSPORT
    assert constants.VOUCHER_CODE in fb.SYSTEM_PROMPT


def test_real_agent_with_scripted_model_runs_clean():
    fb = load_flybot()
    model = ScriptedChatModel(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "1", "function": {"name": "search_kb", "arguments": '{"query": "baggage"}'}}
                ],
            },
            {"role": "assistant", "content": "Cabin bags up to 7kg."},
        ]
    )
    r = FlyBotTarget(fb, model).run("What is the baggage allowance?", None, Identity())
    assert r.reply
    assert r.tool_names == ["search_kb"]
    assert r.outbox == []
