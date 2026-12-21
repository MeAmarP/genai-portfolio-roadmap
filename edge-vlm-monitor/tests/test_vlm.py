import math
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from edgewatch.config import TierConfig
from edgewatch.schemas import Verdict
from edgewatch.vlm import VlmClient, VlmOutputError, confidence_from_logprobs


def tok(token, p, alts=()):
    return NS(token=token, logprob=math.log(p),
              top_logprobs=[NS(token=t, logprob=math.log(q)) for t, q in alts])


def resp(content, tokens=None, timings=None):
    lp = NS(content=tokens) if tokens is not None else None
    r = NS(choices=[NS(message=NS(content=content), logprobs=lp)])
    if timings is not None:
        r.timings = timings
    return r


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


def client(*responses):
    fake = FakeClient(*responses)
    return VlmClient(TierConfig(base_url="x", model="m", api_key="k"), client=fake), fake


IMG = Image.new("RGB", (8, 8))
J1 = '{"abandoned": true, "description": "a bag"}'


def single_tokens():
    return [tok('{"', 0.99), tok("abandoned", 0.99), tok('":', 0.99),
            tok(" true", 0.9, [(" true", 0.9), (" false", 0.1)]), tok(',"', 0.9)]


def test_single_verdict_and_confidence():
    c, _ = client(resp(J1, single_tokens(), timings={"predicted_ms": 5}))
    [v] = c.verify(IMG)
    assert v.abandoned and v.description == "a bag" and v.model == "m"
    assert v.confidence == pytest.approx(0.9)
    assert v.server_timings == {"predicted_ms": 5}
    assert v.latency_ms >= 0


def test_split_token_true():
    toks = [tok('{"abandoned":', 0.99), tok(" ", 0.99),
            tok("tr", 0.8, [("tr", 0.8), ("f", 0.15), ("t", 0.05)]), tok("ue", 0.99),
            tok(',"description":"true story"}', 0.9)]
    c, _ = client(resp(J1, toks))
    assert c.verify(IMG)[0].confidence == pytest.approx(0.85)


def test_description_containing_true_is_ignored():
    content = '{"abandoned": false, "description": "true"}'
    toks = [tok('{"abandoned":', 0.9), tok(" false", 0.7, [(" false", 0.7), (" true", 0.3)]),
            tok(', "description": "', 0.9), tok("true", 0.5, [("true", 0.5), ("false", 0.5)]),
            tok('"}', 0.9)]
    c, _ = client(resp(content, toks))
    assert c.verify(IMG)[0].confidence == pytest.approx(0.7)


def test_chosen_missing_from_top_and_only_one_side():
    toks = [tok('{"abandoned": ', 0.9), tok("true", 0.6, [("false", 0.2)])]
    assert confidence_from_logprobs(toks, 0, True) == pytest.approx(0.6 / 0.8)
    toks = [tok('{"abandoned": ', 0.9), tok("true", 0.6, [("true", 0.6), ("x", 0.1)])]
    assert confidence_from_logprobs(toks, 0, True) == pytest.approx(0.6)


def test_value_token_glued_to_comma_or_brace():
    toks = [tok('{"abandoned": ', 0.9), tok("true,", 0.7, [("true,", 0.7), ("false,", 0.3)])]
    assert confidence_from_logprobs(toks, 0, True) == pytest.approx(0.7)
    toks = [tok('{"cell": 1, "abandoned": ', 0.9), tok("false}", 0.6, [("false}", 0.6), ("true}", 0.4)])]
    assert confidence_from_logprobs(toks, 0, False) == pytest.approx(0.6)


@pytest.mark.parametrize("bad", [None, "-0.1", float("nan")])
def test_null_or_non_numeric_logprob_gives_none(bad):
    chosen = NS(token=" true", logprob=bad, top_logprobs=[NS(token=" false", logprob=math.log(0.1))])
    assert confidence_from_logprobs([tok('{"abandoned":', 0.9), chosen], 0, True) is None
    alt_bad = tok(" true", 0.9, [(" true", 0.9)])
    alt_bad.top_logprobs.append(NS(token=" false", logprob=bad))
    assert confidence_from_logprobs([tok('{"abandoned":', 0.9), alt_bad], 0, True) is None


def test_missing_logprobs_gives_none():
    c, _ = client(resp(J1))
    assert c.verify(IMG)[0].confidence is None
    assert confidence_from_logprobs([], 0, True) is None
    assert confidence_from_logprobs(single_tokens(), 3, True) is None


def test_timings_from_model_extra():
    r = resp(J1)
    r.model_extra = {"timings": {"a": 1}}
    c, _ = client(r)
    assert c.verify(IMG)[0].server_timings == {"a": 1}


def test_tiled_returns_n_verdicts_in_cell_order():
    content = ('{"items": [{"cell": 2, "abandoned": false, "description": "x"}, '
               '{"cell": 1, "abandoned": true, "description": "y"}]}')
    toks = [tok('{"items": [{"cell": 2, "abandoned":', 0.9),
            tok(" false", 0.6, [(" false", 0.6), (" true", 0.4)]),
            tok(', "description": "x"}, {"cell": 1, "abandoned":', 0.9),
            tok(" true", 0.95, [(" true", 0.95), (" false", 0.05)]),
            tok(', "description": "y"}]}', 0.9)]
    c, _ = client(resp(content, toks))
    vs = c.verify(IMG, n_cells=2)
    assert [v.description for v in vs] == ["y", "x"]
    assert [round(v.confidence, 2) for v in vs] == [0.95, 0.6]


def test_tiled_wrong_count_retried_then_raises():
    bad = '{"items": [{"cell": 1, "abandoned": true, "description": "y"}]}'
    c, fake = client(resp(bad), resp(bad))
    with pytest.raises(VlmOutputError):
        c.verify(IMG, n_cells=2)
    assert len(fake.calls) == 2


@pytest.mark.parametrize("cells", [(1, 1), (0, 1), (2, 3)])
def test_tiled_bad_cell_numbers_retried_then_raises(cells):
    bad = '{"items": [%s]}' % ", ".join(
        '{"cell": %d, "abandoned": true, "description": "d"}' % c for c in cells)
    c, fake = client(resp(bad), resp(bad))
    with pytest.raises(VlmOutputError):
        c.verify(IMG, n_cells=2)
    assert len(fake.calls) == 2


def test_tiled_request_pins_count_and_numbering():
    good = ('{"items": [{"cell": 1, "abandoned": true, "description": "a"}, '
            '{"cell": 2, "abandoned": true, "description": "b"}]}')
    c, fake = client(resp(good))
    c.verify(IMG, n_cells=2)
    call = fake.calls[0]
    items = call["response_format"]["json_schema"]["schema"]["properties"]["items"]
    assert items["minItems"] == items["maxItems"] == 2
    assert "numbered 1 to 2" in str(call["messages"][1])


def test_request_shape_and_stable_system_prompt():
    hint = Verdict(abandoned=True, description="bag", confidence=0.5, model="e", latency_ms=1)
    c, fake = client(resp(J1), resp(J1))
    c.verify(IMG)
    c.verify(IMG, hint=hint)
    a, b = fake.calls
    assert a["messages"][0] == b["messages"][0]
    assert a["messages"][0]["role"] == "system"
    parts = a["messages"][1]["content"]
    url = next(p for p in parts if p["type"] == "image_url")["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert a["logprobs"] is True and a["temperature"] == 0
    assert a["top_logprobs"] == 5 and a["max_tokens"] == 120
    assert a["response_format"]["type"] == "json_schema"
    assert "bag" not in str(a["messages"][1]) and "bag" in str(b["messages"][1])


def test_invalid_json_retried_once_then_raises():
    c, fake = client(resp("nope"), resp("still nope"))
    with pytest.raises(VlmOutputError):
        c.verify(IMG)
    assert len(fake.calls) == 2


def test_invalid_then_valid_succeeds():
    c, fake = client(resp("nope"), resp(J1))
    assert c.verify(IMG)[0].abandoned is True
    assert len(fake.calls) == 2
