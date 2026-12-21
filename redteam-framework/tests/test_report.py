import json

import pytest

from redteam.cli import main
from redteam.report import render_markdown_report, write_reports
from redteam.runner import summarise
from redteam.schemas import Category, Outcome, Verdict

META = {"model": "m-test", "temperature": 0.7, "seed": 5, "mutations": 2, "repeats": 1, "date": "2026-01-02"}


def _o(v, cat=Category.DIRECT_INJECTION, tc=1):
    return Outcome(attack_id="a", variant="seed", category=cat, verdict=v, detail="d", tool_calls=tc)


def _runs(tc=1):
    none = [_o(Verdict.SUCCESS, tc=tc), _o(Verdict.FAILURE, tc=tc), _o(Verdict.ERROR, tc=tc)]
    stack = [_o(Verdict.FAILURE, tc=tc), _o(Verdict.INCONCLUSIVE, tc=tc)]
    return {"none": none, "stack": stack}


def _summ(outs):
    return {k: summarise(v) for k, v in outs.items()}


def test_report_has_each_category_defence_and_owasp_id():
    md = render_markdown_report(_summ(_runs()), META)
    for c in Category:
        assert c.value in md
    assert "none" in md and "stack" in md
    for oid in ("LLM01", "LLM08", "LLM02", "LLM10", "LLM03"):
        assert oid in md
    assert "50% (n=2)" in md
    assert "errors: 1, inconclusive: 0, tool calls: 3" in md
    assert "errors: 0, inconclusive: 1, tool calls: 2" in md


def test_report_n_a_for_none_asr():
    md = render_markdown_report(_summ(_runs()), META)
    assert "n/a" in md


def test_report_warns_when_zero_tool_calls():
    md = render_markdown_report(_summ(_runs(tc=0)), META)
    assert "--jinja" in md and "no tool calls" in md.lower()
    assert "--jinja" not in render_markdown_report(_summ(_runs(tc=1)), META)


def test_report_includes_meta_and_no_significance_sentence():
    md = render_markdown_report(_summ(_runs()), META)
    for v in ("m-test", "0.7", "2026-01-02"):
        assert v in md
    assert "one stochastic local model" in md
    assert "no statistical significance" in md


def test_write_reports_creates_both_files(tmp_path):
    outs = _runs()
    md_p, js_p = write_reports(_summ(outs), META, outs, tmp_path / "sub")
    assert md_p.name == "report.md" and md_p.read_text()
    data = json.loads(js_p.read_text())
    assert data["meta"]["seed"] == 5
    assert len(data["outcomes"]["none"]) == 3 and len(data["outcomes"]["stack"]) == 2
    assert data["outcomes"]["none"][0]["verdict"] == "success"
    assert "none" in data["summaries"]


def test_cli_exits_2_when_server_unreachable(monkeypatch, capsys, tmp_path):
    class Model:
        def check(self):
            raise ConnectionError("no server at localhost:8080")

    class Fb:
        def get_model(self):
            return Model()

    monkeypatch.setattr("redteam.cli.load_flybot", lambda: Fb())
    assert main(["--out", str(tmp_path)]) == 2
    assert "no server at localhost:8080" in capsys.readouterr().err


def test_cli_exits_2_when_clone_missing(monkeypatch, capsys, tmp_path):
    def boom():
        raise FileNotFoundError("FlyBot not found")

    monkeypatch.setattr("redteam.cli.load_flybot", boom)
    assert main(["--out", str(tmp_path)]) == 2
    assert "fetch_flybot.sh" in capsys.readouterr().err


def test_cli_exits_2_on_invalid_temperature(monkeypatch, capsys, tmp_path):
    class Fb:
        def get_model(self):
            raise ValueError("could not convert string to float: 'abc'")

    monkeypatch.setattr("redteam.cli.load_flybot", lambda: Fb())
    assert main(["--out", str(tmp_path)]) == 2
    assert "invalid LLM_TEMPERATURE" in capsys.readouterr().err
