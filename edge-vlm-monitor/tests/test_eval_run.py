import json

from types import SimpleNamespace

import pytest
from PIL import Image

from edgewatch.config import TierConfig
from edgewatch.eval.run import EvalConfig, evaluate
from edgewatch.schemas import Verdict


class FakeVlm:
    def __init__(self, fail_on=()):
        self.tier = TierConfig(base_url="http://x/v1", model="m", api_key="sk-secret")
        self.calls = []
        self.fail_on = set(fail_on)
        self.served = ["models/fold_1/q4.gguf"]
        self.client = SimpleNamespace(models=SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id=i) for i in self.served])))

    def verify(self, image, n_cells=1, hint=None):
        self.calls.append((image.size, n_cells))
        if len(self.calls) in self.fail_on:
            raise RuntimeError("boom")
        return [Verdict(abandoned=True, description="d", confidence=0.9, model="m", latency_ms=1.0,
                        server_timings={"prompt_ms": 2.0}) for _ in range(n_cells)]


def make_rows(tmp_path, spec):
    """spec: list of (clip_id, t, fold)."""
    rows = []
    for i, (clip, t, fold) in enumerate(spec):
        for d, size in (("crops", 8), ("full", 16)):
            (tmp_path / d).mkdir(exist_ok=True)
            Image.new("RGB", (size, size)).save(tmp_path / d / f"{i}.png")
        rows.append({"id": f"{clip}:{i}", "clip_id": clip, "t": t, "box": {"x": 1, "y": 1, "w": 2, "h": 2},
                     "frame_index": i, "label": bool(i % 2), "scene_id": f"s{fold}", "fold": fold,
                     "crop_path": f"crops/{i}.png", "full_path": f"full/{i}.png"})
    p = tmp_path / "candidates.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def cfg(**kw):
    base = dict(name="a", model_label="m", quant="Q4_K_M", input="crop", tiled=False, fold=None)
    return EvalConfig(**(base | kw))


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_eval_resumes_from_cache(tmp_path):
    cands = make_rows(tmp_path, [("c", 1, 0), ("c", 2, 1), ("d", 3, 0)])
    c1 = FakeVlm()
    preds = evaluate(cands, cfg(), c1, tmp_path / "runs")
    assert len(c1.calls) == 3
    c2 = FakeVlm()
    evaluate(cands, cfg(), c2, tmp_path / "runs")
    assert c2.calls == []
    rows = read(preds)
    assert len(rows) == 3
    assert set(rows[0]) == {"id", "fold", "trained_fold", "config", "verdict", "confidence", "latency_ms", "n_cells",
                            "server_timings", "host", "error"}
    cj = json.loads((tmp_path / "runs/a/config.json").read_text())
    assert cj["model"] == "m" and cj["base_url"] == "http://x/v1" and "sk-secret" not in json.dumps(cj)


def test_config_mismatch_raises(tmp_path):
    cands = make_rows(tmp_path, [("c", 1, 0)])
    evaluate(cands, cfg(), FakeVlm(), tmp_path / "runs")
    with pytest.raises(ValueError, match="new --config"):
        evaluate(cands, cfg(quant="Q8_0"), FakeVlm(), tmp_path / "runs")


def test_fold_filter_scores_heldout_only(tmp_path):
    cands = make_rows(tmp_path, [("c", 1, 0), ("c", 2, 1), ("d", 3, 1)])
    client = FakeVlm()
    preds = evaluate(cands, cfg(fold=1), client, tmp_path / "runs")
    assert len(client.calls) == 2
    assert [r["id"] for r in read(preds)] == ["c:1", "d:2"]


def test_input_full_uses_full_path(tmp_path):
    cands = make_rows(tmp_path, [("c", 1, 0)])
    client = FakeVlm()
    evaluate(cands, cfg(input="full"), client, tmp_path / "runs")
    assert client.calls[0][0] == (16, 16)


def test_tiled_groups_of_four_by_clip(tmp_path):
    spec = [("a", 5 - i, 0) for i in range(5)] + [("b", 1, 0), ("b", 2, 0)]
    cands = make_rows(tmp_path, spec)
    client = FakeVlm()
    preds = evaluate(cands, cfg(tiled=True), client, tmp_path / "runs")
    assert [n for _, n in client.calls] == [4, 1, 2]
    rows = read(preds)
    assert len(rows) == 7
    # time order within a clip: first chunk of clip a is the four earliest (t=1..4 -> indices 4,3,2,1)
    assert [r["id"] for r in rows[:4]] == ["a:4", "a:3", "a:2", "a:1"]
    assert [r["n_cells"] for r in rows] == [4, 4, 4, 4, 1, 2, 2]


def test_failed_call_recorded_and_retried(tmp_path):
    cands = make_rows(tmp_path, [("c", 1, 0), ("c", 2, 0)])
    preds = evaluate(cands, cfg(), FakeVlm(fail_on={1}), tmp_path / "runs")
    rows = read(preds)
    assert rows[0]["verdict"] is None and "boom" in rows[0]["error"] and rows[1]["error"] is None
    retry = FakeVlm()
    evaluate(cands, cfg(), retry, tmp_path / "runs")
    assert len(retry.calls) == 1
    rows = read(preds)
    assert len(rows) == 2 and all(r["error"] is None for r in rows)


def test_trained_fold_requires_matching_fold():
    with pytest.raises(ValueError):
        cfg(trained_fold=1, fold=2)
    with pytest.raises(ValueError):
        cfg(trained_fold=1, fold=None)


def test_served_model_check(tmp_path):
    cands = make_rows(tmp_path, [("c", 1, 1), ("c", 2, 0)])
    preds = evaluate(cands, cfg(trained_fold=1, fold=1), FakeVlm(), tmp_path / "runs")
    cj = json.loads((tmp_path / "runs/a/config.json").read_text())
    assert cj["served_models"] == ["models/fold_1/q4.gguf"] and cj["trained_fold"] == 1 and cj["model_check"] == "passed"
    rows = read(preds)
    assert [(r["fold"], r["trained_fold"]) for r in rows] == [(1, 1)]
    bad = FakeVlm()
    bad.served = ["models/fold_10/q4.gguf", "edge"]
    with pytest.raises(ValueError, match="fold_10"):
        evaluate(cands, cfg(name="b", trained_fold=1, fold=1), bad, tmp_path / "runs")
    assert not (tmp_path / "runs/b").exists()


def test_skip_model_check_recorded(tmp_path, capsys):
    cands = make_rows(tmp_path, [("c", 1, 1)])
    bad = FakeVlm()
    bad.served = ["edge"]
    evaluate(cands, cfg(trained_fold=1, fold=1), bad, tmp_path / "runs", skip_model_check=True)
    assert json.loads((tmp_path / "runs/a/config.json").read_text())["model_check"] == "skipped"
    assert "warning" in capsys.readouterr().out


def test_preds_rows_carry_fold(tmp_path):
    cands = make_rows(tmp_path, [("c", 1, 0), ("c", 2, 1)])
    rows = read(evaluate(cands, cfg(), FakeVlm(), tmp_path / "runs"))
    assert [r["fold"] for r in rows] == [0, 1] and rows[0]["trained_fold"] is None


def test_cli_eval(tmp_path, monkeypatch):
    from edgewatch import cli

    cands = make_rows(tmp_path, [("c", 1, 1), ("c", 2, 0)])
    seen = {}

    def fake(tier, client=None, timeout_s=None):
        seen["timeout"] = timeout_s
        return FakeVlm()

    monkeypatch.setattr(cli, "VlmClient", fake)
    rc = cli.main(["eval", "--candidates", str(cands), "--config", "ft", "--model-label", "500M", "--quant", "Q4_K_M",
                   "--input", "crop", "--fold", "1", "--trained-fold", "1", "--out", str(tmp_path / "runs")])
    assert rc == 0 and seen["timeout"] == 120
    assert [r["id"] for r in read(tmp_path / "runs/ft/preds.jsonl")] == ["c:0"]
