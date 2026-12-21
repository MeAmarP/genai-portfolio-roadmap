import csv
import json
from types import SimpleNamespace as NS

from PIL import Image

from edgewatch.config import TierConfig
from edgewatch.prompts import SYSTEM_PROMPT, user_text
from edgewatch.train.sft_data import export, teacher_describe
from edgewatch.vlm import VlmClient


class FakeOpenAI:
    def __init__(self, text="not abandoned, a bag on a bench", fail_on=()):
        self.text, self.fail_on, self.calls = text, set(fail_on), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) in self.fail_on:
            raise TimeoutError("slow")
        return NS(choices=[NS(message=NS(content=json.dumps({"description": self.text})))])


def teacher(**kw):
    fake = FakeOpenAI(**kw)
    return VlmClient(TierConfig(base_url="x", model="big", api_key="k"), client=fake, timeout_s=7), fake


def make_candidates(tmp_path, n=20, n_folds=4, labels=None):
    d = tmp_path / "cands"
    (d / "crops").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        Image.new("RGB", (8, 8)).save(d / "crops" / f"c{i}.png")
        rows.append({"id": f"clip:{i}", "clip_id": "clip", "t": 1.0, "box": [0, 0, 1, 1], "frame_index": i,
                     "label": True if labels is None else labels[i], "scene_id": f"s{i % n_folds}",
                     "fold": i % n_folds, "crop_path": f"crops/c{i}.png", "full_path": f"full/c{i}.png"})
    (d / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return d / "candidates.jsonl"


def lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def sft_rows(out):
    """Every exported row once (union of the per-fold files), sorted by id."""
    rows = {x["id"]: x for p in sorted(out.glob("fold_*_train.jsonl")) for x in lines(p)}
    return [rows[k] for k in sorted(rows)]


def test_label_comes_from_gt_not_teacher(tmp_path):
    c = make_candidates(tmp_path, n=4)
    client, fake = teacher()
    export(c, tmp_path / "o", client)
    for row in sft_rows(tmp_path / "o"):
        answer = json.loads(row["messages"][2]["content"][0]["text"])
        assert answer["abandoned"] is True and "not abandoned" in answer["description"]
    call = fake.calls[0]
    assert call["temperature"] == 0 and call["model"] == "big" and call["timeout"] == 7
    assert "HAS been left unattended" in call["messages"][-1]["content"][1]["text"]


def test_teacher_prompt_states_negative_label():
    client, fake = teacher()
    teacher_describe(client, Image.new("RGB", (8, 8)), False)
    assert "HAS NOT been left unattended" in fake.calls[0]["messages"][-1]["content"][1]["text"]


def test_assistant_json_key_order_and_row_format(tmp_path):
    c = make_candidates(tmp_path, n=2, labels=[False, True])
    export(c, tmp_path / "o", teacher()[0])
    row = sft_rows(tmp_path / "o")[0]
    text = row["messages"][2]["content"][0]["text"]
    assert list(json.loads(text)) == ["abandoned", "description"]
    assert text.startswith('{"abandoned": false')
    assert row["messages"][0]["content"][0]["text"] == SYSTEM_PROMPT
    assert row["messages"][1]["content"] == [{"type": "image"}, {"type": "text", "text": user_text(1)}]
    assert row["images"][0].startswith("/") and row["images"][0].endswith("crops/c0.png")


def test_fold_k_excludes_fold_k_scenes(tmp_path):
    c = make_candidates(tmp_path)
    r = export(c, tmp_path / "o", teacher()[0])
    assert r["folds"] == 4
    by_id = {x["id"]: x for x in lines(c)}
    for k in range(4):
        ids = [x["id"] for x in lines(tmp_path / "o" / f"fold_{k}_train.jsonl")]
        assert ids and all(by_id[i]["fold"] != k for i in ids)
        assert len(ids) == 15
    assert len(sft_rows(tmp_path / "o")) == 20
    assert not (tmp_path / "o" / "all_train.jsonl").exists()  # a pooled file would be a leakage trap


def test_spotcheck_rejections_dropped(tmp_path):
    c = make_candidates(tmp_path)
    out = tmp_path / "o"
    export(c, out, teacher()[0])
    sheet = out / "spotcheck.csv"
    with sheet.open(encoding="utf-8", newline="") as f:
        recs = list(csv.DictReader(f))
    assert len(recs) == 2 and list(recs[0]) == ["id", "crop_path", "label", "description", "ok"]
    assert all(r["ok"] == "" for r in recs)
    recs[0]["ok"], recs[1]["ok"] = " No ", "yes"
    with sheet.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    client, fake = teacher()
    r = export(c, out, client, spotcheck=sheet)
    assert fake.calls == []  # descriptions cached
    assert r["dropped"] == 1
    ids = {x["id"] for x in sft_rows(out)}
    assert recs[0]["id"] not in ids and recs[1]["id"] in ids and len(ids) == 19
    assert all(recs[0]["id"] != x["id"] for k in range(4) for x in lines(out / f"fold_{k}_train.jsonl"))
    assert sheet.read_text(encoding="utf-8").count("No") == 1  # reviewed sheet untouched


def test_spotcheck_has_at_least_one_row_and_is_seeded(tmp_path):
    c = make_candidates(tmp_path, n=3)
    export(c, tmp_path / "a", teacher()[0])
    export(c, tmp_path / "b", teacher()[0])
    a = (tmp_path / "a" / "spotcheck.csv").read_text(encoding="utf-8")
    assert a.count("\n") == 2 and a == (tmp_path / "b" / "spotcheck.csv").read_text(encoding="utf-8")


def test_teacher_failure_skips_row_and_cache_resumes(tmp_path, capsys):
    c = make_candidates(tmp_path, n=4)
    out = tmp_path / "o"
    client, _ = teacher(fail_on={2})
    r = export(c, out, client)
    assert r["rows"] == 3 and r["skipped"] == 1
    assert len(lines(out / "descriptions.jsonl")) == 3
    client2, fake2 = teacher()
    r2 = export(c, out, client2)
    assert r2["rows"] == 4 and len(fake2.calls) == 1


def test_cli_sft_data_wires_args(tmp_path, monkeypatch, capsys):
    from edgewatch import cli
    import edgewatch.train.sft_data as sd

    seen = {}

    def fake_export(cands, out, client, spot):
        seen.update(cands=cands, out=out, model=client.tier.model, timeout=client.timeout_s, spot=spot)
        return {"rows": 1, "folds": 1, "skipped": 2, "dropped": 0}

    monkeypatch.setattr(sd, "export", fake_export)
    monkeypatch.setenv("GPU_LLM_MODEL", "bigm")
    assert cli.main(["sft-data", "--candidates", "c.jsonl", "--out", "o"]) == 0
    assert seen["model"] == "bigm" and seen["spot"] is None and seen["timeout"] == 20.0
    assert "skipped 2" in capsys.readouterr().out


def test_cache_miss_when_label_flips(tmp_path):
    c = make_candidates(tmp_path, n=2, labels=[True, True])
    out = tmp_path / "o"
    export(c, out, teacher(text="first")[0])
    make_candidates(tmp_path, n=2, labels=[False, True])
    client, fake = teacher(text="second")
    export(c, out, client)
    assert len(fake.calls) == 1 and "HAS NOT" in fake.calls[0]["messages"][-1]["content"][1]["text"]
    rows = {r["id"]: r for r in sft_rows(out)}
    assert json.loads(rows["clip:0"]["messages"][2]["content"][0]["text"]) == {"abandoned": False, "description": "second"}
    assert "first" in rows["clip:1"]["messages"][2]["content"][0]["text"]


def test_torn_cache_line_tolerated(tmp_path):
    c = make_candidates(tmp_path, n=2)
    out = tmp_path / "o"
    export(c, out, teacher()[0])
    with (out / "descriptions.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "clip:1", "lab')
    client, fake = teacher()
    r = export(c, out, client)
    assert r["rows"] == 2 and fake.calls == []
    assert all(json.loads(x) for x in (out / "descriptions.jsonl").read_text(encoding="utf-8").splitlines())


def test_reviewed_sheet_not_overwritten_on_plain_rerun(tmp_path, capsys):
    c = make_candidates(tmp_path)
    out = tmp_path / "o"
    export(c, out, teacher()[0])
    sheet = out / "spotcheck.csv"
    reviewed = sheet.read_text(encoding="utf-8").replace(",\n", ",yes\n", 1)
    assert reviewed != sheet.read_text(encoding="utf-8")
    sheet.write_text(reviewed, encoding="utf-8")
    export(c, out, teacher()[0])
    assert sheet.read_text(encoding="utf-8") == reviewed
    assert "left untouched" in capsys.readouterr().out


def test_sft_assistant_text_roundtrips_inference_schema(tmp_path):
    from edgewatch.vlm import _Single

    c = make_candidates(tmp_path, n=2, labels=[False, True])
    export(c, tmp_path / "o", teacher()[0])
    for row, want in zip(sft_rows(tmp_path / "o"), [False, True]):
        v = _Single.model_validate_json(row["messages"][2]["content"][0]["text"])
        assert v.abandoned is want and v.description


def test_missing_spotcheck_path_writes_sheet_and_continues(tmp_path, capsys):
    c = make_candidates(tmp_path)
    out = tmp_path / "o"
    r = export(c, out, teacher()[0], spotcheck=out / "spotcheck.csv")
    assert r["rows"] == 20 and r["dropped"] == 0
    assert (out / "spotcheck.csv").exists()
    assert "does not exist" in capsys.readouterr().out
