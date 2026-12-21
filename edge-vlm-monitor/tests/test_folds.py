import json
import shutil
from pathlib import Path

import pytest

from edgewatch.cli import main
from edgewatch.data.folds import make_folds

SCENES = [f"s{i}" for i in range(10)] + ["s0", "s1"]  # duplicates collapse


def test_folds_group_scenes():
    a = make_folds(SCENES, 4, 0)
    assert set(a) == set(SCENES) and set(a.values()) <= {0, 1, 2, 3}
    assert a == make_folds(SCENES, 4, 0)
    assert a != make_folds(SCENES, 4, 1)


def test_folds_balanced():
    sizes = [list(make_folds(SCENES, 4, 0).values()).count(f) for f in range(4)]
    assert max(sizes) - min(sizes) <= 1


def test_folds_bounds():
    for k in (0, -1, 13):
        with pytest.raises(ValueError):
            make_folds(SCENES, k, 0)
    assert len(make_folds(SCENES, 10, 0)) == 10


def test_gt_cli(tmp_path, capsys):
    fix = Path(__file__).parent / "fixtures"
    raw = tmp_path / "raw"
    shutil.copytree(fix, raw)
    (raw / "avss2007").mkdir()
    out, folds = tmp_path / "gt.csv", tmp_path / "folds.json"
    args = ["gt", "--raw", str(raw), "--out", str(out), "--folds", str(folds)]
    with pytest.raises(ValueError, match="fps"):
        main(args)
    assert main(args + ["--fps", "30"]) == 0
    text = capsys.readouterr().out
    assert "avss2007: skipped" in text and "ASSUMED" in text
    assert len(out.read_text().splitlines()) == 4  # header + 3 datasets
    assert set(json.loads(folds.read_text())) == {"pets2006_S1", "aboda_video3", "cdnet_iom_abandonedBox"}
