import pytest
from pydantic import ValidationError

from edgewatch.config import Settings
from edgewatch.schemas import Box, Candidate, Event


def test_box_iou():
    assert Box(x=0, y=0, w=10, h=10).iou(Box(x=0, y=0, w=10, h=10)) == 1.0
    assert Box(x=0, y=0, w=10, h=10).iou(Box(x=20, y=20, w=5, h=5)) == 0.0
    assert Box(x=0, y=0, w=10, h=10).iou(Box(x=5, y=0, w=10, h=10)) == pytest.approx(1 / 3)


def test_box_helpers():
    b = Box(x=10, y=20, w=30, h=40)
    assert b.center() == (25.0, 40.0)
    assert b.max_side() == 40


def test_decided_by_rejects_unknown():
    cand = Candidate(id="c1", clip_id="k", t=1.0, box=Box(x=0, y=0, w=1, h=1), frame_index=3)
    with pytest.raises(ValidationError):
        Event(candidate=cand, edge=None, gpu=None, alert=True, decided_by="gpu", timings={}, crop_path=None)


def test_settings_defaults():
    s = Settings()
    assert (s.unattended_s, s.static_s, s.owner_radius_scale, s.crop_margin) == (30.0, 5.0, 3.0, 1.5)
    assert (s.tile_px, s.max_tile, s.cutoff, s.escalation_timeout_s) == (512, 4, 0.8, 20.0)
    assert (s.queue_max, s.event_window_s, s.match_iou, s.n_folds, s.seed) == (32, 60.0, 0.3, 4, 0)


def test_tiers_from_env(monkeypatch):
    for k in ("EDGE_LLM_BASE_URL", "EDGE_LLM_MODEL", "GPU_LLM_BASE_URL", "GPU_LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = Settings.from_env()
    assert s.edge_tier().base_url == "http://localhost:8080/v1"
    assert s.edge_tier().model == "edge"
    assert s.gpu_tier().base_url == "http://laptop.local:8081/v1"
    assert s.gpu_tier().model == "gpu"
    assert s.gpu_tier().api_key == "sk-no-key"
    monkeypatch.setenv("EDGE_LLM_MODEL", "e2")
    monkeypatch.setenv("LLM_API_KEY", "k")
    s = Settings.from_env()
    assert s.edge_tier().model == "e2" and s.gpu_tier().api_key == "k"
