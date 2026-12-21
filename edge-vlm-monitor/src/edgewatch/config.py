"""Settings and per-tier LLM configuration."""
from __future__ import annotations

import os

from pydantic import BaseModel


class TierConfig(BaseModel):
    base_url: str
    model: str
    api_key: str


class Settings(BaseModel):
    unattended_s: float = 30.0
    static_s: float = 5.0
    owner_radius_scale: float = 3.0
    crop_margin: float = 1.5
    tile_px: int = 512
    max_tile: int = 4
    cutoff: float = 0.8
    escalation_timeout_s: float = 20.0
    queue_max: int = 32
    event_window_s: float = 60.0
    match_iou: float = 0.3
    n_folds: int = 4
    seed: int = 0

    edge_base_url: str = "http://localhost:8080/v1"
    edge_model: str = "edge"
    gpu_base_url: str = "http://laptop.local:8081/v1"
    gpu_model: str = "gpu"
    api_key: str = "sk-no-key"

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        d = cls()
        return cls(
            edge_base_url=env.get("EDGE_LLM_BASE_URL", d.edge_base_url),
            edge_model=env.get("EDGE_LLM_MODEL", d.edge_model),
            gpu_base_url=env.get("GPU_LLM_BASE_URL", d.gpu_base_url),
            gpu_model=env.get("GPU_LLM_MODEL", d.gpu_model),
            api_key=env.get("LLM_API_KEY", d.api_key),
            cutoff=float(env["EDGE_CUTOFF"]) if env.get("EDGE_CUTOFF") else d.cutoff,
        )

    def edge_tier(self) -> TierConfig:
        return TierConfig(base_url=self.edge_base_url, model=self.edge_model, api_key=self.api_key)

    def gpu_tier(self) -> TierConfig:
        return TierConfig(base_url=self.gpu_base_url, model=self.gpu_model, api_key=self.api_key)
