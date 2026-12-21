"""OpenAI-compatible VLM client with log-probability confidence."""
from __future__ import annotations

import base64
import io
import math
import re
import time
from typing import Any

from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, ValidationError

from edgewatch.config import TierConfig
from edgewatch.prompts import SINGLE_SCHEMA, SYSTEM_PROMPT, tiled_schema, user_text
from edgewatch.schemas import Verdict


class VlmOutputError(Exception):
    """The model's reply could not be validated after a retry."""


class _Single(BaseModel):
    abandoned: bool
    description: str


class _Item(_Single):
    cell: int


class _Tiled(BaseModel):
    items: list[_Item]


_KEY = re.compile(r'"abandoned"\s*:\s*')
_STRIP = " \t\r\n\f\v:\",}"


def _is_logprob(lp: Any) -> bool:
    return isinstance(lp, (int, float)) and not isinstance(lp, bool) and not math.isnan(lp)


def confidence_from_logprobs(content_tokens: list | None, item_index: int, value: bool) -> float | None:
    """Probability share of the chosen side at the ``item_index``-th ``abandoned`` value.

    Returns None when logprobs are absent, the value token cannot be located, or a log-probability
    there is null or not a number.
    """
    if not content_tokens:
        return None
    spans: list[tuple[int, int]] = []
    pos = 0
    for tok in content_tokens:
        spans.append((pos, pos + len(tok.token)))
        pos += len(tok.token)
    text = "".join(t.token for t in content_tokens)
    matches = list(_KEY.finditer(text))
    if item_index >= len(matches):
        return None
    start = matches[item_index].end()
    chosen = next((t for t, (a, b) in zip(content_tokens, spans) if a <= start < b), None)
    if chosen is None:
        return None
    alts: dict[str, float] = {a.token: a.logprob for a in (chosen.top_logprobs or [])}
    alts.setdefault(chosen.token, chosen.logprob)
    if not all(_is_logprob(lp) for lp in alts.values()):
        return None
    sides = {"true": 0.0, "false": 0.0}
    for token, lp in alts.items():
        norm = token.strip(_STRIP)
        if not norm:
            continue
        for side in sides:
            if side.startswith(norm):
                sides[side] += math.exp(lp)
    mine = sides["true" if value else "false"]
    other = sides["false" if value else "true"]
    if mine <= 0:
        return None
    return mine if other <= 0 else mine / (mine + other)


def _timings(resp: Any) -> dict | None:
    t = getattr(resp, "timings", None)
    if t is None:
        t = (getattr(resp, "model_extra", None) or {}).get("timings")
    return dict(t) if isinstance(t, dict) else None


def image_data_uri(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class VlmClient:
    def __init__(self, tier: TierConfig, client: OpenAI | None = None, timeout_s: float | None = None) -> None:
        self.tier = tier
        self.timeout_s = timeout_s
        self.client = client or OpenAI(
            base_url=tier.base_url, api_key=tier.api_key, max_retries=0, timeout=timeout_s
        )

    def verify(self, image: Image.Image, n_cells: int = 1, hint: Verdict | None = None) -> list[Verdict]:
        schema = tiled_schema(n_cells) if n_cells > 1 else SINGLE_SCHEMA
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_uri(image)}},
                    {"type": "text", "text": user_text(n_cells, hint)},
                ],
            },
        ]
        error: Exception | None = None
        for _ in range(2):
            t0 = time.perf_counter()
            resp = self.client.chat.completions.create(
                model=self.tier.model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "verdict", "schema": schema},
                },
                temperature=0,
                logprobs=True,
                top_logprobs=5,
                max_tokens=120,
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            try:
                return self._parse(resp, n_cells, latency_ms)
            except (ValidationError, ValueError) as exc:
                error = exc
        raise VlmOutputError(f"invalid VLM reply after retry: {error}")

    def _parse(self, resp: Any, n_cells: int, latency_ms: float) -> list[Verdict]:
        choice = resp.choices[0] if resp.choices else None
        content = (choice.message.content if choice else None) or ""
        lp = getattr(choice, "logprobs", None) if choice else None
        tokens = getattr(lp, "content", None) if lp else None
        timings = _timings(resp)
        if n_cells > 1:
            items = _Tiled.model_validate_json(content).items
            if len(items) != n_cells:
                raise ValueError(f"expected {n_cells} items, got {len(items)}")
            if sorted(it.cell for it in items) != list(range(1, n_cells + 1)):
                raise ValueError(f"cells must be 1..{n_cells}, got {[it.cell for it in items]}")
        else:
            items = [_Single.model_validate_json(content)]
        out = [
            (getattr(it, "cell", 0), Verdict(
                abandoned=it.abandoned,
                description=it.description,
                confidence=confidence_from_logprobs(tokens, i, it.abandoned),
                model=self.tier.model,
                latency_ms=latency_ms,
                server_timings=timings,
            ))
            for i, it in enumerate(items)
        ]
        out.sort(key=lambda p: p[0])
        return [v for _, v in out]
