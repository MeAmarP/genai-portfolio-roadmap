"""Fixed prompts and JSON schemas for the VLM verifier.

The system prompt is a constant so it stays byte-identical across calls (prompt cache).
"""
from __future__ import annotations

import copy

from edgewatch.schemas import Verdict

SYSTEM_PROMPT = (
    "You are a security camera assistant. You are shown a crop around an object that has "
    "been stationary for a while. Decide whether it is an abandoned object: left behind "
    "with no owner nearby, such as a bag, box or backpack. Parked vehicles, furniture, "
    "fixtures and objects someone is holding or standing next to are not abandoned. "
    "If the image is a grid of numbered cells, judge each cell on its own. "
    "Reply with JSON only, putting \"abandoned\" first, followed by a short description "
    "of the object."
)

SINGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "abandoned": {"type": "boolean"},
        "description": {"type": "string"},
    },
    "required": ["abandoned", "description"],
}

_TILED_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cell": {"type": "integer"},
                    "abandoned": {"type": "boolean"},
                    "description": {"type": "string"},
                },
                "required": ["cell", "abandoned", "description"],
            },
        }
    },
    "required": ["items"],
}


def tiled_schema(n_cells: int) -> dict:
    schema = copy.deepcopy(_TILED_SCHEMA)
    schema["properties"]["items"].update(minItems=n_cells, maxItems=n_cells)
    return schema


def user_text(n_cells: int, hint: Verdict | None = None) -> str:
    if n_cells > 1:
        text = (
            f"The image is a grid of {n_cells} cells numbered 1 to {n_cells}. "
            "Return exactly one item per cell, with its cell number."
        )
    else:
        text = "Is the object in this image abandoned?"
    if hint is not None:
        text += (
            f"\nThe edge model answered abandoned={str(hint.abandoned).lower()}: "
            f"{hint.description}"
        )
    return text
