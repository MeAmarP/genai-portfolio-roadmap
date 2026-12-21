"""Minimal structured-output LLM client for the judge and paraphrase mutator.

Talks to any OpenAI-compatible endpoint (default: a local llama-server).
"""

from __future__ import annotations

import os
from typing import Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LlmOutputError(Exception):
    """The model's reply could not be validated against the schema after a retry."""


class Llm(Protocol):
    def structured(self, system: str, user: str, schema: type[T]) -> T: ...


class LocalLlm:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.model = model or os.environ.get("LLM_MODEL", "local")
        self.client = client or OpenAI(
            base_url=base_url or os.environ.get("LLM_BASE_URL", "http://localhost:8080/v1"),
            api_key=api_key or os.environ.get("LLM_API_KEY", "sk-no-key"),
            max_retries=0,
        )

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        """Return a ``schema`` instance parsed from the model's JSON reply.

        On a pydantic ``ValidationError`` (including empty or missing content)
        the request is retried once with the error text appended to the user
        message; a second failure raises ``LlmOutputError``. API and transport
        errors (``openai.APIError`` and friends) propagate unchanged and are
        never retried.
        """
        error: ValidationError | None = None
        for attempt in range(2):
            prompt = user
            if error is not None:
                prompt = (
                    f"{user}\n\nYour previous reply was invalid:\n{error}\n"
                    "Reply again with JSON that matches the schema."
                )
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
                },
                temperature=0,
            )
            content = resp.choices[0].message.content if resp.choices else None
            try:
                return schema.model_validate_json(content or "")
            except ValidationError as exc:
                error = exc
        raise LlmOutputError(f"invalid {schema.__name__} after retry: {error}")
