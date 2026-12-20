import os
from typing import Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LlmOutputError(Exception):
    """The LLM did not return output matching the requested schema."""


class Llm(Protocol):
    def structured(self, system: str, user: str, schema: type[T]) -> T: ...


class LocalLlm:
    """Llm backed by a local llama-server (OpenAI-compatible API)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        client: OpenAI | None = None,
    ):
        self.model = model or os.environ.get("LLM_MODEL", "local")
        self.client = client or OpenAI(
            base_url=base_url or os.environ.get("LLM_BASE_URL", "http://localhost:8080/v1"),
            api_key=api_key or os.environ.get("LLM_API_KEY", "sk-no-key"),
        )

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        last_error: Exception | None = None
        for _ in range(2):
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "schema": schema.model_json_schema(),
                    },
                },
            )
            try:
                return schema.model_validate_json(resp.choices[0].message.content or "")
            except ValidationError as e:
                last_error = e
        raise LlmOutputError(f"LLM output failed {schema.__name__} validation twice: {last_error}")
