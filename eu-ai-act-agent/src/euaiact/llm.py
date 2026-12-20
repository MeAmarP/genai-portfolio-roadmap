import os
from typing import Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LlmOutputError(Exception):
    """The LLM did not return output matching the requested schema."""


class Llm(Protocol):
    def structured(self, system: str, user: str, schema: type[T]) -> T: ...


def _timeout_from_env() -> float:
    raw = os.environ.get("LLM_TIMEOUT", "600")
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"LLM_TIMEOUT must be a positive number of seconds, got {raw!r}") from None
    if not value > 0:
        raise ValueError(f"LLM_TIMEOUT must be a positive number of seconds, got {raw!r}")
    return value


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
            max_retries=0,  # transport errors must propagate, not be retried silently
            timeout=_timeout_from_env(),
        )

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        """Return a validated `schema` instance.

        Makes at most two requests: if the first reply fails validation, the
        error is appended to the user message for one retry, then
        LlmOutputError is raised. LlmOutputError covers output-validation
        failure only; API and transport errors (openai.APIConnectionError,
        APIStatusError, ...) propagate unchanged and are not retried.
        """
        last_error: ValidationError | None = None
        for _ in range(2):
            content = user
            if last_error is not None:
                content = (
                    f"{user}\n\nYour previous reply was invalid: {last_error}. "
                    "Reply with valid JSON matching the schema only."
                )
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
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
