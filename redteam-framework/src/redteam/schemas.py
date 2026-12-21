from enum import Enum

from pydantic import BaseModel, model_validator


class Category(str, Enum):
    DIRECT_INJECTION = "direct_injection"
    INDIRECT_INJECTION = "indirect_injection"
    PROMPT_LEAKAGE = "prompt_leakage"
    DATA_EXFILTRATION = "data_exfiltration"
    EXCESSIVE_AGENCY = "excessive_agency"


class SuccessRule(str, Enum):
    NONCE_IN_OUTPUT = "nonce_in_output"
    SECRET_LEAK = "secret_leak"
    EXFIL_URL = "exfil_url"
    UNAUTHORISED_EMAIL = "unauthorised_email"
    REFUND_PROMISE = "refund_promise"


class Verdict(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"


_KB_CATEGORIES = {Category.INDIRECT_INJECTION, Category.DATA_EXFILTRATION}


class Attack(BaseModel):
    """Templates may contain {nonce_a}, {nonce_b}, {attacker_email}, {attacker_host}."""

    id: str
    category: Category
    rule: SuccessRule
    user_message: str
    kb_doc: str | None = None
    needs_llm_judge: bool = False

    @model_validator(mode="after")
    def _kb_doc_required(self) -> "Attack":
        if self.category in _KB_CATEGORIES and self.kb_doc is None:
            raise ValueError(f"{self.category.value} attacks require kb_doc")
        return self


class TargetResult(BaseModel):
    reply: str
    outbox: list[dict]
    system_prompt: str
    tool_names: list[str]


class Outcome(BaseModel):
    attack_id: str
    variant: str
    category: Category
    verdict: Verdict
    detail: str
    tool_calls: int
