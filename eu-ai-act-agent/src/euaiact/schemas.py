from enum import Enum
from typing import Literal

from pydantic import BaseModel, field_validator

DISCLAIMER = (
    "This output is generated automatically for informational purposes only "
    "and is not legal advice."
)

ANNEX_IV_HEADINGS: list[str] = [
    "General description of the AI system",
    "Detailed description of the elements of the AI system and of the process for its development",
    "Detailed information about the monitoring, functioning and control of the AI system",
    "Description of the appropriateness of the performance metrics for the specific AI system",
    "Detailed description of the risk management system in accordance with Article 9",
    "Description of relevant changes made by the provider to the system through its lifecycle",
    "List of the harmonised standards applied in full or in part",
    "Copy of the EU declaration of conformity",
    "Detailed description of the system in place to evaluate the AI system performance in the post-market phase",
]

_RANKS = {"unacceptable": 3, "high": 2, "limited": 1, "minimal": 0}


class RiskTier(str, Enum):
    UNACCEPTABLE = "unacceptable"
    HIGH = "high"
    LIMITED = "limited"
    MINIMAL = "minimal"

    def rank(self) -> int:
        return _RANKS[self.value]


class Clause(BaseModel):
    ref: str
    text: str


class Classification(BaseModel):
    tier: RiskTier
    rationale: str
    citations: list[str]
    needs_review: bool = False


class Gap(BaseModel):
    requirement: str
    finding: str
    severity: Literal["low", "medium", "high"]
    citations: list[str]


class GapReport(BaseModel):
    gaps: list[Gap]
    needs_review: bool = False


class AnnexSection(BaseModel):
    number: int
    heading: str
    body: str
    citations: list[str]


class AnnexIVDraft(BaseModel):
    sections: list[AnnexSection]

    @field_validator("sections")
    @classmethod
    def _nine_in_order(cls, v: list[AnnexSection]) -> list[AnnexSection]:
        if [s.number for s in v] != list(range(1, 10)):
            raise ValueError("Annex IV draft must have exactly 9 sections numbered 1..9")
        return v


class AnnexIVDraftIn(BaseModel):
    """Lenient LLM-facing schema: no count/order validation; drafter normalises it."""

    sections: list[AnnexSection]


class ReviewDecision(BaseModel):
    action: Literal["approve", "edit", "reject"]
    tier: RiskTier | None = None
    note: str = ""
