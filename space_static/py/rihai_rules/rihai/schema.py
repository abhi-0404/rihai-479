"""Data contracts for Rihai-479.

CaseRecord: the structured ground-truth record a case narrative is rendered from.
ModelOutput: the strict JSON the model must emit (facts first, verdict last). See
docs/PROJECT_PLAN.md section 0.1.
Verdict: what the rule engine returns for a CaseRecord (or for model-extracted facts).
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Status(StrEnum):
    ELIGIBLE_NOW = "ELIGIBLE_NOW"
    ELIGIBLE_ON_DATE = "ELIGIBLE_ON_DATE"
    EXCLUDED_LIFE_OR_DEATH = "EXCLUDED_LIFE_OR_DEATH"
    EXCLUDED_MULTIPLE_CASES = "EXCLUDED_MULTIPLE_CASES"
    INSUFFICIENT_INFO = "INSUFFICIENT_INFO"


class Code(StrEnum):
    BNS = "BNS"
    IPC = "IPC"


class MissingFact(StrEnum):
    """Facts the engine needs. Listed in missing_facts when absent from the case note."""

    OFFENCES = "offences"
    MAX_YEARS = "max_years"
    CUSTODY_START = "custody_start"
    FIRST_TIME_OFFENDER = "first_time_offender"
    OTHER_PENDING_CASES = "other_pending_cases"


class Offence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: Code
    section: str = Field(min_length=1, description='Statute section, e.g. "303(2)"')
    max_years: float | None = Field(
        default=None, ge=0, description="Maximum term of imprisonment in years; None if unknown"
    )
    life_or_death: bool | None = Field(
        default=None, description="True if punishable with death or imprisonment for life"
    )


class CaseRecord(BaseModel):
    """Ground-truth facts of one undertrial case. None means the fact is not stated."""

    model_config = ConfigDict(extra="forbid")

    offences: list[Offence] = Field(default_factory=list)
    custody_start: dt.date | None = None
    reference_date: dt.date
    first_time_offender: bool | None = None
    other_pending_cases: bool | None = None
    fir_date: dt.date | None = Field(
        default=None, description="Date the case was registered (IPC-era vs BNS-era applicability)"
    )


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Status
    eligible_from: dt.date | None = None
    missing_facts: list[MissingFact] = Field(default_factory=list)
    governing_max_years: float | None = None
    fraction: str | None = Field(default=None, description='"1/2" or "1/3"')
    threshold_days: int | None = None
    days_in_custody: int | None = None
    reasons: list[str] = Field(
        default_factory=list, description="Rule ids that fired (see docs/RULES_SPEC.md)"
    )


class ModelOutput(BaseModel):
    """Strict JSON contract for the model (plan section 0.1). Order: facts, then verdict."""

    model_config = ConfigDict(extra="forbid")

    offences: list[Offence] = Field(default_factory=list)
    custody_start: dt.date | None = None
    reference_date: dt.date
    first_time_offender: bool | None = None
    other_pending_cases: bool | None = None
    missing_facts: list[MissingFact] = Field(default_factory=list)
    status: Status
    eligible_from: dt.date | None = None

    def to_record(self) -> CaseRecord:
        """Facts the model extracted, as a CaseRecord for the rule engine (protocol P)."""
        return CaseRecord(
            offences=list(self.offences),
            custody_start=self.custody_start,
            reference_date=self.reference_date,
            first_time_offender=self.first_time_offender,
            other_pending_cases=self.other_pending_cases,
        )
