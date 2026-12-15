"""Plain-language text for a rule-engine verdict (used by inference_example.py and the notebook).

The numbers and dates always come from the rule engine, never from the model's own `status` or
`eligible_from` fields. This file is a trimmed copy of the explanation code in rihai/demo/logic.py
so the release folder runs without the full repository.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rihai.rules import bnss479 as rules
from rihai.schema import MissingFact, Status, Verdict

DISCLAIMER = (
    "Screening aid, not legal advice. It reads a case note and applies Section 479 BNSS "
    "arithmetic. It does not know about delay caused by the accused, court discretion, special "
    "statutes (NDPS, UAPA) or anything missing from the note. A lawyer or the District Legal "
    "Services Authority (DLSA) must confirm every result before anyone acts on it."
)

STATUS_TITLE = {
    Status.ELIGIBLE_NOW: "Eligible now",
    Status.ELIGIBLE_ON_DATE: "Eligible on a date",
    Status.EXCLUDED_LIFE_OR_DEATH: "Not covered: life or death offence",
    Status.EXCLUDED_MULTIPLE_CASES: "Not covered: other cases pending",
    Status.INSUFFICIENT_INFO: "Not enough information",
}

MISSING_TEXT = {
    MissingFact.OFFENCES: "Which offence or section the person is charged with.",
    MissingFact.MAX_YEARS: (
        "The maximum punishment of a charged section (the section is not in the checked offence "
        "table and the note does not give it)."
    ),
    MissingFact.CUSTODY_START: "The date the person was arrested or went into custody.",
    MissingFact.FIRST_TIME_OFFENDER: "Whether the person was ever convicted of an offence before.",
    MissingFact.OTHER_PENDING_CASES: "Whether any other case is pending against the person.",
}

_FRACTION_WORDS = {"1/2": "one half", "1/3": "one third"}


def _years(value: float | None) -> str:
    if value is None:
        return "unknown"
    return f"{value:g} year" + ("" if value == 1 else "s")


def _other_law_text(set_aside: Sequence[Mapping[str, Any]] | None) -> str:
    """Plain sentence for charges under a law outside BNS and IPC, shown as the model wrote them."""
    shown = "; ".join(f"{c.get('code')} {c.get('section')}" for c in set_aside or [])
    if len(set_aside or []) > 1:
        return (
            f"{len(set_aside)} charges are under laws outside BNS and IPC (shown as written: "
            f"{shown}). The tool cannot look up their punishment, so a lawyer should check them "
            "by hand."
        )
    return (
        f"One charge is under a law outside BNS and IPC (shown as written: {shown}). "
        "The tool cannot look up its punishment, so a lawyer should check it by hand."
    )


def reasons_in_words(
    verdict: Verdict, set_aside: Sequence[Mapping[str, Any]] | None = None
) -> list[str]:
    """The engine's rule ids as plain sentences, with the engine's own numbers."""
    out: list[str] = []
    fraction = _FRACTION_WORDS.get(verdict.fraction or "", verdict.fraction or "")
    for rid in verdict.reasons:
        if rid == rules.R0B_LOOKUP:
            out.append("Maximum punishment taken from the checked offence table.")
        elif rid == rules.R0_OUT_OF_SCOPE:
            out.append("This is a pre-July-2024 (IPC era) case, which this tool does not decide.")
        elif rid == rules.R2_LIFE:
            out.append(
                "At least one charged offence is punishable with death or life imprisonment "
                "(Section 479(1) excludes it)."
            )
        elif rid == rules.R2B_LIFE_ALTERNATIVE:
            out.append(
                "Life imprisonment is only one option for the charged offence: it also allows a "
                "fixed term. Courts have applied Section 479 to such charges, so a lawyer should "
                "review this case."
            )
        elif rid == rules.R_OTHER_LAW:
            out.append(_other_law_text(set_aside))
        elif rid == rules.R3_MULTIPLE_CASES:
            out.append("Another case is pending against the person (Section 479(2)).")
        elif rid == rules.R3B_MULTIPLE_OFFENCES:
            out.append("More than one offence is charged (Section 479(2), strict reading).")
        elif rid == rules.R1_MISSING:
            out.append("Some facts the rule needs are missing (listed below).")
        elif rid in (rules.R4_GOVERNING_MAX, rules.R4_GOVERNING_MIN):
            which = "longest" if rid == rules.R4_GOVERNING_MAX else "shortest"
            out.append(
                f"The {which} maximum punishment among the charged offences governs: "
                f"{_years(verdict.governing_max_years)}."
            )
        elif rid == rules.R5_ONE_HALF:
            out.append(
                f"Previously convicted, so the required part is {fraction} of the maximum sentence."
            )
        elif rid == rules.R6_ONE_THIRD:
            out.append(
                f"First-time offender (never convicted), so the required part is {fraction} "
                "of the maximum sentence."
            )
        elif rid in (rules.R6B_ASSUME_NOT_FIRST, rules.R6C_ASSUME_FIRST):
            out.append(f"Prior conviction not stated; assumed for the {fraction} rule.")
        elif rid == rules.R7_ELIGIBLE_NOW and verdict.eligible_from:
            out.append(
                f"Time in custody ({verdict.days_in_custody} days) has reached the required "
                f"{verdict.threshold_days} days (since {verdict.eligible_from:%d %b %Y})."
            )
        elif rid == rules.R8_ELIGIBLE_ON_DATE and verdict.eligible_from:
            out.append(
                f"Time in custody so far is {verdict.days_in_custody} days; "
                f"{verdict.threshold_days} are required, which is reached on "
                f"{verdict.eligible_from:%d %b %Y}."
            )
        else:
            out.append(rid)
    return out


def summary_lines(verdict: Verdict) -> list[str]:
    """Title, date and reasons, then what is missing, as printable lines."""
    lines = [f"Decision: {STATUS_TITLE[verdict.status]} ({verdict.status.value})"]
    if verdict.eligible_from:
        lines.append(f"Eligible from: {verdict.eligible_from:%d %b %Y} ({verdict.eligible_from})")
    lines += [f"Why: {text}" for text in reasons_in_words(verdict)]
    lines += [f"Missing: {MISSING_TEXT[m]}" for m in verdict.missing_facts]
    return lines
