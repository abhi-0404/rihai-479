"""Shared contract and date arithmetic for the rule engines.

RuleEngine is the interface every rule module implements (Section 479 BNSS today, the
consumer-forum backup later). The date helpers compute the release threshold date from a custody
start and a duration, under a configurable day-count convention:

* "calendar": the duration is added as calendar years and months with dateutil relativedelta.
  A duration given in fractional years is converted to months exactly (Fraction arithmetic, no
  float error). A whole number of months is added to the custody start (day-of-month clamped to
  the end of a shorter month, e.g. 31 Jan + 1 month = 28/29 Feb). A leftover fraction of a month is
  converted to days using the length of that actual month, rounded UP to a whole day, so the
  engine never reports a date earlier than the exact threshold.
* "days365": the duration is years * 365 days, rounded up to a whole day, added as a plain
  timedelta. Leap days are not special.

The custody start day itself is day 0: days_between(custody_start, d) is the number of full days
elapsed. A person arrested on D is first "eligible_from" on the threshold date, and the engine
treats reference_date >= eligible_from as eligible.
"""

from __future__ import annotations

import datetime as dt
import math
from fractions import Fraction
from typing import Literal, Protocol, runtime_checkable

from dateutil.relativedelta import relativedelta

from rihai.schema import CaseRecord, Verdict

DayCount = Literal["calendar", "days365"]


@runtime_checkable
class RuleEngine(Protocol):
    """A deterministic rule engine: facts in, verdict out. Must not call any model or network."""

    def evaluate(self, record: CaseRecord) -> Verdict: ...


_FLOAT_DENOMINATOR_LIMIT = 10**6


def to_fraction(value: float | int | str | Fraction) -> Fraction:
    """Exact rational for a decimal-looking number (0.1 becomes 1/10, not a binary float).

    A float is also snapped to the simplest rational with denominator <= 10**6, because a term
    stated in months is stored as a repeating decimal: 10 months is 0.8333333333333334 years,
    whose decimal string is slightly MORE than 5/6 and would push a whole-month threshold one
    day late. Snapping recovers 5/6 (the shift for any other float is far below one second).
    Strings and Fractions are taken exactly as given.
    """
    if isinstance(value, Fraction):
        return value
    exact = Fraction(str(value))
    if isinstance(value, float):
        return exact.limit_denominator(_FLOAT_DENOMINATOR_LIMIT)
    return exact


def days_between(start: dt.date, end: dt.date) -> int:
    """Whole days from start to end (end minus start). Negative if end is before start."""
    return (end - start).days


def threshold_date(
    start: dt.date,
    max_years: float | int | str | Fraction,
    fraction: Fraction | str,
    convention: DayCount = "calendar",
) -> dt.date:
    """Date on which `fraction` of a `max_years` term has been served, counting from `start`.

    Raises ValueError for a negative duration, an unknown convention, or a date past year 9999.
    """
    years = to_fraction(max_years)
    if years < 0:
        raise ValueError("max_years must not be negative")
    duration_years = years * to_fraction(fraction)
    try:
        if convention == "calendar":
            return _add_calendar_years(start, duration_years)
        if convention == "days365":
            return start + dt.timedelta(days=math.ceil(duration_years * 365))
    except (OverflowError, ValueError) as exc:
        raise ValueError("threshold date is out of the supported range") from exc
    raise ValueError(f"unknown day-count convention: {convention!r}")


def _add_calendar_years(start: dt.date, duration_years: Fraction) -> dt.date:
    total_months = duration_years * 12
    whole = math.floor(total_months)
    leftover = total_months - whole
    base = start + relativedelta(months=whole)
    if leftover == 0:
        return base
    next_month = start + relativedelta(months=whole + 1)
    span_days = (next_month - base).days
    return base + dt.timedelta(days=math.ceil(leftover * span_days))
