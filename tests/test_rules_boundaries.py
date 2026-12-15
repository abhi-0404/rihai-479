"""Boundary tests: threshold day -1/0/+1, leap days, 31st plus months, same-day arrest, bad dates,
plus unit tests of the date helpers in rihai/rules/base.py."""

from __future__ import annotations

import datetime as dt
from fractions import Fraction

import pytest

from rihai.rules.base import days_between, threshold_date, to_fraction
from rihai.rules.bnss479 import Section479Engine
from rihai.rules.config import Config479
from rihai.schema import CaseRecord, Code, Offence, Status

D = dt.date


def record(max_years, custody, ref, first=False, life=False):
    return CaseRecord(
        offences=[Offence(code=Code.BNS, section="1", max_years=max_years, life_or_death=life)],
        custody_start=custody,
        reference_date=ref,
        first_time_offender=first,
        other_pending_cases=False,
    )


def evaluate(r, day_count="calendar"):
    return Section479Engine(Config479(day_count=day_count)).evaluate(r)


# --------------------------------------------------------------------------- threshold -1 / 0 / +1


@pytest.mark.parametrize("day_count", ["calendar", "days365"])
@pytest.mark.parametrize(
    ("max_years", "custody", "first"),
    [
        (2, D(2023, 5, 17), False),
        (3, D(2024, 3, 14), True),
        (7, D(2022, 1, 31), True),
        (0.25, D(2024, 1, 31), False),
        (10, D(2020, 2, 29), False),
    ],
)
def test_day_before_on_and_after_threshold(max_years, custody, first, day_count):
    eligible_from = evaluate(
        record(max_years, custody, D(2035, 1, 1), first), day_count
    ).eligible_from
    one = dt.timedelta(days=1)
    before = evaluate(record(max_years, custody, eligible_from - one, first), day_count)
    on = evaluate(record(max_years, custody, eligible_from, first), day_count)
    after = evaluate(record(max_years, custody, eligible_from + one, first), day_count)
    assert before.status is Status.ELIGIBLE_ON_DATE
    assert before.days_in_custody == before.threshold_days - 1
    assert on.status is Status.ELIGIBLE_NOW
    assert on.days_in_custody == on.threshold_days
    assert after.status is Status.ELIGIBLE_NOW
    assert after.days_in_custody == after.threshold_days + 1
    assert before.eligible_from == on.eligible_from == after.eligible_from


# --------------------------------------------------------------------------- calendar edge cases


@pytest.mark.parametrize(
    ("custody", "max_years", "fraction", "expected"),
    [
        # leap-day custody start: +1 year clamps to 28 Feb, +4 years lands on 29 Feb
        (D(2024, 2, 29), 3, "1/3", D(2025, 2, 28)),
        (D(2024, 2, 29), 8, "1/2", D(2028, 2, 29)),
        (D(2024, 2, 29), 2, "1/2", D(2025, 2, 28)),
        # 31st plus months clamps to month end
        (D(2024, 1, 31), 1, "1/2", D(2024, 7, 31)),
        (D(2024, 8, 31), 1, "1/2", D(2025, 2, 28)),
        (D(2023, 10, 31), 1, "1/3", D(2024, 2, 29)),
        (D(2025, 10, 31), 1, "1/3", D(2026, 2, 28)),
        (D(2024, 5, 31), 0.25, "1/3", D(2024, 6, 30)),
        # fractional month, rounded up to a whole day of that month: 1.5 months from 31 Jan 2024
        # = 1 month (29 Feb) + half of 31 days (15.5 days) = 29 Feb + 16 days
        (D(2024, 1, 31), 0.25, "1/2", D(2024, 3, 16)),
        # exact month ends and year boundaries
        (D(2024, 12, 31), 2, "1/2", D(2025, 12, 31)),
        (D(2023, 3, 1), 0, "1/2", D(2023, 3, 1)),
    ],
)
def test_calendar_thresholds(custody, max_years, fraction, expected):
    assert threshold_date(custody, max_years, fraction, "calendar") == expected


def test_fractional_month_never_rounds_down():
    # 1/2 of 5 months = 2.5 months from 1 Jan 2025: 2 months -> 1 Mar, plus half of the
    # 31 days of March = 15.5, rounded up to 16 days.
    assert threshold_date(D(2025, 1, 1), Fraction(5, 12), "1/2", "calendar") == D(2025, 3, 17)


def test_days365_thresholds():
    assert threshold_date(D(2024, 3, 14), 3, "1/3", "days365") == D(2025, 3, 14)
    assert threshold_date(D(2024, 1, 1), 1, "1/2", "days365") == D(2024, 7, 2)  # ceil(182.5) = 183
    assert threshold_date(D(2024, 1, 1), 0, "1/2", "days365") == D(2024, 1, 1)


def test_exact_arithmetic_for_decimal_years():
    # 0.1 as a binary float is not 1/10; the helper must not drift
    assert to_fraction(0.1) == Fraction(1, 10)
    assert to_fraction(Fraction(1, 3)) == Fraction(1, 3)
    assert to_fraction("1/3") == Fraction(1, 3)
    # 1.2 years * 1/2 = 7.2 months: 7 months (1 Aug) + 0.2 of 31 days = 6.2, rounded up to 7 days
    assert threshold_date(D(2024, 1, 1), 1.2, "1/2", "calendar") == D(2024, 8, 8)


# Independent spot checks, worked by hand on a paper calendar (reviewer, not derived from the code).
@pytest.mark.parametrize(
    ("custody", "max_years", "fraction", "convention", "expected"),
    [
        # 1/3 of 7 years = 28 months; 30 Nov 2023 + 28 months = 30 Mar 2026
        (D(2023, 11, 30), 7, "1/3", "calendar", D(2026, 3, 30)),
        # 1/2 of 10 years = 5 years from a leap day: 29 Feb 2025 does not exist, clamp to 28 Feb
        (D(2020, 2, 29), 10, "1/2", "calendar", D(2025, 2, 28)),
        # 1/3 of 10 years = 40 months; 31 Oct 2023 + 40 months = Feb 2027, clamp to 28 Feb
        (D(2023, 10, 31), 10, "1/3", "calendar", D(2027, 2, 28)),
        # 1/3 of 3 years = 12 months across 29 Feb 2024: 366 days, still the same day-of-month
        (D(2023, 3, 1), 3, "1/3", "calendar", D(2024, 3, 1)),
        # days365: 7 * 365 / 3 = 851.67, rounded up to 852 days; 1 Jan 2024 + 852 days = 2 May 2026
        (D(2024, 1, 1), 7, "1/3", "days365", D(2026, 5, 2)),
        # maximum stated in months, stored as a float: 10 months = 0.8333.. years, 1/2 = 5 months
        (D(2024, 1, 15), 10 / 12, "1/2", "calendar", D(2024, 6, 15)),
        (D(2024, 1, 15), 14 / 12, "1/2", "calendar", D(2024, 8, 15)),
        (D(2024, 1, 15), 28 / 12, "1/2", "calendar", D(2025, 3, 15)),
        # 1 month maximum, 1/2 = half a month: Feb 2024 span is 29 days, 14.5 rounds up to 15
        (D(2024, 2, 10), 1 / 12, "1/2", "calendar", D(2024, 2, 25)),
    ],
)
def test_hand_worked_spot_checks(custody, max_years, fraction, convention, expected):
    assert threshold_date(custody, max_years, fraction, convention) == expected


def test_float_month_terms_snap_to_exact_twelfths():
    """Regression: 0.8333333333333334 is a hair above 5/6 and once gave a date one day late."""
    for n in range(1, 241):
        assert to_fraction(n / 12) == Fraction(n, 12)
    assert to_fraction(1 / 365) == Fraction(1, 365)
    assert to_fraction("0.8333333333333334") != Fraction(5, 6)  # strings stay exact
    assert to_fraction(3) == 3


# --------------------------------------------------------------------------- same-day and invalid


def test_custody_start_equals_reference_date():
    v = evaluate(record(3, D(2026, 1, 1), D(2026, 1, 1)))
    assert v.status is Status.ELIGIBLE_ON_DATE
    assert v.days_in_custody == 0
    assert v.threshold_days > 0


def test_zero_term_is_eligible_the_same_day():
    v = evaluate(record(0, D(2026, 1, 1), D(2026, 1, 1)))
    assert v.status is Status.ELIGIBLE_NOW
    assert v.threshold_days == 0 and v.days_in_custody == 0


@pytest.mark.parametrize("life", [False, True])
def test_future_custody_start_raises(life):
    with pytest.raises(ValueError):
        evaluate(record(3, D(2026, 12, 11), D(2026, 12, 10), life=life))


def test_future_custody_start_raises_even_with_other_facts_missing():
    r = CaseRecord(custody_start=D(2027, 1, 1), reference_date=D(2026, 1, 1))
    with pytest.raises(ValueError):
        Section479Engine().evaluate(r)


def test_date_past_year_9999_raises():
    with pytest.raises(ValueError, match="out of the supported range"):
        evaluate(record(100, D(9999, 1, 1), D(9999, 12, 31)))
    with pytest.raises(ValueError, match="out of the supported range"):
        threshold_date(D(9999, 1, 1), 100, "1/2", "days365")


# --------------------------------------------------------------------------- helpers


def test_days_between():
    assert days_between(D(2024, 2, 28), D(2024, 3, 1)) == 2  # leap year
    assert days_between(D(2025, 2, 28), D(2025, 3, 1)) == 1
    assert days_between(D(2025, 1, 1), D(2025, 1, 1)) == 0
    assert days_between(D(2025, 1, 2), D(2025, 1, 1)) == -1


def test_threshold_date_rejects_bad_arguments():
    with pytest.raises(ValueError, match="negative"):
        threshold_date(D(2024, 1, 1), -1, "1/2", "calendar")
    with pytest.raises(ValueError, match="unknown day-count"):
        threshold_date(D(2024, 1, 1), 3, "1/2", "lunar")  # type: ignore[arg-type]
