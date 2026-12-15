"""Hypothesis property tests for the Section 479 BNSS engine."""

from __future__ import annotations

import datetime as dt

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rihai.rules.bnss479 import Section479Engine
from rihai.rules.config import Config479
from rihai.schema import CaseRecord, Code, Offence, Status, Verdict

SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
ELIGIBLE = {Status.ELIGIBLE_NOW, Status.ELIGIBLE_ON_DATE}

dates = st.dates(min_value=dt.date(2015, 1, 1), max_value=dt.date(2030, 12, 31))
max_years_st = st.one_of(
    st.sampled_from([0, 0.25, 0.5, 1, 1.5, 2, 3, 5, 7, 10, 14]),
    st.floats(min_value=0, max_value=40, allow_nan=False),
)
tri = st.one_of(st.none(), st.booleans())


@st.composite
def offences(draw, *, life_ok=True, complete=False):
    max_years = draw(max_years_st if complete else st.one_of(st.none(), max_years_st))
    if complete:
        life = draw(st.booleans() if life_ok else st.just(False))
    else:
        life = draw(tri if life_ok else st.one_of(st.none(), st.just(False)))
    return Offence(
        code=draw(st.sampled_from(list(Code))),
        section=draw(st.text(min_size=1, max_size=6)),
        max_years=max_years,
        life_or_death=life,
    )


@st.composite
def records(draw, *, complete=False, life_ok=True):
    """A CaseRecord that satisfies custody_start <= reference_date."""
    offs = draw(
        st.lists(
            offences(life_ok=life_ok, complete=complete), min_size=1 if complete else 0, max_size=3
        )
    )
    custody = draw(dates if complete else st.one_of(st.none(), dates))
    ref = (
        draw(dates) if custody is None else custody + dt.timedelta(days=draw(st.integers(0, 4000)))
    )
    return CaseRecord(
        offences=offs,
        custody_start=custody,
        reference_date=ref,
        first_time_offender=draw(st.booleans() if complete else tri),
        other_pending_cases=draw(st.booleans() if complete else tri),
        fir_date=draw(st.one_of(st.none(), dates)),
    )


configs = st.builds(
    Config479,
    multi_offence_policy=st.sampled_from(["max_of_offences", "min_of_offences"]),
    more_than_one_offence_in_case_excludes=st.booleans(),
    ipc_era_applies=st.booleans(),
    day_count=st.sampled_from(["calendar", "days365"]),
    first_offender_unknown_policy=st.sampled_from(
        ["insufficient_info", "assume_not_first", "assume_first"]
    ),
)


def eligible_record() -> st.SearchStrategy[CaseRecord]:
    """Complete, non-excluded records: they reach an ELIGIBLE_* verdict under the default config."""
    return records(complete=True, life_ok=False).filter(lambda r: r.other_pending_cases is False)


# --------------------------------------------------------------------------- monotonic


@SETTINGS
@given(r=eligible_record(), extra=st.integers(0, 5000))
def test_monotonic_in_reference_date(r, extra):
    engine = Section479Engine()
    later = r.model_copy(update={"reference_date": r.reference_date + dt.timedelta(days=extra)})
    a, b = engine.evaluate(r), engine.evaluate(later)
    assert a.eligible_from == b.eligible_from  # the date does not depend on today
    assert b.days_in_custody == a.days_in_custody + extra
    if a.status is Status.ELIGIBLE_NOW:
        assert b.status is Status.ELIGIBLE_NOW
    if b.status is Status.ELIGIBLE_ON_DATE:
        assert a.status is Status.ELIGIBLE_ON_DATE


@SETTINGS
@given(r=records(), cfg=configs, extra=st.integers(0, 5000))
def test_monotonic_for_any_input_and_config(r, cfg, extra):
    engine = Section479Engine(cfg)
    later = r.model_copy(update={"reference_date": r.reference_date + dt.timedelta(days=extra)})
    a, b = engine.evaluate(r), engine.evaluate(later)
    if a.status is Status.ELIGIBLE_NOW:
        assert b.status is Status.ELIGIBLE_NOW
    if a.status not in ELIGIBLE:
        assert b.status is a.status
        assert b.missing_facts == a.missing_facts


# ------------------------------------------------------------------ life or death dominates


@SETTINGS
@given(r=records(), cfg=configs, position=st.integers(0, 3))
def test_life_or_death_dominates(r, cfg, position):
    life = Offence(code=Code.BNS, section="302", max_years=None, life_or_death=True)
    offs = list(r.offences)
    offs.insert(min(position, len(offs)), life)
    # IPC-out-of-scope (switch off, IPC era) is the only rule that precedes it
    r2 = r.model_copy(update={"offences": offs})
    v = Section479Engine(cfg).evaluate(r2)
    if not cfg.ipc_era_applies and Section479Engine._is_ipc_era(r2):
        assert v.status is Status.INSUFFICIENT_INFO
    else:
        assert v.status is Status.EXCLUDED_LIFE_OR_DEATH
        assert v.eligible_from is None


@SETTINGS
@given(r=records(), blank=st.booleans())
def test_life_or_death_dominates_even_with_everything_else_missing(r, blank):
    life = Offence(code=Code.BNS, section="302", life_or_death=True)
    stripped = CaseRecord(offences=[life], reference_date=r.reference_date)
    full = r.model_copy(update={"offences": [life, *r.offences]})
    for rec in [stripped] if blank else [full]:
        assert Section479Engine().evaluate(rec).status is Status.EXCLUDED_LIFE_OR_DEATH


# --------------------------------------------------------------------------- removing a fact


@SETTINGS
@given(
    r=eligible_record(),
    which=st.sampled_from(
        [
            "custody_start",
            "first_time_offender",
            "other_pending_cases",
            "offences",
            "max_years",
            "life_flag",
        ]
    ),
)
def test_removing_a_required_fact_never_yields_eligible(r, which):
    engine = Section479Engine()
    assert engine.evaluate(r).status in ELIGIBLE  # the premise
    if which == "offences":
        broken = r.model_copy(update={"offences": []})
    elif which == "max_years":
        first = r.offences[0].model_copy(update={"max_years": None})
        broken = r.model_copy(update={"offences": [first, *r.offences[1:]]})
    elif which == "life_flag":
        first = r.offences[0].model_copy(update={"life_or_death": None})
        broken = r.model_copy(update={"offences": [first, *r.offences[1:]]})
    else:
        broken = r.model_copy(update={which: None})
    v = engine.evaluate(broken)
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts
    assert v.eligible_from is None and v.threshold_days is None


@SETTINGS
@given(r=records(), cfg=configs)
def test_missing_facts_never_eligible_under_default_policies(r, cfg):
    """With abstention policy and no IPC switch, an incomplete record is never ELIGIBLE."""
    cfg = cfg.model_copy(update={"first_offender_unknown_policy": "insufficient_info"})
    incomplete = (
        not r.offences
        or r.custody_start is None
        or r.first_time_offender is None
        or r.other_pending_cases is None
        or any(o.max_years is None or o.life_or_death is None for o in r.offences)
    )
    v = Section479Engine(cfg).evaluate(r)
    if incomplete:
        assert v.status not in ELIGIBLE


# --------------------------------------------------------------------------- output contract


@SETTINGS
@given(r=records(), cfg=configs)
def test_output_always_validates_as_verdict(r, cfg):
    v = Section479Engine(cfg).evaluate(r)
    assert Verdict.model_validate(v.model_dump()) == v
    assert Verdict.model_validate_json(v.model_dump_json()) == v
    assert v.reasons
    if v.status in ELIGIBLE:
        assert v.eligible_from is not None and v.missing_facts == []
        assert v.fraction in {"1/2", "1/3"}
        assert v.threshold_days == (v.eligible_from - r.custody_start).days
        assert v.days_in_custody == (r.reference_date - r.custody_start).days
        assert (v.status is Status.ELIGIBLE_NOW) == (r.reference_date >= v.eligible_from)
    else:
        assert v.eligible_from is None and v.fraction is None
        assert v.threshold_days is None and v.days_in_custody is None
    if v.status is Status.INSUFFICIENT_INFO and "R1_missing_facts" in v.reasons:
        assert v.missing_facts


@SETTINGS
@given(r=records(complete=True))
def test_first_time_offender_is_never_later_than_general(r):
    engine = Section479Engine()
    first = engine.evaluate(r.model_copy(update={"first_time_offender": True}))
    general = engine.evaluate(r.model_copy(update={"first_time_offender": False}))
    if first.status in ELIGIBLE and general.status in ELIGIBLE:
        assert first.eligible_from <= general.eligible_from


@SETTINGS
@given(r=eligible_record())
def test_min_policy_is_never_later_than_max_policy(r):
    mx = Section479Engine(Config479(multi_offence_policy="max_of_offences")).evaluate(r)
    mn = Section479Engine(Config479(multi_offence_policy="min_of_offences")).evaluate(r)
    assert mn.eligible_from <= mx.eligible_from
