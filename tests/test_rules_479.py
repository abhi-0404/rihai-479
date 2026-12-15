"""Table-driven tests: one test (or table) per clause of the Section 479 BNSS engine and per switch.

Rule ids and precedence are documented in rihai/rules/bnss479.py and docs/RULES_SPEC.md.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from pydantic import ValidationError

from rihai.rules.base import RuleEngine
from rihai.rules.bnss479 import Section479Engine
from rihai.rules.config import DEFAULT_CONFIG_PATH, Config479, load_config
from rihai.schema import CaseRecord, Code, MissingFact, Offence, Status, Verdict

D = dt.date
_UNSET = object()
HERO_CUSTODY = D(2024, 3, 14)
HERO_REF = D(2026, 12, 10)


def off(max_years=3.0, life=False, code="BNS", section="303(2)") -> Offence:
    return Offence(code=Code(code), section=section, max_years=max_years, life_or_death=life)


def rec(
    offences=_UNSET,
    custody=HERO_CUSTODY,
    ref=HERO_REF,
    first=True,
    pending=False,
    fir=None,
) -> CaseRecord:
    return CaseRecord(
        offences=[off()] if offences is _UNSET else offences,
        custody_start=custody,
        reference_date=ref,
        first_time_offender=first,
        other_pending_cases=pending,
        fir_date=fir,
    )


def run(record: CaseRecord, lookup=None, **cfg) -> Verdict:
    return Section479Engine(Config479(**cfg), lookup).evaluate(record)


# --------------------------------------------------------------------------- demo hero case


def test_hero_case_single_offence_first_time():
    """Demo hero: BNS 303(2) max 3, first-time, custody 2024-03-14, ref 2026-12-10."""
    v = Section479Engine().evaluate(rec())
    assert v.status is Status.ELIGIBLE_NOW
    assert v.eligible_from == D(2025, 3, 14)
    assert v.fraction == "1/3"
    assert v.governing_max_years == 3
    assert v.threshold_days == 365
    assert v.days_in_custody == 1001
    assert (D(2026, 12, 10) - v.eligible_from).days == 636
    assert v.missing_facts == []
    assert v.reasons == [
        "R4_governing_max_of_offences",
        "R6_first_offender_one_third",
        "R7_eligible_now",
    ]


def test_engine_satisfies_protocol_and_defaults():
    engine = Section479Engine()
    assert isinstance(engine, RuleEngine)
    assert engine.config == Config479()


# --------------------------------------------------------------------------- 479(1) and proviso 1


@pytest.mark.parametrize(
    ("max_years", "first", "custody", "ref", "status", "eligible_from", "fraction", "reason"),
    [
        # 479(1): one-half of 4 years = 2 years
        (
            4,
            False,
            D(2023, 1, 10),
            D(2025, 1, 10),
            Status.ELIGIBLE_NOW,
            D(2025, 1, 10),
            "1/2",
            "R5_general_one_half",
        ),
        (
            4,
            False,
            D(2023, 1, 10),
            D(2024, 12, 1),
            Status.ELIGIBLE_ON_DATE,
            D(2025, 1, 10),
            "1/2",
            "R5_general_one_half",
        ),
        # proviso 1: one-third of 7 years = 28 months
        (
            7,
            True,
            D(2022, 1, 5),
            D(2024, 5, 5),
            Status.ELIGIBLE_NOW,
            D(2024, 5, 5),
            "1/3",
            "R6_first_offender_one_third",
        ),
        (
            7,
            True,
            D(2022, 1, 5),
            D(2024, 5, 4),
            Status.ELIGIBLE_ON_DATE,
            D(2024, 5, 5),
            "1/3",
            "R6_first_offender_one_third",
        ),
        # same facts, first-time flag flips the fraction and the date
        (
            6,
            True,
            D(2024, 1, 1),
            D(2026, 6, 1),
            Status.ELIGIBLE_NOW,
            D(2026, 1, 1),
            "1/3",
            "R6_first_offender_one_third",
        ),
        (
            6,
            False,
            D(2024, 1, 1),
            D(2026, 6, 1),
            Status.ELIGIBLE_ON_DATE,
            D(2027, 1, 1),
            "1/2",
            "R5_general_one_half",
        ),
        # fractional-year maxima
        (
            1.5,
            False,
            D(2024, 1, 1),
            D(2024, 10, 1),
            Status.ELIGIBLE_NOW,
            D(2024, 10, 1),
            "1/2",
            "R5_general_one_half",
        ),
        (
            0.5,
            True,
            D(2024, 1, 1),
            D(2024, 3, 1),
            Status.ELIGIBLE_NOW,
            D(2024, 3, 1),
            "1/3",
            "R6_first_offender_one_third",
        ),
    ],
)
def test_fraction_and_status_table(
    max_years, first, custody, ref, status, eligible_from, fraction, reason
):
    v = run(rec([off(max_years)], custody=custody, ref=ref, first=first))
    assert v.status is status
    assert v.eligible_from == eligible_from
    assert v.fraction == fraction
    assert reason in v.reasons
    assert v.governing_max_years == max_years
    assert v.threshold_days == (eligible_from - custody).days
    assert v.days_in_custody == (ref - custody).days
    assert (v.status is Status.ELIGIBLE_NOW) == (v.days_in_custody >= v.threshold_days)
    assert v.reasons[-1] == (
        "R7_eligible_now" if status is Status.ELIGIBLE_NOW else "R8_eligible_on_date"
    )


# --------------------------------------------------------------------------- 479(1): death or life


@pytest.mark.parametrize(
    "offences",
    [
        [off(None, True, section="302")],
        [off(7, False, section="379"), off(None, True, section="302")],
    ],
)
def test_life_or_death_excluded(offences):
    v = run(rec(offences))
    assert v.status is Status.EXCLUDED_LIFE_OR_DEATH
    assert v.reasons == ["R2_life_or_death"]
    assert v.eligible_from is None and v.missing_facts == []


@pytest.mark.parametrize(
    "offences, review",
    [
        ([off(10, True, section="467")], True),  # life, or up to 10 years
        ([off(7, False, section="420"), off(10, True, section="409")], True),
        ([off(10, True, section="307"), off(None, True, section="302")], False),  # 302 has no term
        ([off(0, True, section="302")], False),
    ],
)
def test_life_term_alternative_is_flagged_for_review_without_changing_the_status(offences, review):
    v = run(rec(offences))
    assert v.status is Status.EXCLUDED_LIFE_OR_DEATH
    expected = ["R2_life_or_death"] + (["R2b_life_term_alternative_review"] if review else [])
    assert v.reasons == expected
    assert v.eligible_from is None and v.missing_facts == []


def test_life_or_death_definite_even_if_every_other_fact_missing():
    r = CaseRecord(
        offences=[off(None, True)],
        reference_date=D(2026, 1, 1),
    )
    assert Section479Engine().evaluate(r).status is Status.EXCLUDED_LIFE_OR_DEATH


def test_life_or_death_beats_other_pending_cases():
    v = run(rec([off(None, True)], pending=True))
    assert v.status is Status.EXCLUDED_LIFE_OR_DEATH


def test_life_offence_among_unknown_offence_still_excluded():
    v = run(rec([Offence(code=Code.BNS, section="a"), off(None, True)], custody=None))
    assert v.status is Status.EXCLUDED_LIFE_OR_DEATH


# --------------------------------------------------------------------------- 479(2): multiple cases


def test_other_pending_cases_true_excludes():
    v = run(rec(pending=True))
    assert v.status is Status.EXCLUDED_MULTIPLE_CASES
    assert v.reasons == ["R3_multiple_cases"]


def test_multiple_cases_definite_even_if_dates_and_first_offender_missing():
    v = run(rec(custody=None, first=None, pending=True))
    assert v.status is Status.EXCLUDED_MULTIPLE_CASES


def test_multiple_cases_definite_even_if_max_years_missing():
    v = run(rec([off(None, False)], pending=True))
    assert v.status is Status.EXCLUDED_MULTIPLE_CASES


def test_multiple_cases_not_decided_while_life_status_unknown():
    """A hidden life offence could change the label, so the engine abstains."""
    v = run(rec([Offence(code=Code.BNS, section="a", max_years=3)], pending=True))
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.MAX_YEARS]


def test_multiple_cases_not_decided_without_offences():
    v = run(rec([], pending=True))
    assert v.status is Status.INSUFFICIENT_INFO
    assert MissingFact.OFFENCES in v.missing_facts


TWO = [off(3, section="303(2)"), off(5, section="317(2)")]


def test_more_than_one_offence_switch_off_does_not_exclude():
    v = run(rec(TWO))
    assert v.status is Status.ELIGIBLE_NOW
    assert v.governing_max_years == 5


def test_more_than_one_offence_switch_on_excludes():
    v = run(rec(TWO), more_than_one_offence_in_case_excludes=True)
    assert v.status is Status.EXCLUDED_MULTIPLE_CASES
    assert v.reasons == ["R3b_multiple_offences_switch"]


def test_more_than_one_offence_switch_on_single_offence_not_excluded():
    v = run(rec(), more_than_one_offence_in_case_excludes=True)
    assert v.status is Status.ELIGIBLE_NOW


def test_switch_on_decides_without_other_pending_cases_fact():
    v = run(rec(TWO, pending=None, custody=None), more_than_one_offence_in_case_excludes=True)
    assert v.status is Status.EXCLUDED_MULTIPLE_CASES


def test_switch_on_but_life_unknown_abstains_and_does_not_ask_for_pending():
    v = run(
        rec([off(3), Offence(code=Code.BNS, section="b")], pending=None),
        more_than_one_offence_in_case_excludes=True,
    )
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.MAX_YEARS]


# --------------------------------------------------------------------------- missing facts


def test_no_offences_is_insufficient():
    v = run(rec([]))
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.OFFENCES]
    assert v.reasons == ["R1_missing_facts"]


def test_missing_custody_start():
    v = run(rec(custody=None))
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.CUSTODY_START]


@pytest.mark.parametrize(
    "offence",
    [
        Offence(code=Code.BNS, section="a", life_or_death=False),  # max_years unknown
        Offence(code=Code.BNS, section="a", max_years=3),  # life flag unknown
        Offence(code=Code.BNS, section="a"),  # both unknown
    ],
)
def test_missing_max_years_or_life_flag(offence):
    v = run(rec([offence]))
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.MAX_YEARS]


def test_one_unknown_offence_among_known_blocks_a_date():
    v = run(rec([off(3), Offence(code=Code.BNS, section="b", life_or_death=False)]))
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.MAX_YEARS]


def test_other_pending_cases_unknown():
    v = run(rec(pending=None))
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.OTHER_PENDING_CASES]


def test_first_time_offender_unknown_default_policy_abstains():
    v = run(rec(first=None))
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.FIRST_TIME_OFFENDER]


def test_all_facts_missing_lists_everything_in_schema_order():
    r = CaseRecord(reference_date=D(2026, 1, 1))
    v = Section479Engine().evaluate(r)
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [
        MissingFact.OFFENCES,
        MissingFact.CUSTODY_START,
        MissingFact.FIRST_TIME_OFFENDER,
        MissingFact.OTHER_PENDING_CASES,
    ]


def test_several_missing_facts_listed_together():
    v = run(rec([Offence(code=Code.BNS, section="a")], custody=None, first=None, pending=None))
    assert v.missing_facts == [
        MissingFact.MAX_YEARS,
        MissingFact.CUSTODY_START,
        MissingFact.FIRST_TIME_OFFENDER,
        MissingFact.OTHER_PENDING_CASES,
    ]


# --------------------------------------------------------------------------- switch: first offender


def test_first_offender_unknown_assume_not_first():
    v = run(rec(first=None), first_offender_unknown_policy="assume_not_first")
    assert v.fraction == "1/2"
    assert v.eligible_from == D(2025, 9, 14)
    assert "R6b_first_offender_unknown_assumed_not_first" in v.reasons
    assert "R5_general_one_half" not in v.reasons


def test_first_offender_unknown_assume_first():
    v = run(rec(first=None), first_offender_unknown_policy="assume_first")
    assert v.fraction == "1/3"
    assert v.eligible_from == D(2025, 3, 14)
    assert "R6c_first_offender_unknown_assumed_first" in v.reasons
    assert "R6_first_offender_one_third" not in v.reasons


def test_stated_first_offender_ignores_unknown_policy():
    v = run(rec(first=False), first_offender_unknown_policy="assume_first")
    assert v.fraction == "1/2"


# --------------------------------------------------------------------------- switch: multi offence


def test_multi_offence_policy_max_vs_min():
    offences = [off(3, section="a"), off(7, section="b")]
    mx = run(rec(offences, first=False, custody=D(2024, 1, 1)))
    mn = run(
        rec(offences, first=False, custody=D(2024, 1, 1)), multi_offence_policy="min_of_offences"
    )
    assert mx.governing_max_years == 7 and mx.eligible_from == D(2027, 7, 1)
    assert mn.governing_max_years == 3 and mn.eligible_from == D(2025, 7, 1)
    assert "R4_governing_max_of_offences" in mx.reasons
    assert "R4_governing_min_of_offences" in mn.reasons


# --------------------------------------------------------------------------- switch: day count


def test_day_count_switch_changes_date_across_a_leap_day():
    r = rec([off(10)], custody=D(2024, 3, 14), first=False, ref=D(2030, 1, 1))
    cal = run(r)
    d365 = run(r, day_count="days365")
    assert cal.eligible_from == D(2029, 3, 14)
    assert d365.eligible_from == D(2029, 3, 13)  # 1825 days, one leap day (29 Feb 2028) inside
    assert d365.threshold_days == 1825
    assert cal.threshold_days == 1826


# --------------------------------------------------------------------------- switch: IPC era


IPC = [off(3, code="IPC", section="379")]


def test_ipc_era_switch_on_evaluates_ipc_cases():
    v = run(rec(IPC, fir=D(2023, 5, 1)))
    assert v.status is Status.ELIGIBLE_NOW


@pytest.mark.parametrize(
    ("offences", "fir", "out_of_scope"),
    [
        (IPC, D(2023, 5, 1), True),  # registered before 1 Jul 2024
        (IPC, D(2024, 6, 30), True),  # last IPC-era day
        ([off(3)], D(2024, 6, 30), True),  # fir_date wins over a BNS code
        ([off(3)], D(2024, 7, 1), False),  # first BNSS day
        (IPC, D(2024, 7, 1), False),  # fir_date wins over an IPC code
        (IPC, None, True),  # no fir_date: IPC code implies IPC era
        ([off(3)], None, False),  # no fir_date: BNS code is BNSS era
    ],
)
def test_ipc_era_switch_off(offences, fir, out_of_scope):
    v = run(rec(offences, fir=fir), ipc_era_applies=False)
    if out_of_scope:
        assert v.status is Status.INSUFFICIENT_INFO
        assert v.missing_facts == []
        assert v.reasons == ["R0_pre_bnss_out_of_scope"]
    else:
        assert v.status is Status.ELIGIBLE_NOW


def test_ipc_era_out_of_scope_beats_life_exclusion():
    v = run(
        rec([off(None, True, code="IPC", section="302")], fir=D(2020, 1, 1)), ipc_era_applies=False
    )
    assert v.reasons == ["R0_pre_bnss_out_of_scope"]


# --------------------------------------------------------------------------- offence table lookup


def test_lookup_fills_unknown_fields_and_is_recorded():
    seen = []

    def lookup(o: Offence):
        seen.append(o.section)
        return 3.0, False

    bare = Offence(code=Code.BNS, section="303(2)")
    v = run(rec([bare]), lookup)
    assert v.status is Status.ELIGIBLE_NOW
    assert v.governing_max_years == 3
    assert v.reasons[0] == "R0b_offence_table_lookup_used"
    assert seen == ["303(2)"]


def test_lookup_never_overrides_stated_values_and_is_skipped_when_complete():
    calls = []

    def lookup(o):
        calls.append(o)
        return 99.0, True

    v = run(rec([off(3, False)]), lookup)
    assert calls == []
    assert v.governing_max_years == 3 and v.status is Status.ELIGIBLE_NOW

    # stated max_years stays, only the unknown life flag is filled from the lookup
    partial = Offence(code=Code.BNS, section="a", max_years=3)
    v2 = run(rec([partial]), lambda o: (99.0, False))
    assert v2.governing_max_years == 3 and v2.status is Status.ELIGIBLE_NOW

    # stated life flag stays, only the unknown max_years is filled
    partial2 = Offence(code=Code.BNS, section="a", life_or_death=False)
    v3 = run(rec([partial2]), lambda o: (4.0, True))
    assert v3.governing_max_years == 4 and v3.status is Status.ELIGIBLE_NOW


def test_lookup_can_supply_life_flag():
    v = run(rec([Offence(code=Code.BNS, section="103")]), lambda o: (None, True))
    assert v.status is Status.EXCLUDED_LIFE_OR_DEATH


def test_lookup_that_knows_nothing_leaves_fact_missing():
    v = run(rec([Offence(code=Code.BNS, section="zzz")]), lambda o: (None, None))
    assert v.status is Status.INSUFFICIENT_INFO
    assert v.missing_facts == [MissingFact.MAX_YEARS]
    assert "R0b_offence_table_lookup_used" not in v.reasons


# --------------------------------------------------------------------------- invalid input


def test_custody_after_reference_raises():
    with pytest.raises(ValueError, match="after reference_date"):
        Section479Engine().evaluate(rec(custody=D(2026, 12, 11)))


# --------------------------------------------------------------------------- contract


def test_verdict_roundtrips_through_schema():
    for r in (rec(), rec(pending=True), rec(custody=None), rec([off(None, True)])):
        v = Section479Engine().evaluate(r)
        assert Verdict.model_validate(v.model_dump()) == v
        assert Verdict.model_validate_json(v.model_dump_json()) == v


# --------------------------------------------------------------------------- config loader


def test_packaged_yaml_equals_model_defaults():
    assert load_config() == Config479()


def test_load_config_overrides_and_custom_file(tmp_path: Path):
    assert load_config(day_count="days365").day_count == "days365"
    f = tmp_path / "c.yaml"
    f.write_text(
        "ipc_era_applies: false\nmulti_offence_policy: min_of_offences\n", encoding="utf-8"
    )
    cfg = load_config(f)
    assert cfg.ipc_era_applies is False and cfg.multi_offence_policy == "min_of_offences"
    assert load_config(f, ipc_era_applies=True).ipc_era_applies is True


def test_load_config_empty_file_gives_defaults(tmp_path: Path):
    f = tmp_path / "empty.yaml"
    f.write_text("# only a comment\n", encoding="utf-8")
    assert load_config(f) == Config479()


def test_load_config_rejects_bad_files(tmp_path: Path):
    f = tmp_path / "list.yaml"
    f.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(f)
    g = tmp_path / "bad.yaml"
    g.write_text("day_count: lunar\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(g)
    h = tmp_path / "unknown.yaml"
    h.write_text("surprise: true\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(h)


def test_default_config_file_exists_and_cites_sources():
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    assert "406/2013" in text and "B1" in text
