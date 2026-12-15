"""Product-path parse: charges under a law outside BNS and IPC are set aside, not fatal.

The strict parser (used by every benchmark number) must stay strict."""

from __future__ import annotations

import json

from rihai.demo import logic
from rihai.eval.parse import SCHEMA, parse_model_output, parse_model_output_lenient
from rihai.eval.pipeline import default_engine, table_authoritative
from rihai.rules import bnss479 as rules
from rihai.schema import Status

THEFT = {"code": "BNS", "section": "303(2)", "max_years": 3, "life_or_death": False}
LIFE = {"code": "IPC", "section": "467", "max_years": 10, "life_or_death": True}
STATE_LAW = {"code": "UP", "section": "6", "max_years": None, "life_or_death": None}


def raw_output(offences, **extra):
    body = {
        "offences": offences,
        "custody_start": "2025-01-10",
        "reference_date": "2026-12-10",
        "first_time_offender": True,
        "other_pending_cases": False,
        "missing_facts": [],
        "status": "INSUFFICIENT_INFO",
        "eligible_from": None,
    }
    body.update(extra)
    return json.dumps(body)


def product_verdict(raw):
    output, error, aside = parse_model_output_lenient(raw)
    assert error is None and output is not None
    verdict = default_engine().evaluate(table_authoritative(output).to_record())
    return rules.apply_other_law_charges(verdict, aside), aside


def test_valid_output_is_unchanged():
    raw = raw_output([THEFT])
    strict, strict_error = parse_model_output(raw)
    output, error, aside = parse_model_output_lenient(raw)
    assert error is None and strict_error is None
    assert output == strict
    assert aside == []


def test_unknown_code_plus_life_offence_stays_excluded_with_review_reason():
    verdict, aside = product_verdict(raw_output([LIFE, STATE_LAW]))
    assert aside == [STATE_LAW]
    assert verdict.status == Status.EXCLUDED_LIFE_OR_DEATH
    assert rules.R2_LIFE in verdict.reasons
    assert verdict.reasons[-1] == rules.R_OTHER_LAW


def test_unknown_code_with_short_offences_is_insufficient_info():
    raw = raw_output([THEFT, STATE_LAW])
    plain = default_engine().evaluate(parse_model_output(raw_output([THEFT]))[0].to_record())
    assert plain.status in (Status.ELIGIBLE_NOW, Status.ELIGIBLE_ON_DATE)
    verdict, aside = product_verdict(raw)
    assert aside == [STATE_LAW]
    assert verdict.status == Status.INSUFFICIENT_INFO
    assert verdict.reasons[-1] == rules.R_OTHER_LAW
    assert verdict.eligible_from is None


def test_unknown_code_keeps_multiple_cases_exclusion():
    raw = raw_output([THEFT, STATE_LAW], other_pending_cases=True)
    verdict, _ = product_verdict(raw)
    assert verdict.status == Status.EXCLUDED_MULTIPLE_CASES
    assert rules.R_OTHER_LAW in verdict.reasons


def test_no_set_aside_leaves_verdict_alone():
    output, _ = parse_model_output(raw_output([THEFT]))
    verdict = default_engine().evaluate(output.to_record())
    assert rules.apply_other_law_charges(verdict, []) is verdict


def test_unrelated_schema_error_still_fails():
    bad = raw_output([THEFT, STATE_LAW], surprise_field=1)
    assert parse_model_output_lenient(bad) == (None, SCHEMA, [])
    bad_date = raw_output([THEFT, STATE_LAW], reference_date="not a date")
    assert parse_model_output_lenient(bad_date) == (None, SCHEMA, [])
    # a bad code is not the only problem: the kept offence is also invalid
    broken = raw_output([{"code": "BNS", "section": "", "max_years": 3}, STATE_LAW])
    assert parse_model_output_lenient(broken) == (None, SCHEMA, [])
    # a known code with a bad field is never set aside
    assert parse_model_output_lenient(raw_output([{**THEFT, "max_years": -1}]))[1] == SCHEMA


def test_other_errors_pass_through_without_set_aside():
    assert parse_model_output_lenient(None) == (None, "empty", [])
    assert parse_model_output_lenient("no json here") == (None, "no_json", [])
    assert parse_model_output_lenient('{"offences": [')[1:] == ("json_decode", [])


def test_strict_parse_still_rejects_unknown_code():
    output, error = parse_model_output(raw_output([LIFE, STATE_LAW]))
    assert output is None and error == SCHEMA


def test_check_note_uses_the_lenient_path_and_explains_it():
    result = logic.check_note("a note", lambda _prompt: raw_output([LIFE, STATE_LAW]))
    assert result.ok and result.status == Status.EXCLUDED_LIFE_OR_DEATH
    text = " ".join(result.reasons)
    assert "(shown as written: UP 6)" in text
    assert "a lawyer should check it by hand" in text
    short = logic.check_note("a note", lambda _prompt: raw_output([THEFT, STATE_LAW]))
    assert short.ok and short.status == Status.INSUFFICIENT_INFO
    assert any("outside BNS and IPC" in r for r in short.reasons)


def test_space_model_tab_uses_the_lenient_path():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "space" / "app.py"
    spec = importlib.util.spec_from_file_location("space_app_lenient", path)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    text = app.interpret_model_text(raw_output([LIFE, STATE_LAW]))
    assert "Not covered: life or death offence" in text
    assert "(shown as written: UP 6)" in text
    short = app.interpret_model_text(raw_output([THEFT, STATE_LAW]))
    assert "Not enough information" in short
