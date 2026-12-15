"""rihai.eval.parse: robust JSON extraction and validation."""

from __future__ import annotations

import json

import pytest

from rihai.eval import parse
from rihai.schema import Status

GOOD = {
    "offences": [{"code": "BNS", "section": "303(2)", "max_years": 3, "life_or_death": False}],
    "custody_start": "2024-03-14",
    "reference_date": "2026-12-10",
    "first_time_offender": True,
    "other_pending_cases": False,
    "missing_facts": [],
    "status": "ELIGIBLE_NOW",
    "eligible_from": "2025-03-14",
}
GOOD_JSON = json.dumps(GOOD)


def test_plain_json():
    out, err = parse.parse_model_output(GOOD_JSON)
    assert err is None and out is not None
    assert out.status == Status.ELIGIBLE_NOW
    assert out.offences[0].section == "303(2)"


@pytest.mark.parametrize(
    "raw",
    [
        f"<think>\nLet me think. {{not json}}\n</think>\n\n{GOOD_JSON}",
        f"<think></think>{GOOD_JSON}",
        f"<THINK>x</THINK>{GOOD_JSON}",
        f"reasoning that never opened a tag\n</think>\n{GOOD_JSON}",
        f"<think>a</think> mid <think>b</think>{GOOD_JSON}",
    ],
)
def test_think_blocks_are_stripped(raw):
    out, err = parse.parse_model_output(raw)
    assert err is None and out is not None


def test_think_block_with_json_inside_is_ignored():
    wrong = json.dumps({**GOOD, "status": "INSUFFICIENT_INFO"})
    out, _ = parse.parse_model_output(f"<think>{wrong}</think>{GOOD_JSON}")
    assert out is not None and out.status == Status.ELIGIBLE_NOW


def test_unclosed_think_is_empty():
    out, err = parse.parse_model_output("<think>\nstill thinking when the tokens ran out")
    assert out is None and err == parse.EMPTY


@pytest.mark.parametrize(
    "raw",
    [
        f"```json\n{GOOD_JSON}\n```",
        f"```\n{GOOD_JSON}\n```",
        f"Here is the answer:\n```json\n{GOOD_JSON}\n```\nHope that helps.",
        f"Sure. {GOOD_JSON} Done.",
        f"\n\n   {GOOD_JSON}   \n",
    ],
)
def test_fences_and_prose(raw):
    out, err = parse.parse_model_output(raw)
    assert err is None and out is not None


def test_first_complete_object_wins():
    other = json.dumps({**GOOD, "status": "INSUFFICIENT_INFO"})
    out, _ = parse.parse_model_output(f"{GOOD_JSON}\n{other}")
    assert out is not None and out.status == Status.ELIGIBLE_NOW


def test_braces_inside_strings_do_not_confuse():
    tricky = {**GOOD, "offences": [{**GOOD["offences"][0], "section": "303(2) {x}"}]}
    out, err = parse.parse_model_output(json.dumps(tricky))
    assert err is None and out is not None and out.offences[0].section == "303(2) {x}"


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        (None, parse.EMPTY),
        ("", parse.EMPTY),
        ("   \n ", parse.EMPTY),
        ("<think>x</think>", parse.EMPTY),
        ("I cannot determine this.", parse.NO_JSON),
        (GOOD_JSON[:60], parse.JSON_DECODE),
        (GOOD_JSON[:-1], parse.JSON_DECODE),
        ('{"status": "ELIGIBLE_NOW",}', parse.JSON_DECODE),
        ("{}", parse.SCHEMA),
        (json.dumps({**GOOD, "status": "MAYBE"}), parse.SCHEMA),
        (json.dumps({**GOOD, "extra_field": 1}), parse.SCHEMA),
        (json.dumps({k: v for k, v in GOOD.items() if k != "status"}), parse.SCHEMA),
        (json.dumps({**GOOD, "custody_start": "14th March"}), parse.SCHEMA),
    ],
)
def test_invalid_kinds(raw, kind):
    out, err = parse.parse_model_output(raw)
    assert out is None and err == kind
