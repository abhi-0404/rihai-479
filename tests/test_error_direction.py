"""The error-direction split (scripts/error_direction.py) on the saved per-note scores."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "error_direction", ROOT / "scripts" / "error_direction.py"
)
ed = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ed)


def test_direction_counts_on_synthetic_rows():
    rows = [
        {"gold_status": "ELIGIBLE_NOW", "p_status": "ELIGIBLE_NOW", "p_correct": True},
        {"gold_status": "ELIGIBLE_ON_DATE", "p_status": "ELIGIBLE_NOW", "p_correct": False},
        {"gold_status": "ELIGIBLE_NOW", "p_status": "INSUFFICIENT_INFO", "p_correct": False},
        {
            "gold_status": "EXCLUDED_MULTIPLE_CASES",
            "p_status": "ELIGIBLE_ON_DATE",
            "p_correct": False,
        },
    ]
    c = ed.direction_counts(rows)
    assert (c["notes"], c["wrong"], c["wrongly_eligible_now"]) == (4, 3, 1)
    assert (c["missed_eligible_now"], c["excluded_shown_eligible"]) == (1, 1)
    assert c["missed_by_insufficient_info"] == 1


def test_core_run1_counts_match_the_published_numbers():
    c = ed.counts_for("qwen3.5-4b__v2inv", "core")
    if c is None:
        pytest.skip("runs/eval/qwen3.5-4b__v2inv/zero_shot/core not present")
    got = (
        c["wrong"],
        c["wrongly_eligible_now"],
        c["missed_eligible_now"],
        c["excluded_shown_eligible"],
    )
    assert got == (8, 1, 3, 0)
