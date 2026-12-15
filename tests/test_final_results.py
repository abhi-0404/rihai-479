"""scripts/final_results.py: one source of truth for the final numbers.

Checks against the real score files (skipped if the prediction files are not on disk), plus small
synthetic checks of the null handling, the subset logic and the mistake kinds.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "final_results.py"
spec = importlib.util.spec_from_file_location("final_results", SCRIPT)
fr = importlib.util.module_from_spec(spec)
sys.modules["final_results"] = fr
spec.loader.exec_module(fr)

BENCH = ROOT / "runs" / "tmp_bench"
needs_runs = pytest.mark.skipif(
    not (fr.pred_path("v2inv_run1", "messy3").exists() and (BENCH / "messy3.jsonl").exists()),
    reason="prediction files not on disk",
)


# --------------------------------------------------------------------------- real numbers


@needs_runs
def test_messy3_right_decision_reproduces_verified_numbers():
    got = {arm: fr.measure_cell(arm, "messy3") for arm in ["untrained", *fr.RUNS]}
    assert round(got["v2inv_run1"]["right_decision"], 3) == 0.807
    assert round(got["v2inv_run2"]["right_decision"], 3) == 0.825
    assert round(got["v2inv_run3"]["right_decision"], 3) == 0.807
    assert round(got["untrained"]["right_decision"], 3) == 0.667
    assert all(c["n"] == 114 for c in got.values())


@needs_runs
def test_messy2_right_decision_reproduces_verified_numbers():
    got = [fr.measure_cell(run, "messy2")["right_decision"] for run in fr.RUNS]
    assert [round(v, 3) for v in got] == [0.933, 0.946, 0.938]


@needs_runs
def test_written_json_matches_in_memory_scoring():
    path = fr.OUT_JSON
    if not path.exists():
        pytest.skip("run scripts/final_results.py first")
    res = json.loads(path.read_text(encoding="utf-8"))
    for run, want in zip(fr.RUNS, [0.807, 0.825, 0.807], strict=True):
        assert round(res["cells"][run]["messy3"]["right_decision"], 3) == want
    assert round(res["cells"]["untrained"]["messy3"]["right_decision"], 3) == 0.667
    rep = res["final_model_runs"]["messy3"]
    assert rep["n_runs"] == 3
    assert round(rep["min"], 3) == 0.807 and round(rep["max"], 3) == 0.825


# --------------------------------------------------------------------------- missing files


def test_missing_predictions_become_null(tmp_path):
    assert fr.measure_cell("v2inv_run1", "messy3", eval_dir=tmp_path) is None
    scored, reason = fr.score_cell("untrained", "core", eval_dir=tmp_path)
    assert scored is None and reason == "no predictions file"


@needs_runs
def test_incomplete_predictions_are_not_scored(tmp_path):
    src = fr.pred_path("v2inv_run1", "messy3")
    dst = fr.pred_path("v2inv_run1", "messy3", eval_dir=tmp_path)
    dst.parent.mkdir(parents=True)
    lines = src.read_text(encoding="utf-8").splitlines()[:50]
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    scored, reason = fr.score_cell("v2inv_run1", "messy3", eval_dir=tmp_path)
    assert scored is None and "predictions missing" in reason


# --------------------------------------------------------------------------- subsets


def test_trackb_overlap_is_computed_not_hardcoded():
    if not (BENCH / "trackb.jsonl").exists() or not fr.TRAIN_V2INV.exists():
        pytest.skip("files not on disk")
    info = fr.trackb_overlap(fr.load_bench("trackb"), fr.read_jsonl(fr.TRAIN_V2INV))
    assert info["n_items"] == 200
    assert info["n_shared_sections"] == 13
    assert info["training_section_mentions"] == 646
    assert info["n_affected"] == 37
    assert info["n_clean"] == 163
    assert not set(info["affected_ids"]) & set(info["clean_ids"])


def test_marathi_overlap_flags_the_stock_sentence_notes():
    if not (BENCH / "marathi.jsonl").exists() or not fr.TRAIN_V2_MR.exists():
        pytest.skip("files not on disk")
    info = fr.marathi_overlap(fr.load_bench("marathi"), fr.read_jsonl(fr.TRAIN_V2_MR))
    assert info["n_tagged"] == 23
    assert info["n_untagged"] == 177


def test_counterfactual_groups_have_five_name_variants():
    if not (BENCH / "counterfactual.jsonl").exists():
        pytest.skip("files not on disk")
    from collections import Counter

    sizes = Counter(r["group_id"] for r in fr.load_bench("counterfactual"))
    assert set(sizes.values()) == {5}


@needs_runs
def test_paired_row_matches_compare_predictions_on_a_subset_of_everything():
    a = fr.score_cell("v2inv_run1", "messy3")[0]
    b = fr.score_cell("untrained", "messy3")[0]
    whole = fr.paired_row(a, b, None)
    from_items = fr.paired_row(a, b, {it["id"] for it in a.items})
    assert whole["diff"] == pytest.approx(from_items["diff"])
    assert whole["ci_low"] == pytest.approx(from_items["ci_low"])
    assert whole["mcnemar"]["p_value"] == pytest.approx(from_items["mcnemar"]["p_value"])
    assert whole["diff"] == pytest.approx(0.807017 - 0.666667, abs=1e-5)


# --------------------------------------------------------------------------- mistake kinds


def _output(**over):
    from rihai.schema import ModelOutput

    base = {
        "offences": [{"code": "BNS", "section": "329(4)", "max_years": 1, "life_or_death": False}],
        "custody_start": "2026-03-14",
        "reference_date": "2027-01-01",
        "first_time_offender": True,
        "other_pending_cases": False,
        "missing_facts": [],
        "status": "ELIGIBLE_NOW",
        "eligible_from": "2026-09-14",
    }
    base.update(over)
    return ModelOutput.model_validate(base)


def _item(gold_status="ELIGIBLE_NOW", p_status="ELIGIBLE_NOW"):
    return {"gold_status": gold_status, "p_status": p_status, "p_correct": gold_status == p_status}


def test_error_kinds_right_decision_has_none():
    assert fr.error_kinds(_output(), _output(), _item()) == []


def test_error_kinds_invalid_output():
    assert fr.error_kinds(_output(), None, _item(p_status=None)) == ["invalid_output"]


def test_error_kinds_false_insufficient_from_missing_date():
    out = _output(custody_start=None, status="INSUFFICIENT_INFO", eligible_from=None)
    kinds = fr.error_kinds(_output(), out, _item(p_status="INSUFFICIENT_INFO"))
    assert "false_insufficient" in kinds and "date_not_found" in kinds
    assert fr.primary_kind(kinds) == "date_not_found"


def test_error_kinds_wrong_date_section_and_flag():
    out = _output(
        custody_start="2026-05-01",
        first_time_offender=False,
        offences=[{"code": "BNS", "section": "105", "max_years": 10, "life_or_death": False}],
    )
    kinds = fr.error_kinds(_output(), out, _item(p_status="ELIGIBLE_ON_DATE"))
    assert {"wrong_date_role", "wrong_section", "first_offender_flag_wrong"} <= set(kinds)
    assert fr.primary_kind(kinds) == "wrong_section"


def test_error_kinds_wrong_today_date_is_its_own_kind():
    out = _output(reference_date="2027-02-01")
    kinds = fr.error_kinds(_output(), out, _item(p_status="ELIGIBLE_ON_DATE"))
    assert kinds == ["wrong_today_date"]


# --------------------------------------------------------------------------- text output


def test_clean_dashes_removes_en_and_em_dash():
    text = fr.clean_dashes("a " + chr(0x2013) + " b " + chr(0x2014) + " c")
    assert text.count(chr(0x2013)) + text.count(chr(0x2014)) == 0


def test_pct_and_null_wording():
    assert fr.pct(0.80701754) == "80.7%"
    assert fr.pct(None) == "not run"
    assert fr.pct(None, "n/a") == "n/a"


@needs_runs
def test_outputs_have_no_long_dashes():
    for path in (fr.OUT_JSON, fr.OUT_TABLES, fr.OUT_ERRORS):
        if not path.exists():
            pytest.skip("run scripts/final_results.py first")
        text = path.read_text(encoding="utf-8")
        assert text.count(chr(0x2013)) + text.count(chr(0x2014)) == 0, path
