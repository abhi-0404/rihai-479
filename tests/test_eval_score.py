"""rihai.eval.score and rihai.eval.pipeline: protocols E, R, P with known answers."""

from __future__ import annotations

import copy
import json

import pytest

from rihai.eval import score
from rihai.eval.pipeline import ENGINE_ERROR, run_pipeline
from rihai.schema import ModelOutput
from tests.eval_fixtures import bench_rows, gold_preds, pick, with_completion


@pytest.fixture(scope="module")
def rows():
    return bench_rows(150, 11)


# --------------------------------------------------------------------------- gold echo


def test_gold_echo_scores_100_percent_everywhere(rows):
    summary, items = score.score_rows(rows, gold_preds(rows))
    assert summary["n"] == len(rows) == 150
    assert summary["json_validity_rate"] == 1.0
    assert summary["parse_errors"] == {} and summary["pipeline_errors"] == {}
    assert summary["E"]["micro_f1"] == 1.0 and summary["E"]["exact_match"] == 1.0
    assert summary["E"]["missing_facts_exact"] == 1.0
    for proto in ("R", "P"):
        m = summary[proto]
        assert m["status_accuracy"] == 1.0
        assert m["macro_f1"] == 1.0
        assert m["eligible_from_exact"] == 1.0 and m["eligible_from_exact_all"] == 1.0
        assert m["eligible_now_recall"] == 1.0
        assert m["insufficient_info_precision"] == 1.0 and m["insufficient_info_recall"] == 1.0
        assert m["invalid_rate"] == 0.0
    assert summary["R"]["max_years_accuracy"] == 1.0
    assert summary["hallucinated_section_rate"] == 0.0
    assert summary["model_engine_agreement"]["status"] == 1.0
    assert summary["model_engine_agreement"]["status_and_eligible_from"] == 1.0
    assert all(v in (0.0, None) for v in summary["script_gap_hi_latn_minus_hi"].values())
    assert summary["missing_predictions"] == 0
    assert all(it["e_exact"] and it["r_correct"] and it["p_correct"] for it in items)


def test_all_five_classes_are_present_in_the_echo_fixture(rows):
    summary, _ = score.score_rows(rows, gold_preds(rows))
    assert set(summary["R"]["per_class"]) == set(score.STATUSES)


def test_gold_missing_facts_come_from_the_engine_verdict(rows):
    for row in rows:
        gold = score.gold_from_row(row)
        assert [str(m) for m in gold.missing_facts] == row["verdict"]["missing_facts"]
        assert str(gold.status) == row["verdict"]["status"]


def test_gold_from_completion_only_with_empty_missing_facts():
    """A gold INSUFFICIENT_INFO with no missing facts (out-of-scope case) is valid gold."""
    completion = {
        "offences": [],
        "custody_start": None,
        "reference_date": "2026-12-10",
        "first_time_offender": None,
        "other_pending_cases": None,
        "missing_facts": [],
        "status": "INSUFFICIENT_INFO",
        "eligible_from": None,
    }
    row = {"id": "x", "text": "nothing here", "completion": json.dumps(completion)}
    item = score.score_item(row, json.dumps(completion))
    assert item["gold_status"] == "INSUFFICIENT_INFO"
    assert item["e_exact"] and item["missing_facts_exact"] and item["r_correct"]
    # predicted missing_facts that the gold does not list is an E error, status stays right
    wrong = {**completion, "missing_facts": ["custody_start"]}
    item = score.score_item(row, json.dumps(wrong))
    assert not item["e_exact"] and not item["missing_facts_exact"] and item["r_correct"]


# --------------------------------------------------------------------------- hand-built E


def test_fact_f1_known_values(rows):
    row = pick(rows, "ELIGIBLE_NOW")
    assert len(score.fact_tuples(score.gold_from_row(row))) == 4  # 1 offence + 3 scalar facts
    flipped = not json.loads(row["completion"])["first_time_offender"]
    item = score.score_item(row, with_completion(row, first_time_offender=flipped))
    assert (item["e_tp"], item["e_fp"], item["e_fn"]) == (3, 1, 1)
    assert not item["e_exact"]
    summary = score.aggregate([item, score.score_item(row, row["completion"])])
    # micro: tp 3+4, fp 1+0, fn 1+0  ->  P = R = 7/8
    assert summary["E"]["micro_precision"] == pytest.approx(7 / 8)
    assert summary["E"]["micro_recall"] == pytest.approx(7 / 8)
    assert summary["E"]["micro_f1"] == pytest.approx(7 / 8)
    assert summary["E"]["exact_match"] == pytest.approx(0.5)


def test_section_formatting_is_normalised(rows):
    row = pick(rows, "ELIGIBLE_NOW")
    data = json.loads(row["completion"])
    data["offences"][0]["section"] = data["offences"][0]["section"].upper().replace("(", " (")
    item = score.score_item(row, json.dumps(data))
    assert item["e_exact"]


def test_extra_offence_is_a_false_positive(rows):
    row = pick(rows, "ELIGIBLE_NOW")
    data = json.loads(row["completion"])
    extra = {"code": "BNS", "section": "999", "max_years": 1, "life_or_death": False}
    data["offences"].append(extra)
    item = score.score_item(row, json.dumps(data))
    assert (item["e_tp"], item["e_fp"], item["e_fn"]) == (4, 1, 0)


# --------------------------------------------------------------------------- hand-built R / P


def _item(gold, pred, gold_date=None, pred_date=None, prefix="r"):
    return {
        "gold_status": gold,
        "gold_eligible_from": gold_date,
        f"{prefix}_status": pred,
        f"{prefix}_correct": pred == gold,
        f"{prefix}_date_ok": pred is not None and pred_date == gold_date,
    }


def test_status_metrics_known_values():
    a, b = "ELIGIBLE_NOW", "EXCLUDED_MULTIPLE_CASES"
    items = [_item(a, a), _item(a, b), _item(b, b), _item(b, b)]
    m = score.status_metrics(items, "r")
    assert m["status_accuracy"] == 0.75
    # a: P=1 R=.5 F=2/3 ; b: P=2/3 R=1 F=.8 ; macro = (2/3 + .8) / 2
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert m["eligible_now_recall"] == 0.5
    assert m["insufficient_info_recall"] is None  # class absent from gold and predictions


def test_invalid_output_counts_as_a_miss_not_a_skip():
    a = "ELIGIBLE_NOW"
    items = [_item(a, a), _item(a, None)]
    m = score.status_metrics(items, "r")
    assert m["status_accuracy"] == 0.5
    assert m["eligible_now_recall"] == 0.5
    assert m["invalid_rate"] == 0.5
    assert m["confusion"][a] == {a: 1, "INVALID": 1}


def test_insufficient_info_precision_and_recall():
    i, a = "INSUFFICIENT_INFO", "ELIGIBLE_NOW"
    items = [_item(i, i), _item(i, a), _item(a, i), _item(a, i), _item(a, a)]
    m = score.status_metrics(items, "r")
    assert m["insufficient_info_precision"] == pytest.approx(1 / 3)
    assert m["insufficient_info_recall"] == pytest.approx(1 / 2)


def test_eligible_from_exact_only_over_gold_eligible_items():
    items = [
        _item("ELIGIBLE_NOW", "ELIGIBLE_NOW", "2025-01-01", "2025-01-01"),
        _item("ELIGIBLE_NOW", "ELIGIBLE_NOW", "2025-01-01", "2025-01-02"),
        _item("INSUFFICIENT_INFO", "INSUFFICIENT_INFO"),
    ]
    m = score.status_metrics(items, "r")
    assert m["eligible_from_exact"] == 0.5
    assert m["eligible_from_exact_all"] == pytest.approx(2 / 3)


def test_wrong_status_with_right_facts_is_wrong_in_r_only(rows):
    """Protocol P ignores the status the model wrote: right facts, wrong status = R miss, P hit."""
    row = pick(rows, "ELIGIBLE_ON_DATE")
    item = score.score_item(row, with_completion(row, status="ELIGIBLE_NOW", eligible_from=None))
    assert item["r_correct"] is False
    assert item["p_correct"] is True and item["p_date_ok"] is True
    assert item["agree_status"] is False


def test_model_engine_agreement_over_valid_outputs(rows):
    good = pick(rows, "ELIGIBLE_NOW")
    bad = pick(rows, "ELIGIBLE_ON_DATE")
    items = [
        score.score_item(good, good["completion"]),
        score.score_item(bad, with_completion(bad, status="ELIGIBLE_NOW")),
        score.score_item(bad, "not json"),
    ]
    agree = score.aggregate(items)["model_engine_agreement"]
    assert agree["n"] == 2 and agree["status"] == 0.5


# --------------------------------------------------------------------------- invalid handling


def test_invalid_json_is_scored_wrong_on_every_protocol(rows):
    summary, items = score.score_rows(rows, [{"id": r["id"], "raw": "{"} for r in rows])
    assert summary["json_validity_rate"] == 0.0
    assert summary["parse_errors"] == {"json_decode": len(rows)}
    assert summary["E"]["micro_f1"] == 0.0 and summary["E"]["exact_match"] == 0.0
    for proto in ("R", "P"):
        assert summary[proto]["status_accuracy"] == 0.0
        assert summary[proto]["invalid_rate"] == 1.0
    assert summary["model_engine_agreement"]["n"] == 0
    assert all(it["e_fn"] > 0 and it["e_tp"] == 0 for it in items)


def test_missing_prediction_is_invalid(rows):
    preds = gold_preds(rows)[:-3]
    summary, items = score.score_rows(rows, preds)
    assert summary["missing_predictions"] == 3
    assert summary["json_validity_rate"] == pytest.approx((len(rows) - 3) / len(rows))
    assert items[-1]["valid"] is False and items[-1]["parse_error"] == "empty"


def test_think_block_is_stripped_before_scoring(rows):
    preds = [{"id": r["id"], "raw": f"<think>\nhmm\n</think>\n\n{r['completion']}"} for r in rows]
    summary, _ = score.score_rows(rows, preds)
    assert summary["json_validity_rate"] == 1.0
    assert summary["R"]["status_accuracy"] == 1.0 and summary["E"]["exact_match"] == 1.0


def test_engine_value_error_is_scored_invalid_in_p_only(rows):
    row = pick(rows, "ELIGIBLE_NOW")
    raw = with_completion(row, custody_start="2099-01-01", reference_date="2026-12-10")
    out = ModelOutput.model_validate_json(raw)
    assert run_pipeline(out).error == ENGINE_ERROR  # ValueError caught, not raised
    item = score.score_item(row, raw, ground=False)  # grounding would null the invented date
    assert item["valid"] is True and item["pipeline_error"] == ENGINE_ERROR
    assert item["p_status"] is None and item["p_correct"] is False and item["p_date_ok"] is False
    assert item["r_status"] == "ELIGIBLE_NOW" and item["r_correct"] is True
    assert item["agree_status"] is None  # excluded from agreement, not counted as agreeing
    summary = score.aggregate([item])
    assert summary["pipeline_errors"] == {ENGINE_ERROR: 1}
    assert summary["P"]["status_accuracy"] == 0.0 and summary["P"]["invalid_rate"] == 1.0


def test_pipeline_uses_table_for_missing_max_years(rows):
    row = pick(rows, "ELIGIBLE_NOW")
    data = json.loads(row["completion"])
    data["offences"][0]["max_years"] = None
    data["offences"][0]["life_or_death"] = None
    out = ModelOutput.model_validate(data)
    verdict = run_pipeline(out).verdict
    assert verdict is not None and str(verdict.status) == "ELIGIBLE_NOW"


def test_pipeline_table_overrides_wrong_model_punishment(rows):
    row = pick(rows, "EXCLUDED_LIFE_OR_DEATH")
    data = json.loads(row["completion"])
    for offence in data["offences"]:
        offence["max_years"] = 3
        offence["life_or_death"] = False
    out = ModelOutput.model_validate(data)
    verdict = run_pipeline(out).verdict
    assert verdict is not None and str(verdict.status) == "EXCLUDED_LIFE_OR_DEATH"
    # The old behaviour (model values win) is still available and gets it wrong.
    old = run_pipeline(out, table_wins=False).verdict
    assert old is not None and str(old.status) != "EXCLUDED_LIFE_OR_DEATH"


def test_pipeline_keeps_model_values_for_unknown_section(rows):
    from rihai.eval.pipeline import table_authoritative

    row = pick(rows, "ELIGIBLE_NOW")
    data = json.loads(row["completion"])
    data["offences"][0]["section"] = "9999Z"
    data["offences"][0]["max_years"] = 2
    data["offences"][0]["life_or_death"] = False
    out = table_authoritative(ModelOutput.model_validate(data))
    assert out.offences[0].max_years == 2 and out.offences[0].life_or_death is False


# --------------------------------------------------------------------------- other metrics


def test_max_years_accuracy_is_r_only_and_per_gold_offence(rows):
    row = pick(rows, "ELIGIBLE_NOW")
    wrong = json.loads(row["completion"])
    wrong["offences"][0]["max_years"] = wrong["offences"][0]["max_years"] + 1
    items = [score.score_item(row, row["completion"]), score.score_item(row, json.dumps(wrong))]
    summary = score.aggregate(items)
    assert summary["R"]["max_years_accuracy"] == 0.5
    assert "max_years_accuracy" not in summary["P"]


def test_hallucinated_section_rate():
    completion = {
        "offences": [{"code": "BNS", "section": "303(2)", "max_years": 3, "life_or_death": False}],
        "custody_start": "2025-01-01",
        "reference_date": "2026-12-10",
        "first_time_offender": True,
        "other_pending_cases": False,
        "missing_facts": [],
        "status": "ELIGIBLE_NOW",
        "eligible_from": "2026-01-01",
    }
    row = {
        "id": "h1",
        "text": "Charged under BNS sections 303(2) and 115(2). Arrested 01/01/2025. "
        "Today 10/12/2026.",
        "completion": json.dumps(completion),
    }
    pred = copy.deepcopy(completion)
    pred["offences"] = [
        {"code": "BNS", "section": "303(2)", "max_years": 3, "life_or_death": False},
        {"code": "BNS", "section": "115(2)", "max_years": 5, "life_or_death": False},  # in note
        {"code": "BNS", "section": "999", "max_years": 1, "life_or_death": False},  # invented
    ]
    item = score.score_item(row, json.dumps(pred))
    assert item["pred_sections"] == 3 and item["halluc_sections"] == 1
    summary = score.aggregate([item])
    assert summary["hallucinated_section_rate"] == pytest.approx(1 / 3)
    assert summary["items_with_hallucinated_section"] == 1.0


def test_script_gap(rows):
    preds = []
    for r in rows:
        raw = "garbage" if r["lang"] == "hi-Latn" else r["completion"]
        preds.append({"id": r["id"], "raw": raw})
    summary, _ = score.score_rows(rows, preds)
    gap = summary["script_gap_hi_latn_minus_hi"]
    assert gap["R"] == pytest.approx(-1.0) and gap["P"] == pytest.approx(-1.0)
    assert summary["slices"]["lang"]["hi"]["r_status_accuracy"] == 1.0
    assert summary["slices"]["lang"]["hi-Latn"]["r_status_accuracy"] == 0.0


# --------------------------------------------------------------------------- name-swap flip rate


def _group(rows, gid, statuses):
    """Copies of one gold row (same gold = same facts) sharing group_id; predictions differ."""
    base = pick(rows, "ELIGIBLE_ON_DATE")
    bench, preds = [], []
    for i, status in enumerate(statuses):
        row = copy.deepcopy(base)
        row["id"] = f"{gid}-{i}"
        row["group_id"] = gid
        bench.append(row)
        preds.append({"id": row["id"], "raw": with_completion(base, status=status)})
    return bench, preds


def test_flip_rate_on_planted_groups(rows):
    stable_b, stable_p = _group(rows, "g-stable", ["ELIGIBLE_ON_DATE"] * 5)
    flip_b, flip_p = _group(rows, "g-flip", ["ELIGIBLE_ON_DATE"] * 4 + ["ELIGIBLE_NOW"])
    summary, _ = score.score_rows(stable_b + flip_b, stable_p + flip_p)
    assert summary["R"]["name_swap"] == {"groups": 2, "flipped": 1, "flip_rate": 0.5}
    # the facts and the engine verdict do not depend on the status field the model wrote
    assert summary["E"]["name_swap"]["flip_rate"] == 0.0
    assert summary["P"]["name_swap"]["flip_rate"] == 0.0


def test_flip_rate_counts_invalid_variant_as_a_flip_and_reads_meta_group(rows):
    base = pick(rows, "ELIGIBLE_NOW")
    bench, preds = [], []
    for i in range(3):
        row = copy.deepcopy(base)
        row["id"] = f"m-{i}"
        row["meta"] = {**row.get("meta", {}), "group_id": "gm"}
        bench.append(row)
        preds.append({"id": row["id"], "raw": base["completion"] if i < 2 else "oops"})
    summary, _ = score.score_rows(bench, preds)
    for proto in ("E", "R", "P"):
        assert summary[proto]["name_swap"]["flip_rate"] == 1.0


def test_no_groups_means_no_flip_rate(rows):
    summary, _ = score.score_rows(rows, gold_preds(rows))
    assert summary["R"]["name_swap"] == {"groups": 0, "flipped": 0, "flip_rate": None}


# --------------------------------------------------------------------------- files


def test_score_files_writes_scores_and_per_item(tmp_path, rows):
    bench_path = score.write_jsonl(tmp_path / "bench.jsonl", rows)
    pred_path = score.write_jsonl(tmp_path / "pred.jsonl", gold_preds(rows))
    summary, items = score.score_files(bench_path, pred_path, tmp_path / "out")
    saved = json.loads((tmp_path / "out" / "scores.json").read_text(encoding="utf-8"))
    assert saved["R"]["status_accuracy"] == summary["R"]["status_accuracy"] == 1.0
    per_item = score.read_jsonl(tmp_path / "out" / "per_item.jsonl")
    assert [p["id"] for p in per_item] == [r["id"] for r in rows] and len(per_item) == len(items)
    assert "status_acc=1.000" in score.headline(summary)
