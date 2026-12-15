"""Demo logic (rihai.demo.logic / render): facts form, note path with fake predictors, CSV batch,
unreachable endpoint, samples. No Gradio, no network, no model."""

from __future__ import annotations

import csv
import datetime as dt
import json
import socket
from pathlib import Path

import pytest

from rihai.demo import logic, render
from rihai.demo.make_samples import frozen_texts
from rihai.gen.prompt import output_to_json
from rihai.schema import Code, ModelOutput, Status

ROOT = Path(__file__).resolve().parents[1]
FLAGS = {True: "Yes", False: "No", None: "Not stated"}


def fake_model(**overrides):
    """Predictor returning fixed facts for BNS 303(2) (theft, 3 years in the table). The fake
    model guesses 99 years: the table must win."""
    facts = {
        "offences": [{"code": "BNS", "section": "303(2)", "max_years": 99, "life_or_death": False}],
        "custody_start": "2025-01-01",
        "reference_date": "2026-12-01",
        "first_time_offender": False,
        "other_pending_cases": False,
        "missing_facts": [],
        "status": "ELIGIBLE_NOW",
        "eligible_from": None,
    }
    facts.update(overrides)
    out = ModelOutput.model_validate(facts)
    return lambda prompt: "<think>hm</think>```json\n" + output_to_json(out) + "\n```"


# --------------------------------------------------------------------------- facts-only form


def test_form_eligible_on_date_uses_table_and_engine():
    r = logic.check_facts("BNS 303(2)", "2026-06-01", "2026-12-01", "No", "No")
    assert r.ok and r.source == "form"
    # table: 3 years, previous conviction so one half: 1.5 years after 2026-06-01
    assert r.status == Status.ELIGIBLE_ON_DATE
    assert r.eligible_from is not None and r.eligible_from > dt.date(2026, 12, 1)
    assert r.offences[0]["Maximum punishment"] == "3 years"
    assert r.offences[0]["Source"] == "checked offence table"
    assert any("one half" in line for line in r.reasons)


def test_form_eligible_now_and_first_offender_third():
    r = logic.check_facts("BNS 303(2)", "2020-01-01", "2026-12-01", "Yes", "No")
    assert r.status == Status.ELIGIBLE_NOW
    assert any("one third" in line for line in r.reasons)


def test_form_life_offence_excluded_even_with_missing_facts():
    r = logic.check_facts("BNS 103(1)", "", "2026-12-01", "Not stated", "Not stated")
    assert r.status == Status.EXCLUDED_LIFE_OR_DEATH
    assert r.offences[0]["Maximum punishment"] == "life or death"


def test_form_other_pending_cases_excluded():
    r = logic.check_facts("BNS 303(2)", "2025-01-01", "2026-12-01", "Yes", "Yes")
    assert r.status == Status.EXCLUDED_MULTIPLE_CASES


def test_form_missing_facts_listed():
    r = logic.check_facts("BNS 303(2)", "", "2026-12-01", "Not stated", "Not stated")
    assert r.status == Status.INSUFFICIENT_INFO
    assert r.eligible_from is None
    joined = " ".join(r.missing)
    assert "arrested" in joined and "convicted" in joined and "pending" in joined


def test_form_unknown_section_needs_years_then_works():
    unknown = logic.check_facts("BNS 9999", "2020-01-01", "2026-12-01", "No", "No")
    assert unknown.status == Status.INSUFFICIENT_INFO
    stated = logic.check_facts("BNS 9999=4", "2020-01-01", "2026-12-01", "No", "No")
    assert stated.status == Status.ELIGIBLE_NOW
    assert stated.offences[0]["Source"].startswith("from the note")


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        (("not an offence!", "", "2026-12-01", "No", "No"), "Cannot read the offence"),
        (("BNS 303(2)", "31-31-2025", "2026-12-01", "No", "No"), "cannot read the date"),
        (("BNS 303(2)", "", "2026-12-01", "maybe", "No"), "not Yes, No or Not stated"),
        (("BNS 303(2)", "2027-01-01", "2026-12-01", "No", "No"), "cannot be right"),
    ],
)
def test_form_bad_input_gives_message_not_exception(args, needle):
    r = logic.check_facts(*args)
    assert not r.ok and needle in (r.error or "")


def test_parse_helpers():
    assert logic.parse_date("14/03/2025", "d") == dt.date(2025, 3, 14)
    assert logic.parse_date("", "d") is None
    assert logic.parse_flag("Not stated", "f") is None
    assert logic.parse_flag("yes", "f") is True
    offs = logic.parse_offences("BNS 303 (2); IPC 379\n305")
    assert [(o.code, o.section) for o in offs] == [
        (Code.BNS, "303(2)"),
        (Code.IPC, "379"),
        (Code.BNS, "305"),
    ]


# --------------------------------------------------------------------------- note path


def test_note_path_table_overrides_model_punishment_and_engine_decides():
    # The fake model guesses 99 years; the table says 3 and the engine decides from custody
    # 2025-01-01 (half of 3 years was reached in mid 2026, so eligible now).
    r = logic.check_note("some note", fake_model(custody_start="2025-01-01"))
    assert r.ok and r.source == "model" and r.status == Status.ELIGIBLE_NOW
    assert r.offences[0]["Maximum punishment"] == "3 years"
    on_date = logic.check_note("some note", fake_model(custody_start="2026-11-01"))
    assert on_date.status == Status.ELIGIBLE_ON_DATE and on_date.eligible_from is not None
    assert on_date.model_seconds >= 0 and "Measured" in render.time_text(on_date)


def test_note_path_prompt_is_the_project_prompt():
    seen = []

    def predictor(prompt: str) -> str:
        seen.append(prompt)
        return fake_model()(prompt)

    logic.check_note("  my note  ", predictor)
    assert seen and seen[0].endswith("Case note:\nmy note\n\nJSON:")


def test_unparseable_model_answer_is_reported():
    r = logic.check_note("note", lambda prompt: "I cannot tell.")
    assert not r.ok and "could not be read" in (r.error or "")
    assert r.raw == "I cannot tell."


def test_empty_note_is_rejected_without_calling_model():
    def boom(prompt: str) -> str:
        raise AssertionError("model must not be called")

    r = logic.check_note("   ", boom)
    assert not r.ok and "Paste a case note" in (r.error or "")


def test_no_endpoint_points_to_the_form():
    r = logic.check_note("note", None)
    assert not r.ok and r.unreachable
    assert "Facts only" in (r.error or "") and "--endpoint" in (r.error or "")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_unreachable_endpoint_gives_clear_message_and_pointer():
    endpoint = f"http://127.0.0.1:{_free_port()}/v1"
    assert logic.endpoint_reachable(endpoint) is False
    predictor = logic.make_predictor(endpoint)
    assert predictor is not None
    r = logic.check_note("a note", predictor)
    assert not r.ok and r.unreachable
    assert "could not be reached" in (r.error or "") and "Facts only" in (r.error or "")
    html = render.render_result(r)
    assert "No verdict" in html and "Facts only" in html


def test_make_predictor_none_without_endpoint():
    assert logic.make_predictor(None) is None
    assert logic.endpoint_reachable(None) is False


# --------------------------------------------------------------------------- batch


def write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    fields = sorted({k for r in rows for k in r})
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def test_batch_note_and_structured_rows_with_fake_predictor(tmp_path):
    src = write_csv(
        tmp_path / "in.csv",
        [
            {"note": "a note", "offences": "", "custody_start": ""},
            {"note": "", "offences": "BNS 103(1)", "custody_start": "2020-01-01"},
            {"note": "", "offences": "oops!", "custody_start": ""},
        ],
    )
    results = logic.run_batch(logic.read_csv_rows(src), fake_model())
    assert [r["mode"] for r in results] == ["model", "engine only", "engine only"]
    assert results[0]["status"] == "ELIGIBLE_NOW"
    assert results[1]["status"] == "EXCLUDED_LIFE_OR_DEATH"
    assert results[2]["status"] == "" and "Cannot read the offence" in results[2]["error"]
    assert all(float(r["seconds"]) >= 0 for r in results)

    out = logic.results_to_csv(results, tmp_path / "out.csv")
    back = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert len(back) == 3 and back[0]["status"] == "ELIGIBLE_NOW"
    assert list(back[0]) == logic.BATCH_COLUMNS
    summary = logic.batch_summary(results)
    assert "3 rows" in summary and "1 with errors" in summary and "per case" in summary


def test_batch_without_endpoint_keeps_structured_rows_working(tmp_path):
    src = write_csv(
        tmp_path / "in.csv",
        [
            {"note": "needs model", "offences": "", "custody_start": ""},
            {
                "note": "",
                "offences": "BNS 303(2)",
                "custody_start": "2020-01-01",
                "reference_date": "2026-12-01",
                "first_time_offender": "yes",
                "other_pending_cases": "no",
            },
        ],
    )
    results = logic.run_batch(logic.read_csv_rows(src), None)
    assert "Facts only" in results[0]["error"] and results[0]["status"] == ""
    assert results[1]["status"] == "ELIGIBLE_NOW" and results[1]["error"] == ""


def test_batch_csv_needs_a_usable_header(tmp_path):
    bad = write_csv(tmp_path / "bad.csv", [{"foo": "1"}])
    with pytest.raises(ValueError, match="note"):
        logic.read_csv_rows(bad)


def test_batch_csv_reads_bom_and_hindi(tmp_path):
    path = tmp_path / "hi.csv"
    path.write_text("note\nजेल भेंट ज्ञापन\n", encoding="utf-8-sig")
    assert logic.read_csv_rows(path) == [{"note": "जेल भेंट ज्ञापन"}]


# --------------------------------------------------------------------------- render and samples


def test_render_escapes_html_and_shows_badge_words():
    r = logic.check_facts("BNS 303(2)", "2026-06-01", "2026-12-01", "No", "No")
    html = render.render_result(r)
    assert "Eligible on a date" in html and f"{r.eligible_from:%d %B %Y}" in html
    assert "not legal advice" in html
    bad = logic.CaseResult(ok=False, source="form", error="<script>alert(1)</script>")
    assert "<script>alert" not in render.render_result(bad)


def test_render_lists_missing_facts():
    r = logic.check_facts("BNS 303(2)", "", "2026-12-01", "No", "No")
    html = render.render_result(r)
    assert "What is missing" in html and "arrested" in html


def test_samples_cover_five_verdicts_and_languages_and_are_not_bench_items():
    samples = logic.load_samples()
    assert 6 <= len(samples) <= 12
    assert {s["gold_status"] for s in samples} == {s.value for s in Status}
    assert {"en", "hi", "hi-Latn"} <= {s["lang"] for s in samples}
    assert not {s["text"] for s in samples} & frozen_texts()
    assert len({s["id"] for s in samples}) == len(samples)


def test_samples_gold_matches_engine_through_the_form_path():
    for s in logic.load_samples():
        rec = s["record"]
        r = logic.check_facts(
            "; ".join(f"{o['code']} {o['section']}" for o in rec["offences"]),
            rec["custody_start"],
            rec["reference_date"],
            FLAGS[rec["first_time_offender"]],
            FLAGS[rec["other_pending_cases"]],
        )
        assert r.status is not None and r.status.value == s["gold_status"], s["id"]
        got = r.eligible_from.isoformat() if r.eligible_from else None
        assert got == s["gold_eligible_from"], s["id"]


def test_demo_files_have_no_long_dashes():
    folder = ROOT / "rihai" / "demo"
    for path in [*folder.glob("*.py"), folder / "samples" / "samples.json"]:
        text = path.read_text(encoding="utf-8")
        assert "—" not in text and "–" not in text, path.name
    assert json.loads((folder / "samples" / "samples.json").read_text(encoding="utf-8"))
