"""Tests for the demo Space in space/ (pure functions only: no gradio, no model, no server)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
STDOUT = ROOT / "runs" / "kaggle_nb" / "out" / "stdout.txt"
PREDICTIONS = (
    ROOT / "runs" / "eval" / "qwen3.5-4b__v2inv" / "zero_shot" / "messy3" / "predictions.jsonl"
)
MESSY3 = ROOT / "data" / "bench_messy3" / "messy3.jsonl"


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("space_app_under_test", SPACE / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def examples(app):
    return app.load_examples()


# The 5 demo notes of the Kaggle notebook: the facts the model read (as the form would get them)
# and the answer the rule engine must give. (offences, custody, reference, first-time, other cases)
DEMO_CASES = {
    "demo-04": (("BNS 351(2)", "2026-03-23", "2027-03-22", "no", "no"),
                "ELIGIBLE_ON_DATE", "2027-03-23"),
    "demo-05": (("BNS 103(1)", "2024-12-17", "2027-01-23", "no", "no"),
                "EXCLUDED_LIFE_OR_DEATH", None),
    "demo-08": (("BNS 248(b)", "", "2026-12-11", "no", "no"), "INSUFFICIENT_INFO", None),
    "demo-02": (("BNS 331(1)", "2025-11-26", "2026-11-27", "no", "no"),
                "ELIGIBLE_NOW", "2026-11-26"),
    "demo-07": (("BNS 275", "2024-09-01", "2026-12-31", "no", "yes"),
                "EXCLUDED_MULTIPLE_CASES", None),
}  # fmt: skip


@pytest.mark.parametrize("case_id", list(DEMO_CASES))
def test_check_facts_gives_the_demo_decisions(app, case_id):
    form, status, date = DEMO_CASES[case_id]
    out = app.check_facts(*form)
    assert out["error"] is None
    assert out["status"] == status
    assert out["eligible_from"] == date
    text = app.render_decision(out)
    assert out["title"] in text and "Screening aid" in text


def test_check_facts_accepts_day_first_dates_and_unknown_answers(app):
    out = app.check_facts("BNS 351(2)", "23-03-2026", "22/03/2027", "no", "no")
    assert out["status"] == "ELIGIBLE_ON_DATE" and out["eligible_from"] == "2027-03-23"
    out = app.check_facts("BNS 351(2)", "23.03.2026", "22.03.2027", "unknown", "no")
    assert out["status"] == "INSUFFICIENT_INFO"
    assert "first offence" in " ".join(out["missing"]).lower() or out["missing"]


def test_check_facts_first_time_offender_uses_one_third(app):
    out = app.check_facts("BNS 351(2)", "2026-01-01", "2026-12-31", "yes", "no")
    assert out["status"] == "ELIGIBLE_NOW"
    assert any("one third" in r for r in out["reasons"])


def test_check_facts_unknown_section_needs_years(app):
    out = app.check_facts("BNS 99999", "2026-01-01", "2026-12-31", "no", "no")
    assert out["status"] == "INSUFFICIENT_INFO"
    out = app.check_facts("BNS 99999, 4", "2026-01-01", "2028-12-31", "no", "no")
    assert out["status"] == "ELIGIBLE_NOW"
    assert any("not in the table" in n for n in out["offence_notes"])


def test_check_facts_friendly_errors(app):
    assert (
        "could not read the custody start date"
        in app.check_facts("BNS 351(2)", "soon", "", "no", "no")["error"]
    )
    assert (
        "could not read the offence line" in app.check_facts("murder", "", "", "no", "no")["error"]
    )
    after = app.check_facts("BNS 351(2)", "2027-01-01", "2026-01-01", "no", "no")
    assert "after the reference date" in after["error"]
    assert "needs fixing" in app.render_decision(after)
    empty = app.check_facts("", "2026-01-01", "2026-06-01", "no", "no")
    assert empty["status"] == "INSUFFICIENT_INFO"


def test_check_facts_shows_the_review_sentence_for_life_or_fixed_term(app):
    # BNS 105 allows life imprisonment or a fixed term of up to 10 years: status stays excluded,
    # and the engine adds an advice-only reason that the tab must show prominently.
    out = app.check_facts("BNS 105", "2025-01-01", "2026-12-11", "yes", "no")
    assert out["status"] == "EXCLUDED_LIFE_OR_DEATH"
    assert out["review"] and "lawyer should review" in out["review"]
    assert out["review"] not in out["reasons"]
    text = app.render_decision(out)
    assert "A lawyer should review this case." in text
    plain = app.check_facts("BNS 103(1)", "2025-01-01", "2026-12-11", "yes", "no")
    assert plain["review"] is None
    assert "A lawyer should review this case." not in app.render_decision(plain)


# ---------------------------------------------------------------- examples.json


def _jsonl(path):
    return {
        json.loads(line)["id"]: json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def test_examples_file_has_enough_real_entries(examples):
    assert len(examples) >= 8
    assert len({e["id"] for e in examples}) == len(examples)
    assert any(not e["matches"] for e in examples), "at least one wrong model answer is shown"
    assert any(e["matches"] for e in examples)
    for e in examples:
        assert e["note"].strip() and e["facts"]["reference_date"] and e["comment"]


def test_messy3_examples_match_the_prediction_files(examples):
    if not (PREDICTIONS.exists() and MESSY3.exists()):
        pytest.skip("evaluation files are not in this checkout")
    preds, notes = _jsonl(PREDICTIONS), _jsonl(MESSY3)
    hard = [e for e in examples if e["source"] == "messy3"]
    assert len(hard) >= 4
    for e in hard:
        assert e["raw_model_output"] == preds[e["id"]]["raw"]
        assert e["note"] == notes[e["id"]]["text"]
        raw = json.loads(e["raw_model_output"])
        assert [o["section"] for o in raw["offences"]] == [
            o["section"] for o in e["facts"]["offences"]
        ]
        assert raw["custody_start"] == e["facts"]["custody_start"]
        assert raw["other_pending_cases"] == e["facts"]["other_pending_cases"]
        key = notes[e["id"]]["verdict"]
        assert e["answer_key"]["status"] == key["status"]
        assert e["answer_key"]["eligible_from"] == key["eligible_from"]


def test_demo_examples_match_the_kaggle_output(examples):
    if not STDOUT.exists():
        pytest.skip("kaggle output is not in this checkout")
    text = STDOUT.read_text(encoding="utf-8")
    demos = [e for e in examples if e["source"] == "kaggle_demo"]
    assert {e["id"] for e in demos} == set(DEMO_CASES)
    for e in demos:
        assert e["note"] in text
        assert (
            f"{e['facts']['offences'][0]['code']!r}, {e['facts']['offences'][0]['section']!r}"
            in text
        )
        assert f"Answer key: {e['answer_key']['status']}" in text


def test_stored_decisions_are_what_the_engine_says_now(app, examples):
    for e in examples:
        again = app.decide_facts(e["facts"])
        assert again["status"] == e["decision"]["status"], e["id"]
        assert again["eligible_from"] == e["decision"]["eligible_from"], e["id"]
        assert e["matches"] == (
            again["status"] == e["answer_key"]["status"]
            and again["eligible_from"] == e["answer_key"]["eligible_from"]
        )


def test_example_view_is_plain_and_honest(app, examples):
    for e in examples:
        note, md = app.example_view(e)
        assert note == e["note"]
        assert "The answer key" in md and "Result:" in md
        if not e["matches"]:
            assert "does NOT match" in md
    assert app.show_example("nonsense")[1].startswith("Pick")


# ---------------------------------------------------------------- the model tab never crashes


def test_model_tab_survives_a_model_that_cannot_load(app, monkeypatch):
    def boom():
        raise OSError("repository not found")

    monkeypatch.setattr(app, "get_llm", boom)
    md, raw = app.read_note_with_model("some note", True)
    assert "could not be started" in md and raw == ""
    assert "Paste a case note" in app.read_note_with_model("  ", True)[0]
    assert "Tick the box" in app.read_note_with_model("note", False)[0]


def test_model_tab_turns_model_text_into_a_decision(app, monkeypatch):
    raw = (
        '{"offences":[{"code":"BNS","section":"351(2)","max_years":2,"life_or_death":false}],'
        '"custody_start":"2026-03-23","reference_date":"2027-03-22","first_time_offender":false,'
        '"other_pending_cases":false,"missing_facts":[],"status":"ELIGIBLE_NOW","eligible_from":null}'
    )
    monkeypatch.setattr(app, "generate_raw", lambda note: raw)
    md, shown = app.read_note_with_model("a note", True)
    assert shown == raw
    assert "Eligible on a date" in md  # the engine decides, not the model's own status
    monkeypatch.setattr(app, "generate_raw", lambda note: "no json here")
    assert "could not be read" in app.read_note_with_model("a note", True)[0]


def test_chat_prompt_ends_with_an_empty_think_block(app):
    prompt = app.chat_prompt("NOTE TEXT")
    assert "NOTE TEXT" in prompt and prompt.endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


# ---------------------------------------------------------------- the files in space/


TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".csv", ".yaml", ".yml"}


def _space_text_files():
    return [p for p in SPACE.rglob("*") if p.is_file() and p.suffix in TEXT_SUFFIXES]


def test_no_long_dashes_anywhere_in_space():
    files = _space_text_files()
    assert files
    bad = [
        str(p.relative_to(ROOT))
        for p in files
        if "\u2014" in p.read_text(encoding="utf-8") or "\u2013" in p.read_text(encoding="utf-8")
    ]
    assert not bad, bad


def test_screen_text_avoids_banned_words():
    banned = [
        "sealed",
        "state of the art",
        "state-of-the-art",
        "helps free",
        "claude",
        "f1 ",
        "protocol p",
    ]
    for name in ("app.py", "README.md", "examples.json"):
        text = (SPACE / name).read_text(encoding="utf-8").lower()
        assert not [w for w in banned if w in text], name


def test_space_files_exist():
    for name in ("app.py", "requirements.txt", "README.md", "examples.json"):
        assert (SPACE / name).is_file()
    readme = (SPACE / "README.md").read_text(encoding="utf-8")
    for line in (
        "title: Rihai-479",
        "sdk: gradio",
        "app_file: app.py",
        "license: apache-2.0",
        "short_description:",
    ):
        assert line in readme
    assert "checks every result" in readme or "must check every result" in readme


RULE_FILES = [
    "__init__.py", "schema.py", "rules/__init__.py", "rules/base.py", "rules/bnss479.py",
    "rules/config.py", "rules/config_479.yaml", "tables/__init__.py", "tables/load.py",
    "tables/offences_bns.csv", "tables/offences_ipc.csv", "tables/ipc_bns_map.csv",
    "tables/trackb_sections.csv", "gen/__init__.py", "gen/prompt.py", "eval/__init__.py",
    "eval/parse.py", "eval/pipeline.py", "eval/grounding.py", "verify/__init__.py",
    "verify/extract.py",
]  # fmt: skip


def _norm(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def test_rule_engine_copy_matches_the_project():
    for rel in RULE_FILES:
        assert _norm(SPACE / "rihai_rules" / "rihai" / rel) == _norm(ROOT / "rihai" / rel), rel
    assert _norm(SPACE / "rihai_rules" / "plain_language.py") == _norm(
        ROOT / "scripts" / "model_release" / "plain_language.py"
    )


def test_build_ui_builds_when_gradio_is_installed(app):
    pytest.importorskip("gradio")
    demo = app.build_ui()  # builds the screen only; nothing is launched
    assert demo is not None
