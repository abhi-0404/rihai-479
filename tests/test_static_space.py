"""Tests for the static (Pyodide) Space in space_static/: the Python bridge under CPython and the
manifest the page uses to fetch its files. No browser, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "space_static"
PY = STATIC / "py"


def _load_build_script():
    spec = importlib.util.spec_from_file_location(
        "build_static_space", ROOT / "scripts" / "build_static_space.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built():
    """Run the build (idempotent) so the tests always see fresh copies."""
    return _load_build_script().build()


@pytest.fixture(scope="module")
def bridge(built):
    spec = importlib.util.spec_from_file_location("web_bridge_under_test", PY / "web_bridge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def examples():
    return json.loads((ROOT / "space" / "examples.json").read_text(encoding="utf-8"))["examples"]


def test_manifest_lists_every_needed_file(built):
    manifest = json.loads((PY / "manifest.json").read_text(encoding="utf-8"))["files"]
    assert manifest == sorted(manifest)
    for needed in (
        "app.py",
        "web_bridge.py",
        "examples.json",
        "rihai_rules/plain_language.py",
        "rihai_rules/rihai/schema.py",
        "rihai_rules/rihai/rules/bnss479.py",
        "rihai_rules/rihai/rules/config_479.yaml",
        "rihai_rules/rihai/tables/offences_bns.csv",
        "rihai_rules/rihai/tables/offences_ipc.csv",
        "rihai_rules/rihai/tables/ipc_bns_map.csv",
        "rihai_rules/rihai/tables/trackb_sections.csv",
    ):
        assert needed in manifest, needed
    on_disk = {
        p.relative_to(PY).as_posix()
        for p in PY.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    assert set(manifest) == on_disk
    assert not any("__pycache__" in m or m.endswith(".pyc") for m in manifest)


def test_build_is_idempotent(built):
    again = _load_build_script().build()
    assert again == built


def test_copies_match_space(built):
    for name in ("app.py", "examples.json"):
        assert (PY / name).read_bytes() == (ROOT / "space" / name).read_bytes()
    assert (PY / "rihai_rules" / "rihai" / "rules" / "bnss479.py").read_bytes() == (
        ROOT / "space" / "rihai_rules" / "rihai" / "rules" / "bnss479.py"
    ).read_bytes()


def test_page_files_exist_and_are_wired():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "pyodide/v0.29.5/full/pyodide.js" in html
    assert "main.js" in html and "style.css" in html
    assert "about 10-20 s" in html
    readme = (STATIC / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in readme and "app_file: index.html" in readme
    for path in (STATIC / "main.js", STATIC / "style.css", STATIC / "index.html", STATIC / "README.md"):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path.name


def test_check_facts_matches_gradio_function(bridge):
    args = ("BNS 351(2)", "23-03-2026", "22-03-2027", "no", "no")
    out = bridge.check_facts(*args)
    assert out == bridge.app.check_facts_markdown(*args)
    assert out.startswith("### Eligible on a date")
    assert "23 Mar 2027" in out


def test_check_facts_bad_input_is_a_message(bridge):
    assert "Something needs fixing" in bridge.check_facts("nonsense", "", "", "no", "no")
    assert "Something needs fixing" in bridge.check_facts("BNS 351(2)", "x", "", "no", "no")


def test_sample_cases_all_decide(bridge):
    for case in bridge.SAMPLE_CASES:
        assert bridge.check_facts(*case).startswith("###")


def test_examples_through_bridge(bridge, examples):
    labels = bridge.example_labels()
    assert len(labels) == len(examples) == 10
    for label, ex in zip(labels, examples, strict=True):
        data = json.loads(bridge.show_example_json(label))
        assert data["note"] == ex["note"]
        assert ex["title"] in data["markdown"]
        assert "The facts the model read" in data["markdown"]
    assert bridge.show_example("no such example")["markdown"] == "Pick an example from the list."


def test_interpret_model_text(bridge, examples):
    raw = bridge.sample_model_output()
    out = bridge.interpret_model_text(raw)
    assert "The facts the model read" in out
    assert "What the rule engine decided" in out
    assert bridge.interpret_model_text("not json at all").startswith(
        "### The model answer could not be read"
    )
    assert "Paste the text" in bridge.interpret_model_text("   ")


def test_page_info_is_json_with_app_texts(bridge):
    info = json.loads(bridge.page_info_json())
    assert info["intro"] == bridge.app.INTRO
    assert info["disclaimer"] == bridge.app.DISCLAIMER
    assert len(info["example_labels"]) == 10
    assert info["sample_cases"] and info["sample_model_output"]


# ---------------------------------------------------------------- "Compare on test notes" tab

BENCH = ROOT / "runs" / "tmp_bench"
EVAL = ROOT / "runs" / "eval"
needs_runs = pytest.mark.skipif(
    not (BENCH / "core.jsonl").exists() or not (EVAL / "final_results.json").exists(),
    reason="local benchmark files and predictions (runs/) are not in this checkout",
)


def _load_compare_script():
    spec = importlib.util.spec_from_file_location(
        "build_space_compare", ROOT / "scripts" / "build_space_compare.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def compare_data():
    return json.loads((STATIC / "compare_examples.json").read_text(encoding="utf-8"))


def test_compare_data_is_copied_next_to_the_page(built):
    assert (STATIC / "compare_examples.json").read_bytes() == (
        ROOT / "space" / "compare_examples.json"
    ).read_bytes()
    assert (STATIC / "compare_examples.json").stat().st_size < 2_000_000
    manifest = json.loads((PY / "manifest.json").read_text(encoding="utf-8"))["files"]
    assert "compare_examples.json" not in manifest  # Python never loads it


def test_compare_data_shape(compare_data):
    notes = compare_data["notes"]
    assert 50 <= len(notes) <= 80
    assert {n["set"] for n in notes} == {"core", "messy3", "marathi"}
    assert {n["lang"] for n in notes} == {"English", "Hindi", "Roman Hindi", "Marathi"}
    assert len({n["id"] for n in notes}) == len(notes)
    assert sum(1 for n in notes if n["disagree"]) >= 20
    assert any(not n["disagree"] and n["final"]["right"] for n in notes)  # both-right notes
    assert any(not n["final"]["right"] for n in notes)  # the final model's mistakes stay in
    for n in notes:
        assert n["note"].strip()
        for who in ("untrained", "final"):
            m = n[who]
            assert m["status_title"]
            assert m["right"] == (m["status"] == n["key"]["status"])
            if m["valid"]:
                assert set(m["facts"]) == {
                    "offences",
                    "custody_start",
                    "reference_date",
                    "first_time_offender",
                    "other_pending_cases",
                    "missing_facts",
                }
        same = (n["untrained"]["status"], n["untrained"]["eligible_from"]) == (
            n["final"]["status"],
            n["final"]["eligible_from"],
        )
        assert n["disagree"] == (not same)


def test_compare_totals_match_final_results(compare_data):
    path = ROOT / "runs" / "eval" / "final_results.json"
    totals = compare_data["totals"]
    assert totals["core"]["untrained_pct"] == 82.9 and totals["core"]["final_pct"] == 98.9
    assert totals["core"]["n"] == 700
    if path.exists():
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for split, t in totals.items():
            assert t["untrained_right"] == cells["untrained"][split]["right_decision_count"]
            assert t["final_right"] == cells["v2inv_run1"][split]["right_decision_count"]
            assert t["n"] == cells["v2inv_run1"][split]["n"]


def test_compare_page_is_wired():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for needed in ("tab-compare", "panel-compare", "cmp-set", "cmp-lang", "cmp-diff", "cmp-list"):
        assert f'id="{needed}"' in html, needed
    assert "Compare on test notes" in html and "Only where they disagree" in html
    js = (STATIC / "main.js").read_text(encoding="utf-8")
    assert 'fetch("compare_examples.json")' in js
    for path in (STATIC / "main.js", STATIC / "style.css", STATIC / "index.html"):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path.name
    for path in (ROOT / "scripts" / "build_space_compare.py", STATIC / "compare_examples.json"):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path.name


@needs_runs
def test_compare_builder_reproduces_the_committed_data(compare_data):
    script = _load_compare_script()
    data = script.build()
    assert data == compare_data


@needs_runs
def test_compare_builder_decisions_match_the_scorer():
    """A note's badge is the scorer's p_correct: counts over a whole set equal final_results.json."""
    from rihai.eval.pipeline import default_engine
    from rihai.eval.score import read_jsonl, score_item

    script = _load_compare_script()
    engine = default_engine()
    bench = read_jsonl(BENCH / "marathi.jsonl")
    raw = {
        p["id"]: p["raw"]
        for p in read_jsonl(EVAL / "qwen3.5-4b" / "zero_shot" / "marathi" / "predictions.jsonl")
    }
    rows = bench[:25]
    for row in rows:
        entry = script.model_entry(row, raw[row["id"]], engine)
        item = score_item(row, raw[row["id"]], engine)
        assert entry["right"] == item["p_correct"]
        assert entry["status"] == item["p_status"]
    chosen = script.build_set("marathi", engine)
    assert all(n["set"] == "marathi" for n in chosen)
    # Final model is 200/200 on Marathi, so only fixes and both-right notes are picked.
    assert all(n["final"]["right"] for n in chosen)
    assert len(chosen) == script.CAP_FIXES["marathi"] + script.CAP_BOTH_RIGHT["marathi"]


def test_fresh_compare_file_and_summary():
    fresh = json.loads((STATIC / "compare_fresh.json").read_text(encoding="utf-8"))
    assert (STATIC / "compare_fresh.json").read_bytes() == (ROOT / "space" / "compare_fresh.json").read_bytes()
    assert fresh["summary"] == (
        "216 notes written by Adaption after training. Right decisions: untrained 4B 71.3%, "
        "untrained 27B with the rule 91.2%, Rihai-479 99.5%."
    )
    t = fresh["totals"]
    assert (t["n"], t["untrained_right"], t["big_right"], t["final_right"]) == (216, 154, 197, 215)
    assert (t["untrained_pct"], t["big_pct"], t["final_pct"]) == (71.3, 91.2, 99.5)
    notes = fresh["notes"]
    assert len({n["id"] for n in notes}) == len(notes)
    wrong = [n for n in notes if not all(n[k]["right"] for k in ("untrained", "big", "final"))]
    assert len(wrong) == 78 and 5 <= len(notes) - len(wrong) <= 12
    assert sum(1 for n in notes if not n["untrained"]["right"]) == 216 - 154
    assert sum(1 for n in notes if not n["big"]["right"]) == 216 - 197
    assert sum(1 for n in notes if not n["final"]["right"]) == 216 - 215
    for n in notes:
        assert n["note"].strip() and n["key"]["status_title"]
        for k in ("untrained", "big", "final"):
            assert n[k]["right"] == (n[k]["status"] == n["key"]["status"])
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "main.js").read_text(encoding="utf-8")
    assert 'id="cmp-source"' in html and "Fresh notes (made after training)" in html
    assert 'fetch("compare_fresh.json")' in js
    for path in (ROOT / "space" / "compare_fresh.json", STATIC / "main.js", STATIC / "style.css", STATIC / "index.html"):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path.name


@needs_runs
def test_fresh_builder_reproduces_the_committed_data():
    script = _load_compare_script()
    built = script.build_fresh()
    assert built == json.loads((STATIC / "compare_fresh.json").read_text(encoding="utf-8"))


def test_round_robin_balances_languages():
    script = _load_compare_script()
    rows = [{"id": f"{lang}-{i}", "lang": lang} for lang in ("hi", "en", "hi-Latn") for i in range(5)]
    picked = script._round_robin(rows, 6)
    assert [r["lang"] for r in picked] == ["hi", "hi-Latn", "en", "hi", "hi-Latn", "en"]
    assert len(script._round_robin(rows[:2], 10)) == 2
