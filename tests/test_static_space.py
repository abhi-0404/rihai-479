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
