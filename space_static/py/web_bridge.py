"""Thin bridge between the browser page (main.js) and the demo code in app.py.

Every function takes plain strings and returns a string (Markdown) or a JSON string, so the page
never has to handle Python objects. Nothing here decides anything: the decision always comes from
the rule engine through the functions of app.py. Works under Pyodide and under plain CPython.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import app  # noqa: E402

# Same sample cases as the "Try a sample case" row of the Gradio tab in app.py.
SAMPLE_CASES = [
    ["BNS 351(2)", "23-03-2026", "22-03-2027", "no", "no"],
    ["BNS 103(1)", "17-12-2024", "23-01-2027", "no", "no"],
    ["BNS 275", "01-09-2024", "31-12-2026", "no", "yes"],
    ["BNS 248(b)", "", "11-12-2026", "no", "no"],
    ["BNS 105", "01-01-2025", "11-12-2026", "yes", "no"],
]

_EXAMPLES = None


def _examples() -> list:
    global _EXAMPLES
    if _EXAMPLES is None:
        _EXAMPLES = app.load_examples()
    return _EXAMPLES


def page_info() -> dict:
    """Texts and lists the page shows (all taken from app.py and examples.json)."""
    return {
        "intro": app.INTRO,
        "disclaimer": app.DISCLAIMER,
        "check_help": app.CHECK_HELP,
        "about": app.load_examples_about().get("hard_notes_sentence", ""),
        "example_labels": app.example_labels(_examples()),
        "sample_cases": SAMPLE_CASES,
        "yes_no_choices": [list(c) for c in app.YES_NO_CHOICES],
        "sample_model_output": sample_model_output(),
    }


def page_info_json() -> str:
    return json.dumps(page_info(), ensure_ascii=False)


def check_facts(
    offences: str, custody_start: str, reference_date: str, first_time: str, other_cases: str
) -> str:
    """Tab 1: the form text in, the decision as Markdown out (never raises on bad input)."""
    return app.check_facts_markdown(
        str(offences or ""),
        str(custody_start or ""),
        str(reference_date or ""),
        str(first_time or "unknown"),
        str(other_cases or "unknown"),
    )


def example_labels() -> list:
    return app.example_labels(_examples())


def show_example(label: str) -> dict:
    """Tab 2: {'note': ..., 'markdown': ...} for one worked example."""
    note, markdown = app.show_example(str(label), _examples())
    return {"note": note, "markdown": markdown}


def show_example_json(label: str) -> str:
    return json.dumps(show_example(label), ensure_ascii=False)


def sample_model_output() -> str:
    """A real model output from the worked examples, to try the third tab with."""
    for ex in _examples():
        raw = ex.get("raw_model_output")
        if raw:
            return str(raw)
    facts = _examples()[0]["facts"]
    return json.dumps(facts, ensure_ascii=False)


def interpret_model_text(raw: str) -> str:
    """Tab 3: the JSON text the model wrote in, the facts and the engine decision (Markdown) out."""
    text = str(raw or "").strip()
    if not text:
        return "Paste the text the model wrote first."
    try:
        return app.interpret_model_text(text)
    except Exception as exc:  # the page must never crash on odd input
        return (
            "### The model answer could not be read\n\n"
            f"No decision was made. (Technical detail: {type(exc).__name__}: {str(exc)[:200]})"
        )
