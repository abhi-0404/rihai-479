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
        "sample_list_csv": SAMPLE_LIST_CSV,
        "screen_max_rows": SCREEN_MAX_ROWS,
    }


def page_info_json() -> str:
    return json.dumps(page_info(), ensure_ascii=False)


def check_facts(
    offences: str, custody_start: str, reference_date: str, first_time: str, other_cases: str
) -> str:
    """Tab 1: the form text in, the decision as Markdown out (never raises on bad input)."""
    return app.render_decision(
        check_facts_data(offences, custody_start, reference_date, first_time, other_cases)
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


# --------------------------------------------------------------------------- "Screen a list" tab

SCREEN_MAX_ROWS = 500

# Sample list for the "Load sample list" button: fictional people, fixed dates (so the result never
# changes with the day it is opened). A real list may leave reference_date empty to mean today.
SAMPLE_LIST_CSV = (
    "person,offences,custody_start,reference_date,first_time_offender,other_pending_cases\n"
    "Sample A,BNS 303(2),10-01-2025,17-12-2026,no,no\n"
    "Sample B,BNS 351(2),01-03-2026,17-12-2026,yes,no\n"
    "Sample C,BNS 351(2),23-03-2026,17-12-2026,no,no\n"
    "Sample D,BNS 103(1),17-12-2024,17-12-2026,no,no\n"
    'Sample E,"BNS 351(2); BNS 303(2)",23-03-2025,17-12-2026,no,yes\n'
    "Sample F,BNS 351(2),,17-12-2026,no,no\n"
    "Sample G,BNS 999,01-01-2025,17-12-2026,no,no\n"
    "Sample H,BNS 351(2),31-02-2026,17-12-2026,no,no\n"
)

# header name (lower case, spaces and hyphens as underscores) -> the field it fills
_SCREEN_COLUMNS = {
    "person": "person", "label": "person", "name": "person", "id": "person",
    "person_id": "person", "ref": "person", "case": "person",
    "offences": "offences", "offence": "offences", "sections": "offences",
    "section": "offences", "charges": "offences",
    "custody_start": "custody", "custody": "custody", "custody_date": "custody",
    "arrest_date": "custody", "date_of_custody": "custody",
    "reference_date": "reference", "reference": "reference", "check_date": "reference",
    "date_to_check": "reference",
    "first_time_offender": "first", "first_time": "first", "first_offence": "first",
    "other_pending_cases": "other", "other_pending": "other", "other_cases": "other",
}
_YES = {"yes", "y", "true", "1"}
_NO = {"no", "n", "false", "0"}
_UNKNOWN = {"", "unknown", "not known", "not stated", "?", "na", "n/a"}
_STATUS_ORDER = [
    "ELIGIBLE_NOW",
    "ELIGIBLE_ON_DATE",
    "EXCLUDED_LIFE_OR_DEATH",
    "EXCLUDED_MULTIPLE_CASES",
    "INSUFFICIENT_INFO",
    "ERROR",
]


def check_facts_data(
    offences: str, custody_start: str, reference_date: str, first_time: str, other_cases: str
) -> dict:
    """The decision of check_facts as a dict (the one function every tab uses to ask the engine)."""
    return app.check_facts(
        str(offences or ""),
        str(custody_start or ""),
        str(reference_date or ""),
        str(first_time or "unknown"),
        str(other_cases or "unknown"),
    )


def _tri(value: str, column: str) -> str:
    word = " ".join(str(value or "").strip().lower().split())
    if word in _YES:
        return "yes"
    if word in _NO:
        return "no"
    if word in _UNKNOWN:
        return "unknown"
    raise ValueError(f"I could not read '{value.strip()}' in {column}. Write yes or no, or leave it empty.")


def _unknown_sections(offences_text: str) -> list[str]:
    """Sections the offence table does not know and for which no maximum was typed."""
    offences, problems = app.parse_offences(offences_text)
    if problems:
        return []
    bad = []
    for offence in offences:
        years, life = app.lookup(offence)
        if years is None and not life and offence.max_years is None:
            bad.append(f"{offence.code.value} {offence.section}")
    return bad


def _short_reason(out: dict) -> str:
    status = out["status"]
    if status == "INSUFFICIENT_INFO" and out["missing"]:
        text = " ".join(out["missing"])
    elif status.startswith("ELIGIBLE") and out["reasons"]:
        text = out["reasons"][-1]
    elif out["reasons"]:
        text = out["reasons"][0]
    else:
        text = out["title"]
    if out.get("review"):
        text += " A lawyer should review this case."
    return text


def _error_row(number: int, label: str, message: str) -> dict:
    return {
        "row": number, "person": label, "status": "ERROR", "title": "Row error",
        "eligible_from": "", "eligible_from_text": "", "reason": message,
    }


def screen_rows(csv_text: str, max_rows: int = SCREEN_MAX_ROWS) -> dict:
    """Screen a CSV list: one engine decision per row (never stops on a bad row).

    Returns {'error': str|None, 'rows': [...], 'counts': {status: n}, 'total': n, 'truncated': bool,
    'max_rows': n, 'ignored_columns': [...], 'missing_columns': [...]}."""
    import csv
    import io

    text = str(csv_text or "").lstrip("﻿")
    result = {
        "error": None, "rows": [], "counts": {s: 0 for s in _STATUS_ORDER}, "total": 0,
        "truncated": False, "max_rows": max_rows, "ignored_columns": [], "missing_columns": [],
    }
    if not text.strip():
        result["error"] = "Paste the list or choose a .csv file first."
        return result
    first_line = text.lstrip("\r\n").split("\n", 1)[0]
    delimiter = "\t" if "\t" in first_line and "," not in first_line else ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        header = next(r for r in reader if any(c.strip() for c in r))
    except StopIteration:
        result["error"] = "The list has no header line."
        return result
    fields: dict[str, int] = {}
    for idx, name in enumerate(header):
        key = "_".join(name.strip().lower().replace("-", " ").split())
        target = _SCREEN_COLUMNS.get(key)
        if target and target not in fields:
            fields[target] = idx
        elif name.strip():
            result["ignored_columns"].append(name.strip())
    if "offences" not in fields:
        result["error"] = (
            "I could not find an offences column. The first line must name the columns, for example: "
            "person,offences,custody_start,reference_date,first_time_offender,other_pending_cases"
        )
        return result
    result["missing_columns"] = [
        name for name, key in (
            ("custody_start", "custody"), ("reference_date", "reference"),
            ("first_time_offender", "first"), ("other_pending_cases", "other"),
        ) if key not in fields
    ]

    def cell(record: list[str], key: str) -> str:
        idx = fields.get(key)
        return record[idx].strip() if idx is not None and idx < len(record) else ""

    line = reader.line_num
    for record in reader:
        start = line + 1
        line = reader.line_num
        if not any(c.strip() for c in record):
            continue
        if result["total"] >= max_rows:
            result["truncated"] = True
            break
        result["total"] += 1
        label = cell(record, "person") or f"Row {start}"
        try:
            offences_text = cell(record, "offences").replace("|", ";")
            first = _tri(cell(record, "first"), "first_time_offender")
            other = _tri(cell(record, "other"), "other_pending_cases")
            unknown = _unknown_sections(offences_text)
            if unknown:
                names = ", ".join(unknown)
                example = f"{unknown[0]}, 7"
                raise ValueError(
                    f"{names} is not in the checked offence table. Add the maximum years after a "
                    f"comma, for example {example}."
                )
            out = check_facts_data(
                offences_text, cell(record, "custody"), cell(record, "reference"), first, other
            )
            if out.get("error"):
                raise ValueError(out["error"])
            row = {
                "row": start, "person": label, "status": out["status"], "title": out["title"],
                "eligible_from": out["eligible_from"] or "",
                "eligible_from_text": out["eligible_from_text"] or "",
                "reason": _short_reason(out),
            }
        except Exception as exc:  # one bad row must never stop the batch
            row = _error_row(start, label, str(exc) or type(exc).__name__)
        result["counts"][row["status"]] += 1
        result["rows"].append(row)
    if not result["rows"]:
        result["error"] = "The list has a header but no rows."
    return result


def screen_list_json(csv_text: str) -> str:
    return json.dumps(screen_rows(csv_text), ensure_ascii=False)
