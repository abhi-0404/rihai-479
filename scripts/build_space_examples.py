"""Build space/examples.json: the worked examples shown in the demo Space.

Every entry is a real model output, nothing is made up:
  * 5 demo notes: the facts the model read are taken from runs/kaggle_nb/out/stdout.txt (the
    Kaggle run of notebooks/kaggle_rihai479_demo.ipynb).
  * 5 hard notes (messy3): the model's raw JSON is taken from
    runs/eval/qwen3.5-4b__v2inv/zero_shot/messy3/predictions.jsonl and the note and answer key from
    data/bench_messy3/messy3.jsonl. Two of them are notes the model got wrong, labelled as such.

The rule-engine decision is computed here with the same code the Space runs (space/app.py), and
for the 5 demo notes it is checked against the decision printed in stdout.txt.

Run: uv run --offline python scripts/build_space_examples.py
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
STDOUT = ROOT / "runs" / "kaggle_nb" / "out" / "stdout.txt"
PREDICTIONS = (
    ROOT / "runs" / "eval" / "qwen3.5-4b__v2inv" / "zero_shot" / "messy3" / "predictions.jsonl"
)
MESSY3 = ROOT / "data" / "bench_messy3" / "messy3.jsonl"
OUT = SPACE / "examples.json"

LANG_NAMES = {"en": "English", "hi": "Hindi", "hi-Latn": "Roman Hindi", "mr": "Marathi"}

# Which hard notes to show, and what to tell the reader about each.
MESSY3_PICKS = {
    "messy3-0049": "A long, rambling phone message in English. The model found every fact, "
    "including the arrest date, which is only written as a day in the middle of the story.",
    "messy3-0076": "A lawyer's diary in Marathi with a corrected arrest date. The model used the "
    "corrected date (31 Jan 2026) and read the offence and the prior record correctly.",
    "messy3-0005": "Two offences in one case, written in Roman Hindi. The arrest date is only "
    "given as 'two days before' the first court date; the model worked it out.",
    "messy3-0002": "The note says plainly that nothing else is running against him, but the "
    "model wrote 'not stated' for other cases. The engine then asked for more information "
    "instead of giving a date. It abstained rather than guessed, but the answer is still wrong.",
    "messy3-0103": "The note writes only 'DOA 28.02.2026' (date of arrest). The model did not "
    "recognise it as the arrest date, left the custody start empty, and so the engine asked for "
    "more information instead of giving a date. Wrong, but it did not invent a date.",
}

DEMO_TITLES = {
    "demo-04": "Roman Hindi form, eligible on a date",
    "demo-05": "English form, life imprisonment offence",
    "demo-08": "English message, arrest date missing",
    "demo-02": "Hindi message, eligible now",
    "demo-07": "Roman Hindi form, another case pending",
}
DEMO_COMMENTS = {
    "demo-04": "One day short of a year in custody: the date is one day away.",
    "demo-05": "A life or death offence is not covered by Section 479, whatever the dates.",
    "demo-08": "The note gives no arrest date, so the right answer is 'not enough information'.",
    "demo-02": "Held for 366 days; the half-of-two-years mark of 365 days has passed.",
    "demo-07": "Another pending case rules the person out under Section 479(2).",
}
MESSY3_TITLES = {
    "messy3-0049": "Hard note: rambling phone message (English)",
    "messy3-0076": "Hard note: lawyer's diary (Marathi)",
    "messy3-0005": "Hard note: two offences (Roman Hindi)",
    "messy3-0002": "Hard note, model got it wrong: a missed 'no other case' (English)",
    "messy3-0103": "Hard note, model got it wrong: a missed arrest date (Hindi)",
}


def load_app():
    """Import space/app.py without gradio (it imports gradio only inside build_ui)."""
    spec = importlib.util.spec_from_file_location("space_app", SPACE / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["space_app"] = module
    spec.loader.exec_module(module)
    return module


def parse_stdout(text: str) -> list[dict]:
    """The demo blocks of the Kaggle notebook output."""
    blocks = re.split(r"^={70,}\s*$", text, flags=re.MULTILINE)
    out = []
    for block in blocks:
        block = block.strip("\n")
        head = re.match(r"^(demo-\d+): (.+)$", block.split("\n", 1)[0])
        if not head:
            continue
        parts = re.split(r"^-{70,}\s*$", block, flags=re.MULTILINE)
        note = parts[1].strip("\n")
        rest = parts[2]

        def field(name: str, rest: str = rest) -> str:
            match = re.search(rf"^\s*{re.escape(name)}:\s*(.*)$", rest, flags=re.MULTILINE)
            return match.group(1).strip()

        offences = [{"code": c, "section": s} for c, s in ast.literal_eval(field("offences"))]
        facts = {
            "offences": offences,
            "custody_start": None if field("custody start") == "None" else field("custody start"),
            "reference_date": field("reference date"),
            "first_time_offender": ast.literal_eval(field("first-time offender")),
            "other_pending_cases": ast.literal_eval(field("other pending cases")),
            "missing_facts": ast.literal_eval(field("facts it says are missing")),
        }
        printed_status = re.search(r"^Decision: .*\((\w+)\)$", rest, flags=re.MULTILINE).group(1)
        printed_date = re.search(r"^Eligible from: .*\((\d{4}-\d{2}-\d{2})\)$", rest, flags=re.M)
        key = re.search(r"^Answer key: (\w+) ?(\S*)$", rest, flags=re.MULTILINE)
        out.append(
            {
                "id": head.group(1),
                "label": head.group(2),
                "note": note,
                "facts": facts,
                "printed_status": printed_status,
                "printed_date": printed_date.group(1) if printed_date else None,
                "key_status": key.group(1),
                "key_date": key.group(2) or None,
                "matched": "MATCH" in rest.split("Answer key:")[1],
            }
        )
    return out


def language_from_label(label: str) -> str:
    for name in ("Roman Hindi", "Hindi", "Marathi", "English"):
        if label.startswith(name):
            return name
    return "English"


def answer_key(app, status: str, eligible_from: str | None) -> dict:
    return {
        "status": status,
        "title": app.STATUS_TITLE[app.Status(status)],
        "eligible_from": eligible_from,
        "eligible_from_text": _nice_date(eligible_from),
    }


def _nice_date(iso: str | None) -> str | None:
    if not iso:
        return None
    import datetime as dt

    return f"{dt.date.fromisoformat(iso):%d %b %Y}"


def build() -> dict:
    app = load_app()
    examples = []

    for demo in parse_stdout(STDOUT.read_text(encoding="utf-8")):
        decision = app.decide_facts(demo["facts"])
        assert decision["error"] is None, demo["id"]
        # Same answer as the notebook printed? (It used the same engine.)
        assert decision["status"] == demo["printed_status"], demo["id"]
        assert decision["eligible_from"] == demo["printed_date"], demo["id"]
        key = answer_key(app, demo["key_status"], demo["key_date"])
        matches = demo["matched"] and decision["status"] == key["status"]
        examples.append(
            {
                "id": demo["id"],
                "title": DEMO_TITLES[demo["id"]],
                "language": language_from_label(demo["label"]),
                "source": "kaggle_demo",
                "source_text": "the demo notes of the Kaggle notebook, read by the full model "
                "on a GPU.",
                "note": demo["note"],
                "facts": demo["facts"],
                "raw_model_output": None,
                "decision": decision,
                "answer_key": key,
                "matches": matches,
                "comment": DEMO_COMMENTS[demo["id"]],
            }
        )

    notes = {}
    for line in MESSY3.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            notes[row["id"]] = row
    raws = {}
    for line in PREDICTIONS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            raws[row["id"]] = row["raw"]

    for nid, comment in MESSY3_PICKS.items():
        row = notes[nid]
        raw = raws[nid]
        parsed, error = app.parse_model_output(raw)
        assert parsed is not None, (nid, error)
        facts = {
            "offences": [
                {
                    "code": o.code.value,
                    "section": o.section,
                    "max_years": o.max_years,
                    "life_or_death": o.life_or_death,
                }
                for o in parsed.offences
            ],
            "custody_start": str(parsed.custody_start) if parsed.custody_start else None,
            "reference_date": str(parsed.reference_date),
            "first_time_offender": parsed.first_time_offender,
            "other_pending_cases": parsed.other_pending_cases,
            "missing_facts": [m.value for m in parsed.missing_facts],
        }
        decision = app.decide_facts(facts)
        assert decision["error"] is None, nid
        key = answer_key(app, row["verdict"]["status"], row["verdict"]["eligible_from"])
        matches = (
            decision["status"] == key["status"]
            and decision["eligible_from"] == key["eligible_from"]
        )
        examples.append(
            {
                "id": nid,
                "title": MESSY3_TITLES[nid],
                "language": LANG_NAMES[row["lang"]],
                "source": "messy3",
                "source_text": "one of the 114 hardest test notes (messy, long, written in "
                "everyday styles). Facts are the saved output of the trained model.",
                "note": row["text"],
                "facts": facts,
                "raw_model_output": raw,
                "decision": decision,
                "answer_key": key,
                "matches": matches,
                "comment": comment,
            }
        )

    # How the model did on all 114 hard notes, with the same engine (honest context for the tab).
    right = 0
    total = 0
    for nid, row in notes.items():
        parsed, _ = app.parse_model_output(raws[nid])
        total += 1
        if parsed is None:
            continue
        from rihai.eval.pipeline import run_pipeline

        result = run_pipeline(parsed)
        if result.verdict is not None and result.verdict.status.value == row["verdict"]["status"]:
            right += 1
    about = {
        "hard_notes_total": total,
        "hard_notes_right_decision": right,
        "hard_notes_sentence": (
            f"On the {total} hardest test notes the trained model plus the engine reached the "
            f"right decision on {right} ({right / total:.0%}). Two of the examples below are notes "
            "the model got wrong, shown on purpose to be honest about it."
        ),
    }
    return {"about": about, "examples": examples}


def main() -> None:
    data = build()
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    wrong = [e["id"] for e in data["examples"] if not e["matches"]]
    print(
        f"wrote {OUT} with {len(data['examples'])} examples; not matching the answer key: {wrong}"
    )
    print(data["about"]["hard_notes_sentence"])


if __name__ == "__main__":
    main()
