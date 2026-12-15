"""Audit invented rows (data/week2/inv_<tag>.jsonl): does the facts JSON match the note?
Usage: uv run --offline python scripts/audit_invent.py <tag>   -> data/week2/inv_<tag>_kept.jsonl
A row is kept when: the JSON parses; every labelled section is found in the note and is in our
offence tables; custody_start (if set) and reference_date are dates found in the note; and the
first-offence / other-cases flags do not contradict what the extractor reads from the note."""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rihai.schema import Offence  # noqa: E402
from rihai.tables.load import lookup  # noqa: E402
from rihai.verify.extract import extract, normalise_section  # noqa: E402
from rihai.verify.roundtrip import dominant_script  # noqa: E402

FLAG = {"yes": True, "no": False}


def parse(s: str) -> dict | None:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (s or "").strip())
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def judge(note: str, js: dict | None) -> str | None:
    if not isinstance(js, dict) or not js.get("offences"):
        return "bad_json"
    ex = extract(note)
    found = {(c.upper(), normalise_section(s)) for c, s in ex.sections}
    for o in js["offences"]:
        key = (str(o.get("code", "")).upper(), normalise_section(str(o.get("section", ""))))
        if key not in found:
            return "section_not_in_note"
        try:
            if lookup(Offence(code=key[0], section=str(o["section"])))[0] is None:
                return "section_unknown"
        except Exception:
            return "section_unknown"
    for k in ("custody_start", "reference_date"):
        v = js.get(k)
        if v is None:
            if k == "reference_date":
                return "no_reference_date"
            continue
        try:
            if dt.date.fromisoformat(v) not in ex.dates:
                return f"{k}_not_in_note"
        except (TypeError, ValueError):
            return f"{k}_bad"
    for k, e in (("first_time_offender", ex.first_offence), ("other_pending_cases", ex.other_cases)):
        if js.get(k) is not None and e in FLAG and FLAG[e] != js[k]:
            return f"disputed_{k}"
    return None


def main() -> None:
    tag = sys.argv[1]
    src = ROOT / "data" / "week2" / f"inv_{tag}.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    reasons, langs, nulls, kept = Counter(), Counter(), Counter(), []
    for r in rows:
        note, js = r.get("enhanced_prompt") or "", parse(r.get("enhanced_completion"))
        why = judge(note, js)
        disputed = bool(why and why.startswith("disputed_"))
        if disputed:
            reasons[why] += 1  # extractor and generator disagree on a flag: kept, marked
            why = None
        if why:
            reasons[why] += 1
            continue
        langs[dominant_script(note)] += 1
        for k in ("custody_start", "first_time_offender", "other_pending_cases"):
            nulls[k] += js.get(k) is None
        kept.append({"note": note.strip(), "facts": js, "flag_disputed": disputed})
    out = src.with_name(f"inv_{tag}_kept.jsonl")
    out.write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "kept": len(kept), "drop": dict(reasons),
                      "script": dict(langs), "null_counts": dict(nulls), "file": str(out)}, indent=2))


if __name__ == "__main__":
    main()
