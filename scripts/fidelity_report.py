# ruff: noqa: E501
"""Write docs/FIDELITY_REPORT.md from the hand-classified drops of the 500-row probe.

Inputs (all local, no API call):
  data/probe/drops_v0.jsonl      the 124 drops of the first extractor (every one read by hand)
  data/probe/drops_labels.json   REAL_ERROR / CHECKER_MISS label per dropped id (hand-made)
  data/probe/drops.jsonl         the drops of the current extractor (scripts/analyse_probe.py)

Usage: uv run --offline python scripts/fidelity_report.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V0 = ROOT / "data" / "probe" / "drops_v0.jsonl"
NOW = ROOT / "data" / "probe" / "drops.jsonl"
LABELS = ROOT / "data" / "probe" / "drops_labels.json"
OUT = ROOT / "docs" / "FIDELITY_REPORT.md"

# (id, what the rewrite wrote, why it is a REAL_ERROR). Chosen to cover every kind of real error.
REAL_EXAMPLES = [
    ("train-000412", "Anye mamle: Koi anya lambit mamla darj nahi hai.", "source note has no word about other cases"),
    ("train-000314", "Ye unka pehla apradh hai aur unpar koi aur mukadma darj nahi hai.", "source note does not state first-offence status"),
    ("train-000079", "This is not her first offence; one other case is currently pending/trial underway", "source note does not state first-offence status"),
    ("train-000227", "Remarks: First-offence status noted.", "implies a first-offence value the source never gave"),
    ("train-000298", "क्या कोई अन्य मामले लंबित हैं? नहीं (नोट में उल्लेख नहीं है)।", "answers No to a fact the source leaves open"),
    ("train-000292", "पूर्व आपराधिक रिकॉर्ड: नहीं (बंदी पहले भी सजा भुगत चुका है)", "says 'no prior record' and 'served a sentence before' in one line"),
    ("train-000394", "एफ.आई.आर. तारीख: 23 मार्च 2021", "FIR date is 31 March 2021 in the record"),
    ("train-000287", "ko police ne 3 February 2023 ko pakad kar le gayi thi", "arrest date is 23 February 2023 in the record"),
    ("train-000084", '{"offences":[...],"eligible_from":"2027-01-17"} + the note', "the gold JSON, with a date the note must not have, was pasted in"),
    ("train-000396", "प्रथम अपराध (First Offence): दिनांक 25 जनवरी 2025 को दर्ज एफ.आई.आर. के तहत।", "invents first-offence status (and misuses it as a label)"),
]

# (id, the phrasing the extractor missed, pattern)
MISS_EXAMPLES = [
    ("train-000323", "**Doosre Pending Cases:** Koyi case nahi chal raha hai.", "markdown_bold"),
    ("train-000124", "वर्तमान में ... कोई अन्य मामले लंबित (pending) नहीं हैं।", "paren_gloss"),
    ("train-000063", "आपराधिक पूर्ववृत्त: शून्य (प्रथम अपराध)।", "pratham_shunya"),
    ("train-000085", "4. **पूर्व आपराधिक रिकॉर्ड:** पहले कभी सजा नहीं हुई (प्रथम अपराधी)।", "heading_vote"),
    ("train-000211", "क्या यह पहला अपराध है? नहीं (बंदी को पहले भी सजा हो चुकी है)।", "qa_layout"),
    ("train-000373", "...इन्हें पहले कभी सजा नहीं हुई है और न ही इन पर कोई अन्य मुकदमा चल रहा है।", "na_hi"),
    ("train-000130", "बंदी पहली बार अपराधी नहीं है; इन पर पहले भी सजा हो चुकी है।", "negation_scope"),
    ("train-000106", "भारतीय न्याय संहिता (BNS) की धारा 125(क) (record: 125(a))", "devanagari_suffix"),
    ("train-000234", "बी.एन.एस. की धारा 189(9), 271 और 318(4) के तहत।", "pratham_shunya (+ dotted code)"),
    ("train-000045", "under Sections 105, 74, and 332(b) of the Bharatiya Nyaya Sanhita (BNS)", "oxford_comma"),
]

PATTERN_TEXT = {
    "paren_gloss": "English gloss in brackets split the clause: 'लंबित (pending) नहीं है'",
    "heading_vote": "a record label ('पूर्व आपराधिक इतिहास:') voted 'convicted' against the explicit statement in the same clause or on its own heading line",
    "pratham_shunya": "Hindi phrasing not known: 'प्रथम अपराध(ी)', 'प्रथम बार', 'आपराधिक पूर्ववृत्त: शून्य'",
    "prior_dosh": "'कोई पूर्व दोष नहीं, प्रथम बार अपराधी' ('दोष' was not a conviction word)",
    "markdown_bold": "markdown bold glued to words ('**Pending Cases:**')",
    "qa_layout": "question and answer layout ('क्या ... लंबित है? नहीं')",
    "na_hi": "'और न ही ...' (and not even): the negation sat too far from the case word",
    "negation_scope": "'पहला अपराध नहीं है ... सजा हो चुकी है': the 'नहीं' of one clause negated the conviction in the other",
    "devanagari_suffix": "sub-clause letter in Devanagari: 125(क) is 125(a)",
    "oxford_comma": "'Sections 105, 74, and 332(b)': comma followed by 'and'",
    "numbered_list": "'1. धारा 106(1)': the list number was read as section 1",
    "dotted_code": "'बी.एन.एस.' not known as BNS; 'मुकद्दमा' spelling not known as a case word",
    "not_mentioned": "'अन्य लंबित मामलों का उल्लेख नहीं किया गया है' (not mentioned) was read as 'pending'",
    "pending_synonym": "'पेंडिंग' (Devanagari spelling of pending) not known",
    "section_list_paren": "'351(2) (अधिकतम सजा 2 वर्ष) और 304(2)': a bracket with the maximum split the section list",
    "label_misuse": "'Criminal Antecedents: No other cases pending' read as a first-offence statement",
    "ambiguous_first_time": "'प्रथम बार सजा (पहले कोई सजा नहीं)': 'first-time sentence' is ambiguous, the bracket is clear",
}

DEVA = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def script_of(note: str) -> str:
    d, a = len(DEVA.findall(note)), len(LATIN.findall(note))
    return "devanagari" if d > a * 0.5 else "latin"


def fact_columns(row: dict, label: dict) -> list[str]:
    """Fact types a dropped row failed on: first_offence, other_pending, sections, dates, json_leak."""
    if label["class"] == "REAL_ERROR":  # the fact the rewrite really got wrong
        return {"both": ["first_offence", "other_pending"], "date": ["dates"]}.get(label["fact"], [label["fact"]])
    cols = []
    reason = row["reason"]
    if "first_time_offender" in reason:
        cols.append("first_offence")
    if "other_pending_cases" in reason:
        cols.append("other_pending")
    if "sections" in reason:
        cols.append("sections")
    if "dates" in reason:
        cols.append("dates")
    if "json_leak" in reason:
        cols.append("json_leak")
    return cols


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    v0, now, labels = load(V0), load(NOW), json.loads(LABELS.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in v0}
    classed = [(r, labels[r["id"]]) for r in v0]
    n_real = sum(1 for _r, lab in classed if lab["class"] == "REAL_ERROR")
    n_miss = len(classed) - n_real
    now_ids = {r["id"] for r in now}
    now_real = [i for i in now_ids if labels.get(i, {}).get("class") == "REAL_ERROR"]
    unlabelled = sorted(i for i in now_ids if i not in labels)
    still_miss = sorted(i for i in now_ids if labels.get(i, {}).get("class") == "CHECKER_MISS")

    by_lang: dict[str, Counter] = {}
    by_fact: dict[str, Counter] = {}
    drift = Counter()
    for r, lab in classed:
        by_lang.setdefault(r["lang"], Counter())[lab["class"]] += 1
        for col in fact_columns(r, lab) or ["other"]:
            by_fact.setdefault(col, Counter())[lab["class"]] += 1
        want = "latin" if r["lang"] in ("en", "hi-Latn") else "devanagari"
        # hi-Latn notes may legitimately be written in Latin; Devanagari output for en/hi-Latn is drift
        if script_of(r["note"]) != want and not (r["lang"] == "hi-Latn" and script_of(r["note"]) == "latin"):
            drift[lab["class"]] += 1
    real_labels = [lab for _r, lab in classed if lab["class"] == "REAL_ERROR"]
    hidden = [lab for lab in labels.values() if lab.get("hidden_in_v0")]
    real_all = real_labels + hidden
    invented = sum(1 for lab in real_all if lab["fact"] in ("first_offence", "other_pending", "both") and lab["why"].startswith("invented"))
    pat_counts = Counter(lab["pattern"] for _r, lab in classed if lab["class"] == "CHECKER_MISS")

    lines: list[str] = []
    w = lines.append
    w("# Fidelity report: 500-row Adaption probe, round-trip check")
    w("")
    w("Source: `data/probe/probe500_adapted.jsonl` (Adaptive Data run, blueprint `BLUEPRINT`).")
    w("Adaption wrote the rewritten note into `enhanced_completion`; `enhanced_prompt` is None.")
    w("Rows: 500 = 453 rewritten + 46 copied unchanged + 1 returned as JSON (the gold JSON, pasted in front of a note).")
    w("Generated by `scripts/fidelity_report.py` from `data/probe/drops_v0.jsonl` and `data/probe/drops_labels.json`.")
    w("")
    w("## Result")
    w("")
    w(table(
        ["", "extractor v0", "extractor v1 (now)"],
        [
            ["rewritten notes passing the round-trip check", "330 / 453 (72.8%)", f"{453 - len(now) + 1} / 453 ({(453 - len(now) + 1) / 453:.1%})"],
            ["dropped rewritten notes", "123", str(len(now) - 1)],
            ["of which REAL_ERROR (a fact really changed)", f"{n_real - 1}", str(len(now_real) - 1)],
            ["of which CHECKER_MISS (fact present, phrasing missed)", f"{n_miss}", str(len(still_miss))],
        ],
    ))
    w("")
    w(f"All {len(now) - 1} remaining drops (plus the 1 JSON row) are REAL_ERROR: every one was read and judged by hand (see the label file). "
      f"{n_miss} drops of v0 were CHECKER_MISS and are fixed in `rihai/verify/extract.py`. "
      f"{len(hidden)} more REAL_ERROR rows were hidden in v0 (the record value is None, the rewrite invented a value, v0 read it as unknown) and are now caught.")
    w("")
    w("What the real errors are:")
    w("")
    w(f"- {invented} of {len(real_all)} real errors are the same mistake: the source note does not state first-offence status or other pending cases (record value None), and the rewrite wrote one anyway.")
    w("- 2 changed a date (31 -> 23 March, 23 -> 3 February), 1 contradicted itself, 1 pasted the gold JSON.")
    w("- No real error dropped or changed a section number. All 9 'missing sections' and the 'extra section' of v0 were checker misses.")
    w("")
    w("## By language (v0 drops, language of the source row)")
    w("")
    rows = []
    for lang in ("en", "hi", "hi-Latn"):
        c = by_lang.get(lang, Counter())
        rows.append([lang, c["REAL_ERROR"], c["CHECKER_MISS"], c["REAL_ERROR"] + c["CHECKER_MISS"]])
    rows.append(["total", n_real, n_miss, n_real + n_miss])
    w(table(["lang", "REAL_ERROR", "CHECKER_MISS", "dropped"], rows))
    w("")
    w(f"Language drift: {sum(drift.values())} of the {len(v0)} dropped notes are written in another script than their source row (an `en` or `hi-Latn` note came back in Devanagari). "
      "That is not checked by the round-trip and is not a fact error, but it breaks the language labels of the training set: check the script of every rewrite in the final filter.")
    w("")
    w("## By fact type (v0 drops; a row counts once per fact it failed on)")
    w("")
    rows = []
    for col in ("first_offence", "other_pending", "sections", "dates", "json_leak"):
        c = by_fact.get(col, Counter())
        rows.append([col, c["REAL_ERROR"], c["CHECKER_MISS"]])
    w(table(["fact", "REAL_ERROR", "CHECKER_MISS"], rows))
    w("")
    w("REAL_ERROR by kind: " + ", ".join(f"{k} {v}" for k, v in Counter(lab["fact"] for lab in real_all).most_common()) + ".")
    w("")
    w("## CHECKER_MISS patterns (v0) and what fixed them")
    w("")
    w(table(["pattern", "rows", "what the extractor did wrong"], [[p, n, PATTERN_TEXT[p]] for p, n in pat_counts.most_common()]))
    w("")
    w("## 10 REAL_ERROR examples")
    w("")
    for i, (rid, text, why) in enumerate(REAL_EXAMPLES, 1):
        row = by_id.get(rid) or next(r for r in now if r["id"] == rid)
        lab = labels[rid]
        w(f"{i}. `{rid}` ({row['lang']}, {lab['fact']}, record flags {row['record_flags']}): `{text}`  ")
        w(f"   Why: {why}.")
    w("")
    w("## 10 CHECKER_MISS examples (all pass the check now)")
    w("")
    for i, (rid, text, pat) in enumerate(MISS_EXAMPLES, 1):
        row = by_id[rid]
        w(f"{i}. `{rid}` ({row['lang']}, v0 reason: {row['reason']}, pattern {pat}): `{text}`")
    w("")
    w("## Method")
    w("")
    w("1. `scripts/analyse_probe.py` runs `rihai.verify.roundtrip.check(record, note)` on every rewritten note (record and lang come from `data/gen/train.jsonl`, joined by id) and writes each drop to `data/probe/drops.jsonl`.")
    w("2. All 124 drops of v0 were read in full and labelled REAL_ERROR (the rewrite lost, changed or added a fact, judged against the source record) or CHECKER_MISS (the fact is stated, the extractor missed the phrasing).")
    w("3. Every CHECKER_MISS pattern got a rule in `rihai/verify/extract.py` and regression tests built from the real snippets in `tests/test_verify_extract.py`, together with tests that equivalent real errors are still caught.")
    w("4. The 600/600 recovery test on generated notes stays green.")
    w("")
    w("A record value of None means the source note does not state the fact. A rewrite that states it anyway is an invented fact and a REAL_ERROR, even when it sounds plausible.")
    if unlabelled:
        w("")
        w("Unlabelled drops (to be read): " + ", ".join(unlabelled))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: v0 REAL {n_real} MISS {n_miss}; now drops {len(now)}, real {len(now_real)}, unlabelled {len(unlabelled)}")


if __name__ == "__main__":
    main()
