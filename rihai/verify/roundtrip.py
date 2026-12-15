"""Round-trip verifier: does a rewritten case note still state exactly the record's facts?

Adaption's Adaptive Data rewrites each note into a more natural one. A rewrite may drop, change or
add a fact, and then the gold label (computed from the record) would no longer match the text.
`check` re-extracts the facts from the rewritten text (rihai.verify.extract) and compares them with
the record. `filter_file` runs it over an adapted export file and splits the rows into kept and
dropped, after joining each adapted row back to the source row it came from.

Rules (all must hold for ok=True):
  * every section of the record appears, with the right code (BNS / IPC)
  * no section appears that the record does not have
  * custody_start, fir_date and reference_date appear when the record has them
  * no date appears that is not one of the record's dates
  * first-time-offender and other-pending-cases signals agree with the record. "unknown" is only
    accepted when the record value is None; a stated value for a None record fact is also a
    mismatch (the rewrite invented a fact)
  * when `lang` is given, the note is written in the script of that language: Devanagari for hi and
    mr, Latin for en and hi-Latn (reason `script_mismatch`)

Distractors: a row may carry true but irrelevant facts (a next hearing date, a co-accused with its
sections, an old case ...), listed in its metadata. Their sections and dates are passed as
`allowed_extra_sections` / `allowed_extra_dates` and are then not "extra"; they may also be absent
(a rewrite may drop a distractor). Any other extra section or date still fails.

Distractor binding: when the row's distractors themselves are passed (`distractors=`, done by
`filter_file`), a distractor date or section is only accepted where it is still written as that
distractor. A distractor date must sit in a clause with a cue word of its kind (hearing, bail,
remand, chargesheet), and a distractor section in a sentence with a co-accused cue (or the
co-accused's name) or an old-case cue (or its year). Otherwise the rewrite has moved it onto a
record fact (custody date swapped with the bail date, a co-accused section put on the accused) and
the row fails with `distractor_misplaced`, even though the sets of dates and sections still match.

Dates are matched as dates (any written format), so "14.03.2024" and "चौदह मार्च 2024" both count.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rihai.schema import CaseRecord
from rihai.verify.extract import (
    _find_dates,
    _find_sections,
    _strip_layout,
    extract,
    normalise,
    normalise_section,
    note_text,
)

_SIGNAL = {True: "yes", False: "no", None: "unknown"}

# script a note of each language must be written in
EXPECTED_SCRIPT = {"en": "latin", "hi-Latn": "latin", "hi": "devanagari", "mr": "devanagari"}


def dominant_script(text: str) -> str:
    """"devanagari" or "latin" (more letters), "mixed" on a tie, "" if there are no letters."""
    deva = latin = 0
    for ch in text:
        if "\u0900" <= ch <= "\u097f":
            if not ch.isdigit() and ch not in "\u0964\u0965":
                deva += 1
        elif ch.isascii() and ch.isalpha():
            latin += 1
    if not deva and not latin:
        return ""
    if deva == latin:
        return "mixed"
    return "devanagari" if deva > latin else "latin"


@dataclass
class RoundTripResult:
    ok: bool
    missing_sections: list[str] = field(default_factory=list)
    extra_sections: list[str] = field(default_factory=list)
    missing_dates: list[str] = field(default_factory=list)
    extra_dates: list[str] = field(default_factory=list)
    flag_mismatches: list[str] = field(default_factory=list)
    script_mismatch: str = ""  # "expected devanagari, text is latin"; "" when fine or unchecked
    misplaced: list[str] = field(default_factory=list)  # distractor values moved onto a fact
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def categories(self) -> list[str]:
        """Drop-reason categories, one per failed rule."""
        out = []
        if self.missing_sections:
            out.append("missing_sections")
        if self.extra_sections:
            out.append("extra_sections")
        if self.missing_dates:
            out.append("missing_dates")
        if self.extra_dates:
            out.append("extra_dates")
        if self.flag_mismatches:
            out.append("flag_mismatch")
        if self.script_mismatch:
            out.append("script_mismatch")
        if self.misplaced:
            out.append("distractor_misplaced")
        return out


def _fmt_pair(pair: tuple[str, str]) -> str:
    return f"{pair[0]} {pair[1]}"


def _as_date(value: dt.date | str) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(value)


def _as_section(value: tuple[str, str] | str) -> tuple[str, str]:
    """('IPC', '323') or 'IPC 323' -> ('IPC', '323') in the extractor's form."""
    code, section = value.split(None, 1) if isinstance(value, str) else value
    return code.upper(), normalise_section(section)


def allowed_from_meta(
    distractors: Iterable[Mapping[str, Any]] | None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """(sections, ISO dates) that a row's `meta["distractors"]` lets a note contain."""
    sections: list[tuple[str, str]] = []
    dates: list[str] = []
    for d in distractors or ():
        sections.extend((str(c), str(s)) for c, s in d.get("sections") or ())
        if d.get("date"):
            dates.append(str(d["date"]))
    return sections, dates


# --------------------------------------------------------------------------- distractor binding

# Cue words per distractor kind, on normalise()d text (lower case, nukta removed). They cover the
# train and test wordings and common paraphrases. Generic words that also label a record fact
# ("date", "case", "court", "tareekh", "jail") are deliberately absent.
_CUES: dict[str, re.Pattern[str]] = {
    kind: re.compile(pattern)
    for kind, pattern in {
        "next_hearing": r"hearing|listed|posted|appearance|next\s+date|sunwai|sunvai|sunavai"
        r"|peshi|pesi|agli|agla|अगली|अगला|सुनवाई|पेशी|सुनावणी|पुढील|पुढची",
        "bail_rejected": r"bail|zamanat|jamanat|zamaanat|जमानत|ज़मानत|जामीन|reject|refus|declin"
        r"|dismiss|khaarij|kharij|khaaraj|radd|nakaar|nakar|inkar|inkaar|mana\s+kar|खारिज|इनकार"
        r"|ठुकरा|अस्वीकार|फेटाळ|नाकार",
        "remand_extended": r"remand|रिमांड|extend|renew|badh|बढ|maiyaad|miyaad|muddat|मुदत|वाढव"
        r"|कोठडी|avadhi|अवधि|मियाद",
        "chargesheet": r"charge[\s-]?sheet|final\s+(?:police\s+)?report|police\s+report"
        r"|आरोप\s*पत्र|चार्जशीट|aa?rop\s*patra|पुलिस\s+रिपोर्ट|आरोपपत्र",
        "co_accused": r"co[\s-]?accused|another\s+accused|other\s+accused|also\s+named"
        r"|सह[\s-]?(?:अभियुक्त|आरोपी)|सहआरोपी|saath|sath\s+ke|sah[\s-]?aa?ropi|aur\s+aa?ropi"
        r"|और\s+अभियुक्त|आणखी|naamzad|namzad|नामजद|साथी|साथ",
        "old_case": r"\bold\b|earlier\s+case|closed|purana|purani|puraana|पुराना|पुराने|पुरानी|जुना"
        r"|acquit|discharg|\bbari\b|बरी|aa?ropmukt|aa?ropon\s+se\s+mukt|doshmukt|दोषमुक्त|आरोपमुक्त"
        r"|आरोपों\s+से\s+मुक्त|nipta|निपटा|निर्दोष|disposed|ended",
    }.items()
}
_SENTENCE_RE = re.compile(r"[\n;।!?]+|(?<!\bsec)(?<!\bsecs)(?<!\bno)(?<!u/s)(?<!\bss)\.(?=\s|$)")
_CLAUSE_RE = re.compile(
    r"(?<!\S)(?:and|but|while|whereas|aur|lekin|magar|jabki|और|लेकिन|मगर|जबकि|तथा|आणि)(?!\S)"
)


def _name_words(d: Mapping[str, Any]) -> list[str]:
    words = []
    for name in (d.get("name_roman"), d.get("name_deva")):
        if name:
            words.extend(w for w in normalise(str(name)).split() if len(w) >= 3)
    return words


def _has_cue(kind: str, text: str, d: Mapping[str, Any]) -> bool:
    if _CUES[kind].search(text):
        return True
    if kind == "co_accused":
        return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text) for w in _name_words(d))
    if kind == "old_case" and d.get("year"):
        return re.search(rf"(?<!\d){d['year']}(?!\d)", text) is not None
    return False


def misplaced_distractors(text: str, distractors: Iterable[Mapping[str, Any]]) -> list[str]:
    """Distractor dates and sections of `text` that are no longer written as that distractor.

    A date belongs to the clause it is written in, a section to its sentence. A value that occurs
    only where its kind's cue is absent has been moved onto a record fact. Values the extractor
    cannot place (not found in any single sentence) are not reported: the set check covers them.
    """
    items = list(distractors or ())
    if not items:
        return []
    tags: dict[str, dt.date] = {}
    _dates, masked = _find_dates(_strip_layout(normalise(text)), tags)
    sentences = [s for s in _SENTENCE_RE.split(masked) if s and s.strip()]
    problems: list[str] = []
    for d in items:
        kind = str(d.get("kind"))
        if kind not in _CUES:
            continue
        if d.get("date"):
            want = _as_date(d["date"])
            seen = good = False
            for sentence in sentences:
                for clause in _CLAUSE_RE.split(sentence):
                    if any(tags[t] == want for t in tags if t in clause):
                        seen = True
                        good = good or _has_cue(kind, clause, d)
            if seen and not good:
                problems.append(f"{kind} date {want.isoformat()}")
        for code, section in d.get("sections") or ():
            want_sec = normalise_section(str(section))
            seen = good = False
            for sentence in sentences:
                if any(s == want_sec for _c, s in _find_sections(sentence)):
                    seen = True
                    good = good or _has_cue(kind, sentence, d)
            if seen and not good:
                problems.append(f"{kind} section {code} {section}")
    return problems


def check(
    record: CaseRecord,
    text: str,
    *,
    allowed_extra_sections: Iterable[tuple[str, str] | str] = (),
    allowed_extra_dates: Iterable[dt.date | str] = (),
    lang: str | None = None,
    distractors: Iterable[Mapping[str, Any]] | None = None,
) -> RoundTripResult:
    """Compare the facts stated in `text` (the note only) with `record`.

    `allowed_extra_sections` / `allowed_extra_dates` are the sections and dates of the row's
    distractors: they may appear without failing the check. `distractors` (the row's
    `meta["distractors"]`) adds their sections and dates to the allowed ones AND checks that each
    is still written as its distractor (see misplaced_distractors). `lang` (en, hi, hi-Latn, mr),
    when given, also checks the script of the note.
    """
    distractors = list(distractors or ())
    meta_sections, meta_dates = allowed_from_meta(distractors)
    got = extract(text)
    ok_sections = {_as_section(x) for x in (*allowed_extra_sections, *meta_sections)}
    ok_dates = {_as_date(x) for x in (*allowed_extra_dates, *meta_dates)}
    misplaced = misplaced_distractors(text, distractors)
    want_pairs = {(o.code.value, normalise_section(o.section)) for o in record.offences}
    want_dates = {
        d for d in (record.custody_start, record.fir_date, record.reference_date) if d is not None
    }
    missing_sections = sorted(want_pairs - got.sections)
    extra_sections = sorted(got.sections - want_pairs - ok_sections)
    missing_dates = sorted(want_dates - got.dates)
    extra_dates = sorted(got.dates - want_dates - ok_dates)

    mismatches = []
    for name, want, seen in (
        ("first_time_offender", record.first_time_offender, got.first_offence),
        ("other_pending_cases", record.other_pending_cases, got.other_cases),
    ):
        if _SIGNAL[want] != seen:
            mismatches.append(f"{name}: record={_SIGNAL[want]} text={seen}")

    script_problem = ""
    expected = EXPECTED_SCRIPT.get(lang or "")
    if expected is not None:
        actual = dominant_script(text)
        if actual and actual != expected:
            script_problem = f"expected {expected}, text is {actual}"

    result = RoundTripResult(
        ok=not (
            missing_sections
            or extra_sections
            or missing_dates
            or extra_dates
            or mismatches
            or script_problem
            or misplaced
        ),
        missing_sections=[_fmt_pair(p) for p in missing_sections],
        extra_sections=[_fmt_pair(p) for p in extra_sections],
        missing_dates=[d.isoformat() for d in missing_dates],
        extra_dates=[d.isoformat() for d in extra_dates],
        flag_mismatches=mismatches,
        script_mismatch=script_problem,
        misplaced=misplaced,
    )
    parts = []
    for label, items in (
        ("missing sections", result.missing_sections),
        ("extra sections", result.extra_sections),
        ("missing dates", result.missing_dates),
        ("extra dates", result.extra_dates),
        ("flags", result.flag_mismatches),
        ("distractor misplaced", result.misplaced),
    ):
        if items:
            parts.append(f"{label}: {', '.join(items)}")
    if script_problem:
        parts.append(f"script_mismatch: {script_problem}")
    result.reason = "; ".join(parts)
    return result


# --------------------------------------------------------------------------- file filter

ENHANCED_PROMPT_COLS = ("enhanced_prompt", "prompt")
ORIGINAL_PROMPT_COLS = ("original_prompt", "prompt")
ENHANCED_COMPLETION_COLS = ("enhanced_completion", "completion")
ID_COLS = ("id", "row_id", "source_id")


def read_rows(path: Path | str) -> list[dict[str, Any]]:
    """Rows of a .jsonl or .csv file."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return [dict(r) for r in csv.DictReader(handle)]
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _first_col(row: dict[str, Any], candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in row:
            return col
    return None


class _SourceIndex:
    """Lookup of source rows by id, by prompt text and by case-note text."""

    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows
        self.by_id = {r["id"]: r for r in rows if "id" in r}
        self.by_prompt: dict[str, dict[str, Any]] = {}
        self.by_text: dict[str, dict[str, Any]] = {}
        for r in rows:
            if isinstance(r.get("prompt"), str):
                self.by_prompt.setdefault(r["prompt"], r)
                self.by_prompt.setdefault(r["prompt"].strip(), r)
            if isinstance(r.get("text"), str):
                self.by_text.setdefault(r["text"], r)
                self.by_text.setdefault(r["text"].strip(), r)

    def join(
        self, row: dict[str, Any], original_cols: tuple[str, ...]
    ) -> tuple[dict[str, Any] | None, str]:
        """(source row, how it was found: id / prompt / text / note_text / none)."""
        for col in ID_COLS:
            value = row.get(col)
            if isinstance(value, str) and value in self.by_id:
                return self.by_id[value], "id"
        for col in original_cols:
            original = row.get(col)
            if not isinstance(original, str):
                continue
            for how, hit in (
                ("prompt", self.by_prompt.get(original) or self.by_prompt.get(original.strip())),
                ("text", self.by_text.get(original) or self.by_text.get(original.strip())),
                ("note_text", self.by_text.get(note_text(original))),
            ):
                if hit is not None:
                    return hit, how
        return None, "none"


def filter_file(
    adapted_jsonl: Path | str,
    source_jsonl: Path | str,
    out_ok: Path | str,
    out_dropped: Path | str,
    summary_path: Path | str | None = None,
    *,
    enhanced_prompt_cols: tuple[str, ...] = ENHANCED_PROMPT_COLS,
    original_prompt_cols: tuple[str, ...] = ORIGINAL_PROMPT_COLS,
    enhanced_completion_cols: tuple[str, ...] = ENHANCED_COMPLETION_COLS,
    require_same_completion: bool = True,
) -> dict[str, Any]:
    """Verify an adapted export against its source file; write kept rows, dropped rows, a summary.

    Join: by `id` when the adapted row kept it (and it is a source id), else by exact match of the
    original prompt column to the source `prompt`, `text`, or the case note inside the prompt.
    The enhanced prompt is checked with `check` on its case-note part. The enhanced completion must
    equal the source gold completion string exactly (reported as completion_changed and, unless
    require_same_completion=False, a reason to drop). A row that cannot be joined is dropped as
    `unjoined`. Kept rows are the adapted row plus `source_id` and `verify`; dropped rows carry the
    result of the check under `verify`. The summary JSON (default: next to out_ok) holds counts and
    drop reasons.
    """
    adapted = read_rows(adapted_jsonl)
    source = _SourceIndex(read_rows(source_jsonl))
    out_ok, out_dropped = Path(out_ok), Path(out_dropped)
    summary_file = (
        Path(summary_path)
        if summary_path is not None
        else out_ok.with_name(out_ok.stem + ".summary.json")
    )

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    joined_by: Counter[str] = Counter()
    per_lang: dict[str, Counter[str]] = {}
    seen_ids: Counter[str] = Counter()
    completion_checked = completion_changed = 0

    for row in adapted:
        src, how = source.join(row, original_prompt_cols)
        joined_by[how] += 1
        if src is None:
            reasons["unjoined"] += 1
            dropped.append(
                {**row, "source_id": None, "verify": {"ok": False, "reason": "unjoined"}}
            )
            continue
        seen_ids[src["id"]] += 1
        stats = per_lang.setdefault(src.get("lang", "?"), Counter())
        stats["n"] += 1

        prompt_col = _first_col(row, enhanced_prompt_cols)
        prompt = row.get(prompt_col) if prompt_col else None
        if not isinstance(prompt, str) or not prompt.strip():
            result = RoundTripResult(ok=False, reason="empty enhanced prompt")
            cats = ["empty_prompt"]
        else:
            result = check(
                CaseRecord.model_validate(src["record"]),
                note_text(prompt),
                lang=src.get("lang"),
                distractors=(src.get("meta") or {}).get("distractors"),
            )
            cats = result.categories()

        verify = result.to_dict()
        comp_col = _first_col(row, enhanced_completion_cols)
        if comp_col is not None and "completion" in src:
            completion_checked += 1
            changed = row.get(comp_col) != src["completion"]
            verify["completion_changed"] = changed
            if changed:
                completion_changed += 1
                if require_same_completion:
                    cats.append("completion_changed")
        verify["ok"] = not cats
        if cats and not verify["reason"]:
            verify["reason"] = ", ".join(cats)

        out_row = {**row, "source_id": src["id"], "verify": verify}
        if cats:
            dropped.append(out_row)
            stats["dropped"] += 1
            for cat in cats:
                reasons[cat] += 1
        else:
            kept.append(out_row)
            stats["ok"] += 1

    _write_jsonl(out_ok, kept)
    _write_jsonl(out_dropped, dropped)
    summary = {
        "n_source": len(source.rows),
        "n_adapted": len(adapted),
        "n_ok": len(kept),
        "n_dropped": len(dropped),
        "ok_rate": round(len(kept) / len(adapted), 4) if adapted else None,
        "drop_reasons": dict(reasons),
        "joined_by": dict(joined_by),
        "duplicate_joins": sum(1 for n in seen_ids.values() if n > 1),
        "source_rows_without_adapted": len(source.rows) - len(seen_ids),
        "completion_checked": completion_checked,
        "completion_changed": completion_changed,
        "per_lang": {k: dict(v) for k, v in sorted(per_lang.items())},
        "files": {"ok": str(out_ok), "dropped": str(out_dropped)},
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
