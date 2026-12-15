"""Regex-only baseline: "why not just regex?" (plan section 0.2, review item M2).

No model. The deterministic extractor rihai.verify.extract reads sections, dates and the two
yes/no signals from the note; this module assigns the dates to roles by the words around them
(arrest or custody date, FIR date, today's date), and builds the ModelOutput. The offence table
fills max_years and the rule engine produces the status. Because the status is the engine's, the
baseline's R and P numbers are identical by construction; E measures the extraction itself.

Limits, by design: the max term stated in a note is not read (the table supplies it), and a note
whose roles cannot be told apart gets a null custody date (listed as missing, never guessed).
If today's date cannot be found the output is empty (scored as invalid).
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rihai.eval.pipeline import default_engine
from rihai.eval.score import note_of, read_jsonl, write_jsonl
from rihai.gen.prompt import output_to_json
from rihai.rules.bnss479 import Section479Engine
from rihai.schema import CaseRecord, Code, ModelOutput, Offence
from rihai.tables.load import lookup, normalize_section
from rihai.verify.extract import _find_dates, extract, normalise

_SENTENCE_SPLIT = re.compile(r"[\n;।]+|(?<=[a-zऀ-ॿ])\.\s+|(?<=\d)\.\s+(?=[A-Za-zऀ-ॿ])")

_CUSTODY_WORDS = re.compile(
    r"arrest|custody|detain|incarcerat|jail|prison|remand|lock(?:ed)?[- ]?up|taken\s+in"
    r"|giraft|girft|hirasat|hirasaat|hiraasat|bandi|pakda|pakad|jel\b"
    r"|गिरफ्तार|गिरफ़्तार|हिरासत|जेल|बंद|पकड़|पकड|कस्टडी|अभिरक्षा"
)
_FIR_WORDS = re.compile(
    r"\bfir\b|registered|report\s+(?:was\s+)?(?:filed|lodged)|darj|दर्ज|एफ़?आईआर|रिपोर्ट"
)
_TODAY_WORDS = re.compile(
    r"today|aaj|\bas\s+on\b|as\s+of|date\s+of\s+this|this\s+extract|extract\s+date|current\s+date"
    r"|आज|वर्तमान|तारीख़?\s+आज|वर्तमान\s+तिथि"
)


def _sentences(norm: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(norm) if s and s.strip()]


def classify_dates(text: str) -> dict[str, dt.date | None]:
    """Roles of the dates in a note: custody, fir, today. Unlabelled single dates are ignored."""
    norm = normalise(text)
    custody: set[dt.date] = set()
    fir: set[dt.date] = set()
    today: set[dt.date] = set()
    for sentence in _sentences(norm):
        dates, _ = _find_dates(sentence)
        if not dates:
            continue
        if _FIR_WORDS.search(sentence) and not _CUSTODY_WORDS.search(sentence):
            fir |= dates
        elif _CUSTODY_WORDS.search(sentence):
            custody |= dates
        elif _TODAY_WORDS.search(sentence):
            today |= dates
        elif _FIR_WORDS.search(sentence):
            fir |= dates
    all_dates = extract(text).dates

    def one(found: set[dt.date]) -> dt.date | None:
        return next(iter(found)) if len(found) == 1 else None

    ref = one(today)
    if ref is None and all_dates:
        # No labelled "today": the latest date written is the best guess.
        ref = max(all_dates)
    return {"custody": one(custody), "fir": one(fir), "today": ref}


def extract_output(text: str, engine: Section479Engine | None = None) -> ModelOutput | None:
    """ModelOutput built from regex facts and the engine verdict, or None if no date is found."""
    engine = engine if engine is not None else default_engine()
    facts = extract(text)
    roles = classify_dates(text)
    reference = roles["today"]
    if reference is None:
        return None
    offences = []
    for code, section in sorted(facts.sections):
        offence = Offence(
            code=Code(code) if code in ("BNS", "IPC") else Code.BNS,
            section=normalize_section(section),
        )
        max_years, life = lookup(offence)  # the offence table supplies the term, as in protocol P
        offences.append(offence.model_copy(update={"max_years": max_years, "life_or_death": life}))
    first = {"yes": True, "no": False}.get(facts.first_offence)
    pending = {"yes": True, "no": False}.get(facts.other_cases)
    record = CaseRecord(
        offences=offences,
        custody_start=roles["custody"],
        reference_date=reference,
        first_time_offender=first,
        other_pending_cases=pending,
    )
    try:
        verdict = engine.evaluate(record)
    except ValueError:
        return None  # custody after today: the regex roles are wrong, report invalid
    return ModelOutput(
        offences=offences,
        custody_start=record.custody_start,
        reference_date=reference,
        first_time_offender=first,
        other_pending_cases=pending,
        missing_facts=list(verdict.missing_facts),
        status=verdict.status,
        eligible_from=verdict.eligible_from,
    )


def regex_raw(text: str, engine: Section479Engine | None = None) -> str:
    """Raw prediction string for one note ("" when nothing usable was found)."""
    out = extract_output(text, engine)
    return output_to_json(out) if out is not None else ""


def run_regex_baseline(
    bench_rows: Sequence[dict[str, Any]], out_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Predictions `{id, raw}` for every bench row; optionally written as jsonl."""
    engine = default_engine()
    preds = [{"id": row["id"], "raw": regex_raw(note_of(row), engine)} for row in bench_rows]
    if out_path is not None:
        write_jsonl(out_path, preds)
    return preds


def run_regex_file(bench_path: str | Path, out_path: str | Path) -> list[dict[str, Any]]:
    return run_regex_baseline(read_jsonl(bench_path), out_path)
