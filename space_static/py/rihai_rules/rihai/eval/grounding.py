"""Grounding check: null a model fact that the case note does not support.

The fine-tuned model sometimes invents a fact that the note never states (it copies today's date
into custody_start, answers False for "other pending cases" when nothing is said, adds a section the
note does not contain). The rule engine then returns an eligibility verdict where the right answer
is INSUFFICIENT_INFO. `ground_output` is a post-processing step on the parsed model output: it looks
at the note text and sets a value to None (or drops an offence) when the text has no support for it.
It only ever removes values, never adds or changes one, and it never sees a gold label.

What counts as support
  offences            the section number is written in the note (dates are blanked out first, so
                      the digits of 14-03-2024 never support a section; the code BNS / IPC is not
                      checked; "u/s.302", "Sec.302", "S.302", "section-302", "IPC-302", "धारा-302"
                      all count). Offences without support are dropped. If a dropped offence is a
                      life or death offence (the table or the model says so) the whole offence list
                      is emptied instead, so the engine answers INSUFFICIENT_INFO and never turns a
                      life case eligible by losing its life offence.
  custody_start       the date is written in the note (every format the generator uses and the
                      extractor reads: numeric, month names in English, Hindi, Marathi and Roman
                      Hindi, Devanagari digits, spelled-out days), AND it is not only the date of
                      today (the reference date copied: the date is written once, as today's
                      date), AND it is not only written in sentences about another event (the next
                      hearing, chargesheet, bail, FIR or complaint, remand, the note's own date).
                      A sentence that names arrest or custody keeps the date, and so does an arrest
                      sentence that says "the same day" about the date of the sentence before it. A
                      sentence with no role word at all also keeps it (benefit of the doubt).
  first_time_offender, other_pending_cases
                      the note has any wording about the topic (convictions, criminal record,
                      "first offence"; another / pending case). A bare value with no such wording
                      anywhere in the note is invented. If the note has the wording, the model's
                      value is kept even if it looks wrong: only the extractor's decisive reading
                      could overrule it, and overruling is correction, not grounding. These checks
                      run only when the note language is known to be en, hi or hi-Latn: Marathi has
                      no keyword lexicon, and an unknown language (lang None) is skipped.

The flag lexicon is derived from the TRAINING template wording only (rihai/gen/templates_train.py
and the extractor lists written for it). A test (tests/test_eval_grounding.py) fails if a lexicon
word occurs in templates_test.py and not in templates_train.py, so the dev and test wording cannot
leak into the rules. The Marathi event words are the one exception by design: there are no
Marathi training templates, so they are listed separately (`_OTHER_EVENT_MR`) as standard Marathi
legal vocabulary and are not covered by that test.

Everything here is a rule on the text; none of it is tuned to a model. See docs/MISSING_FACTS.md.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable

from rihai.schema import ModelOutput, Offence
from rihai.tables.load import lookup
from rihai.verify.extract import (
    _CASE_WORDS,
    _CLAUSE_SPLIT,
    _FIRST_PHRASE,
    _NOT_CONV_STEMS,
    _OTHER_WORDS,
    _PENDING_WORDS,
    _RECORD_WORDS,
    _find_dates,
    _strip_layout,
    _tok_spans,
    extract,
    normalise,
    normalise_section,
)
from rihai.verify.extract import (
    _CONV_STEMS as _EXTRACT_CONV_STEMS,
)

OFFENCES = "offences"
CUSTODY_START = "custody_start"
FIRST_TIME_OFFENDER = "first_time_offender"
OTHER_PENDING_CASES = "other_pending_cases"
ALL_FIELDS: frozenset[str] = frozenset(
    {OFFENCES, CUSTODY_START, FIRST_TIME_OFFENDER, OTHER_PENDING_CASES}
)

# Languages whose flag wording we can read. Marathi has no keyword rules in the extractor, and an
# unknown language is not guessed.
FLAG_LANGS = ("en", "hi", "hi-Latn")

_SENTENCE_SPLIT = re.compile(r"[\n;।]+|\.\s+")

# Words that say "this date is when the person was taken into custody" (a sentence with one of
# them keeps its dates as custody candidates). "jail", "remand" and "bandi" are left out on purpose:
# they sit in headings ("jail visit memo") and in remand-extended distractors.
_CUSTODY_STRONG = re.compile(
    r"arrest|custody|detain|incarcerat|lock(?:ed)?[- ]?up|picked\s+up"
    r"|giraft|girft|hirasat|hirasaat|hiraasat|pakda|pakad|pakri|le\s+gaya|le\s+liya"
    r"|गिरफ्तार|गिरफ़्तार|हिरासत|पकड़|पकड|कस्टडी|अभिरक्षा"
)
# Marathi custody word ("अटक"): standard vocabulary, not read from the templates (see docstring).
_CUSTODY_STRONG_MR = re.compile(r"अटक")
# "arrested the same day": the date is the date of the sentence before.
_SAME_DAY = re.compile(r"same\s+day|that\s+day|that\s+very\s+day|isi\s+din|उसी\s+दिन|त्याच\s+दिवशी")

# Words that say "this date is about another event" (only used when no strong custody word is
# in the same sentence).
_OTHER_EVENT_EN_HI = re.compile(
    r"hearing|listed|next\s+date|adjourn|peshi|pesh\b|sunwai|sunvai|सुनवाई|अगली\s+तारीख"
    r"|agli\s+(?:tareekh|tarikh)|court\s+date|bail|zamanat|jamanat|जमानत|ज़मानत"
    r"|charge\s?sheet|police\s+report|final\s+report|aarop\s+patra|challan|chalan|चार्जशीट"
    r"|आरोप\s+पत्र|\bfir\b|f\.i\.r|registered"
    r"|एफ़?आईआर|एफ़?आई\s?आर|darj|दर्ज|remand|रिमांड"
    r"|today|\baaj\b|as\s+on\b|as\s+of\b|extract|आज\b|report\s+date"
    r"|date\s+of\s+(?:this|the)\s+(?:note|report|extract)|written\s+on"
)
# Marathi event words (hearing, bail, chargesheet, entry / registration, remand, complaint).
# Standard legal vocabulary, not read from the templates: see the module docstring.
_OTHER_EVENT_MR = re.compile(r"सुनावणी|जामीन|दोषारोपपत्र|नोंद|रिमांड|तक्रार")
_OTHER_EVENT = re.compile(f"{_OTHER_EVENT_EN_HI.pattern}|{_OTHER_EVENT_MR.pattern}")

# Section number: not glued to a digit before it or to a decimal point after a digit ("1.302"),
# not followed by a digit. Any letters, slashes or dashes before it are fine: "u/s.302", "Sec.302",
# "S.302", "section-302", "IPC-302", "धारा-302", "u/s302", "302/307/120B".
_SECTION_BASE = re.compile(r"\d+")


def _sentences(norm: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(norm) if s and s.strip()]


# --------------------------------------------------------------------------- offences


def _section_supported(section: str, masked: str) -> bool:
    """The section's number appears in the (date-blanked) note as a stand-alone number."""
    m = _SECTION_BASE.search(normalise_section(section))
    if m is None:
        return False
    return re.search(rf"(?<!\d)(?<!\d\.){m.group(0)}(?!\d)", masked) is not None


def _is_life(offence: Offence) -> bool:
    """A life or death offence by the model's own flag or by the checked offence table."""
    return offence.life_or_death is True or lookup(offence)[1] is True


# --------------------------------------------------------------------------- custody date


def _custody_supported(
    date: dt.date, reference: dt.date | None, norm: str, all_dates: frozenset[dt.date]
) -> bool:
    mentions: list[str] = []
    previous: frozenset[dt.date] = frozenset()
    for sentence in _sentences(norm):
        found, _ = _find_dates(sentence)
        if date in found:
            mentions.append(sentence)
        elif not found and date in previous and _SAME_DAY.search(sentence):
            mentions.append(sentence)  # "arrested the same day": inherits the sentence before
        if found:
            previous = frozenset(found)
    if date not in all_dates and not mentions:
        return False
    if not mentions:
        return True  # the extractor saw the date but the sentence split did not: keep it
    if date == reference and len(mentions) == 1:
        return False  # the one place this date is written is today's date, copied as custody
    for sentence in mentions:
        if (
            _CUSTODY_STRONG.search(sentence)
            or _CUSTODY_STRONG_MR.search(sentence)
            or not _OTHER_EVENT.search(sentence)
        ):
            return True
    return False


# --------------------------------------------------------------------------- flags

# A sentence about a case that is over (an old acquittal or discharge) says nothing about a
# pending one.
_OLD_CASE = re.compile(
    r"acquit|discharg|disposed|closed|ended|concluded|terminated"
    r"|aaropmukt|aropmukt|doshmukt|आरोपमुक्त|बरी|\bbari\b|समाप्त|खत्म|बंद\s+हुआ"
    r"|band\s+hua|khatm|samapt"
)
# Words that name "a case" (the extractor's list without FIR) plus "matter" and "trial", minus
# the words that only the test templates use (the leak test enforces it).
_CASE_ISH = (_CASE_WORDS - {"fir", "firs", "proceedings"}) | set(
    normalise("matter matters proceeding proceedings trial").split()
)
# Conviction stems minus the Marathi शिक्षा (test-template wording only, same reason as below).
_CONV_STEMS = tuple(x for x in _EXTRACT_CONV_STEMS if x != "शिक्षा")
# Marathi case words (खटले, खटल्या, गुन्हा) came into the extractor for the Marathi training data
# check; they also occur in the test templates only, so grounding leaves them out.
_CASE_ISH -= set(normalise("mamla खटला प्रकरण खटले खटल्या गुन्हा").split())
# Words that make a clause a statement about pending / other cases.
_PENDING_ISH = (
    _PENDING_WORDS
    | _OTHER_WORDS
    | set(normalise("going ongoing running chal chaal चल चालू another").split())
)
_PENDING_ISH -= set(normalise("additional further दुसरा प्रलंबित इतर").split())
# "no other", "koi aur": about other cases without naming a case.
_OTHER_PHRASE = re.compile(
    r"no\s+other|koi\s+(?:aur|our|aor|anya)|(?:aur|our|aor)\s+koi|कोई\s+(?:और|अन्य)|और\s+कोई"
)
# A clause that states a maximum punishment says nothing about the person's own convictions.
_MAX_CLAUSE = re.compile(r"maxim|\bmax\b|adhiktam|अधिकतम")
# "first- time offender" (a stray space) and the like: the extractor's phrase list is stricter.
_FIRST_LOOSE = re.compile(r"first[\s-]*(?:time|offen[cs]e|offender)")


def _has_conviction_wording(masked: str) -> bool:
    """Any wording about convictions, a criminal record or a first offence."""
    for clause in _CLAUSE_SPLIT.split(masked):
        if not clause or not clause.strip() or _MAX_CLAUSE.search(clause):
            continue
        if _FIRST_PHRASE.search(clause) or _FIRST_LOOSE.search(clause):
            return True
        for tok, _a, _b in _tok_spans(clause):
            if tok in _RECORD_WORDS:
                return True
            if tok in ("punishment", "punishments"):
                continue
            if tok.startswith(_CONV_STEMS) and not tok.startswith(_NOT_CONV_STEMS):
                return True
    return False


def _has_pending_wording(norm: str) -> bool:
    """A sentence with a case word and a pending / other word, not about a finished case."""
    for sentence in _sentences(norm):
        if _OLD_CASE.search(sentence):
            continue
        if _OTHER_PHRASE.search(sentence):
            return True
        toks = [t for t, _a, _b in _tok_spans(sentence)]
        if any(t in _CASE_ISH for t in toks) and any(t in _PENDING_ISH for t in toks):
            return True
    return False


# --------------------------------------------------------------------------- public API


def ground_output(
    output: ModelOutput,
    note: str,
    *,
    lang: str | None = None,
    fields: Iterable[str] = ALL_FIELDS,
) -> tuple[ModelOutput, list[str]]:
    """Return (output with unsupported values nulled, names of the fields that were changed).

    `fields` limits which checks run (default all). `lang` is the note language; the two flag
    checks run only for en, hi and hi-Latn (Marathi and an unknown language are skipped). The
    output object is never mutated.
    """
    fields = frozenset(fields)
    unknown = fields - ALL_FIELDS
    if unknown:
        raise ValueError(f"unknown grounding fields: {sorted(unknown)}")
    norm = _strip_layout(normalise(note))
    all_dates, masked = _find_dates(norm)
    update: dict[str, object] = {}
    changed: list[str] = []

    if OFFENCES in fields and output.offences:
        kept = [o for o in output.offences if _section_supported(o.section, masked)]
        if len(kept) != len(output.offences):
            dropped = [o for o in output.offences if o not in kept]
            if any(_is_life(o) for o in dropped):
                kept = []  # never let a life case turn eligible by losing its life offence
            update["offences"] = kept
            changed.append(OFFENCES)

    if CUSTODY_START in fields and output.custody_start is not None:
        if not _custody_supported(
            output.custody_start, output.reference_date, norm, frozenset(all_dates)
        ):
            update["custody_start"] = None
            changed.append(CUSTODY_START)

    if lang in FLAG_LANGS:
        wants_first = FIRST_TIME_OFFENDER in fields and output.first_time_offender is not None
        wants_pending = OTHER_PENDING_CASES in fields and output.other_pending_cases is not None
        if wants_first or wants_pending:
            facts = extract(note)
            if wants_first and facts.first_offence == "unknown":
                if not _has_conviction_wording(masked):
                    update["first_time_offender"] = None
                    changed.append(FIRST_TIME_OFFENDER)
            if wants_pending and facts.other_cases == "unknown":
                if not _has_pending_wording(masked):
                    update["other_pending_cases"] = None
                    changed.append(OTHER_PENDING_CASES)

    if not update:
        return output, changed
    return output.model_copy(update=update), changed
