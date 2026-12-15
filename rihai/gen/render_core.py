"""Shared mechanics for the template renderers (no wording styles live here).

A Template is an ordered list of parts. Each part carries ONE fact (or the always-present identity
and reference date) and is rendered only when that fact is in the record, so a fact that is not
stated is simply absent from the text and nothing is ever invented:

    id        name, father, district          (always rendered)
    fir       fir_date                        (only if record.fir_date is set)
    custody   custody_start                   (only if set)
    offences  sections and code               (only if the record lists offences)
    first     first_time_offender             (text per True / False; only if not None)
    pending   other_pending_cases             (text per True / False; only if not None)
    ref       reference_date                  (always rendered)

The language data here (section words, code names, relations, list joining, the optional "stated
maximum punishment" sentence) is factual vocabulary shared by the train and the test template
modules. The wording and layout of the notes live in templates_train.py and templates_test.py.

Roman Hindi spelling noise is applied to the template wording before the facts are filled in, so it
cannot alter a section, a date or a name.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rihai.gen.distractors import Distractor
from rihai.gen.names_places import Identity
from rihai.gen.noise import format_date, noisify
from rihai.schema import CaseRecord, Code, Offence

Part = tuple[str, "str | dict[bool, str]"]

FACT_PARTS = ("fir", "custody", "offences", "first", "pending")
ALL_PARTS = ("id", *FACT_PARTS, "ref")
BOOL_PARTS = ("first", "pending")
LANGS = ("en", "hi", "hi-Latn", "mr")
STYLES = ("fir", "note", "family")


@dataclass(frozen=True)
class Template:
    id: str
    lang: str
    style: str
    parts: tuple[Part, ...]
    sep: str = " "


@dataclass(frozen=True)
class Rendered:
    text: str
    template_id: str
    lang: str
    style: str
    parts_used: tuple[str, ...]
    extras: tuple[str, ...] = ()  # sentences added by the core (stated maximum), for verifiers
    distractor_texts: tuple[str, ...] = ()  # the rendered distractor sentences, in note order


# lang -> wording key (Distractor.wording_key) -> sentence variants
Wording = Mapping[str, Mapping[str, tuple[str, ...]]]
WORDING_KEYS = (
    "next_hearing",
    "bail_rejected",
    "remand_extended",
    "chargesheet",
    "co_accused",
    "old_case_acquitted",
    "old_case_discharged",
)


def validate_wording(wording: Wording, langs: Sequence[str]) -> None:
    """Raise ValueError unless `wording` has every key, with 2+ variants, for each of `langs`."""
    for lang in langs:
        if lang not in wording:
            raise ValueError(f"distractor wording missing for {lang}")
        if set(wording[lang]) != set(WORDING_KEYS):
            raise ValueError(f"distractor wording keys for {lang}: {sorted(wording[lang])}")
        for key, variants in wording[lang].items():
            if len(variants) < 2 or len(set(variants)) != len(variants):
                raise ValueError(f"distractor wording {lang}/{key} needs 2+ distinct variants")


def validate_templates(templates: tuple[Template, ...]) -> None:
    """Raise ValueError unless every template has each part exactly once, with valid bool texts."""
    for t in templates:
        keys = [k for k, _ in t.parts]
        if sorted(keys) != sorted(ALL_PARTS):
            raise ValueError(f"template {t.id}: parts {keys} != {list(ALL_PARTS)}")
        if t.lang not in LANGS or t.style not in STYLES:
            raise ValueError(f"template {t.id}: bad lang/style {t.lang}/{t.style}")
        for key, text in t.parts:
            if key in BOOL_PARTS:
                if not (isinstance(text, dict) and set(text) == {True, False}):
                    raise ValueError(f"template {t.id}: part {key} needs a True/False dict")
                if text[True] == text[False]:
                    raise ValueError(f"template {t.id}: part {key} has identical True/False text")
            elif not isinstance(text, str):
                raise ValueError(f"template {t.id}: part {key} must be a string")


# --------------------------------------------------------------------------- language data

_CODE_NAMES = {
    "en": {"BNS": "Bharatiya Nyaya Sanhita", "IPC": "Indian Penal Code"},
    "hi": {"BNS": "भारतीय न्याय संहिता", "IPC": "भारतीय दंड संहिता"},
    "hi-Latn": {"BNS": "Bharatiya Nyaya Sanhita", "IPC": "Bharatiya Dand Sanhita"},
    "mr": {"BNS": "भारतीय न्याय संहिता", "IPC": "भारतीय दंड संहिता"},
}
_SON_OF = {
    "en": ("s/o", "d/o"),
    "hi": ("पुत्र", "पुत्री"),
    "hi-Latn": ("s/o", "d/o"),
    "mr": ("मुलगा", "मुलगी"),
}
_JOIN = {"en": "and", "hi": "और", "hi-Latn": "aur", "mr": "आणि"}
_RELATIONS: dict[str, dict[str, list[tuple[str, str]]]] = {
    "en": {
        "M": [("my", "brother"), ("my", "father"), ("my", "son"), ("my", "husband")],
        "F": [("my", "sister"), ("my", "mother"), ("my", "daughter"), ("my", "wife")],
    },
    "hi": {
        "M": [("मेरे", "भाई"), ("मेरे", "पिता"), ("मेरे", "बेटे"), ("मेरे", "पति")],
        "F": [("मेरी", "बहन"), ("मेरी", "माँ"), ("मेरी", "बेटी"), ("मेरी", "पत्नी")],
    },
    "hi-Latn": {
        "M": [("mere", "bhai"), ("mere", "pitaji"), ("mere", "bete"), ("mere", "pati")],
        "F": [("meri", "behen"), ("meri", "maa"), ("meri", "beti"), ("meri", "patni")],
    },
    "mr": {
        "M": [("माझे", "वडील"), ("माझा", "भाऊ"), ("माझा", "मुलगा"), ("माझे", "पती")],
        "F": [("माझी", "आई"), ("माझी", "बहीण"), ("माझी", "मुलगी"), ("माझी", "पत्नी")],
    },
}
_PRONOUNS = {
    "M": {"sub": "he", "Sub": "He", "obj": "him", "pos": "his", "Pos": "His"},
    "F": {"sub": "she", "Sub": "She", "obj": "her", "pos": "her", "Pos": "Her"},
}


def join_list(items: list[str], lang: str) -> str:
    """'a', 'a and b', 'a, b and c' in the language's own conjunction."""
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {_JOIN[lang]} {items[-1]}"


def _years(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def max_clause(lang: str, offences: list[Offence]) -> str:
    """One sentence stating each offence's maximum punishment (open-book Track B notes and a small
    share of training notes). Mentions only the sections already in the record."""
    unit = {"en": "years", "hi": "वर्ष", "hi-Latn": "saal", "mr": "वर्षे"}[lang]
    life = {
        "en": ("life imprisonment or death", "life imprisonment or up to {n} years"),
        "hi": ("आजीवन कारावास या मृत्युदंड", "आजीवन कारावास या अधिकतम {n} वर्ष"),
        "hi-Latn": ("umrakaid ya maut", "umrakaid ya adhiktam {n} saal"),
        "mr": ("जन्मठेप किंवा फाशी", "जन्मठेप किंवा कमाल {n} वर्षे"),
    }[lang]
    head = {
        "en": "Maximum punishment",
        "hi": "अधिकतम सजा",
        "hi-Latn": "Adhiktam saza",
        "mr": "कमाल शिक्षा",
    }[lang]
    items = []
    for o in offences:
        if o.life_or_death:
            note = life[0] if not o.max_years else life[1].format(n=_years(o.max_years))
        else:
            years = o.max_years or 0
            one = {"en": "year", "mr": "वर्ष"}.get(lang, unit)
            note = f"{_years(years)} {one if float(years) == 1 else unit}"
        items.append(f"{o.section}: {note}")
    return f"{head}: {'; '.join(items)}."


# --------------------------------------------------------------------------- rendering


def _slots(record: CaseRecord, identity: Identity, lang: str, rng: random.Random) -> dict[str, str]:
    deva = lang in ("hi", "mr")
    gender = identity.gender
    code = record.offences[0].code if record.offences else Code.BNS
    sections = join_list([o.section for o in record.offences], lang)
    poss, rel = rng.choice(_RELATIONS[lang][gender])
    slots = {
        "name": identity.name_deva if deva else identity.name_roman,
        "father": identity.father_deva if deva else identity.father_roman,
        "district": identity.district_deva if deva else identity.district_roman,
        "son_of": _SON_OF[lang][0 if gender == "M" else 1],
        "sections": sections,
        "code": code.value,
        "code_name": _CODE_NAMES[lang][code.value],
        "sec_word": "sections" if len(record.offences) > 1 else "section",
        "poss": poss,
        "rel": rel,
        **_PRONOUNS[gender],
    }
    for key, date in (
        ("custody", record.custody_start),
        ("fir", record.fir_date),
        ("ref", record.reference_date),
    ):
        if date is not None:
            slots[key] = format_date(date, lang, rng)
    return slots


def render_distractors(
    distractors: Sequence[Distractor],
    wording: Wording,
    lang: str,
    *,
    noise_p: float = 0.5,
    noise_lower: float = 0.0,
) -> list[tuple[bool, str]]:
    """(placed before the facts?, sentence) for each distractor, in distractor order.

    The wording variant, the date format, the noise and the placement come from an rng seeded by the
    distractors themselves, so the same distractors always render the same way (the counterfactual
    set re-renders a record with other names and must not move a distractor) and the caller's rng
    stream is not consumed.
    """
    if not distractors:
        return []
    key = json.dumps([d.as_dict() for d in distractors], sort_keys=True) + f"|{lang}"
    rng = random.Random(f"rihai-distractor:{key}")
    deva = lang in ("hi", "mr")
    out: list[tuple[bool, str]] = []
    for d in distractors:
        variants = wording[lang][d.wording_key]
        text = rng.choice(variants)
        if lang == "hi-Latn":
            text = noisify(text, rng, p=noise_p, p_lower=noise_lower)
        slots: dict[str, str] = {}
        if d.date is not None:
            slots["date"] = format_date(d.date, lang, rng)
        if d.sections:
            slots["sections"] = join_list([s for _c, s in d.sections], lang)
            slots["code"] = d.sections[0][0]
            slots["code_name"] = _CODE_NAMES[lang][d.sections[0][0]]
            slots["sec_word"] = "sections" if len(d.sections) > 1 else "section"
        if d.name_roman is not None:
            slots["name"] = (d.name_deva if deva else d.name_roman) or d.name_roman
        if d.year is not None:
            slots["year"] = str(d.year)
        before = rng.random() < 0.5
        out.append((before, text.format(**slots)))
    return out


def render_template(
    template: Template,
    record: CaseRecord,
    identity: Identity,
    rng: random.Random,
    *,
    stated_max: bool = False,
    noise_p: float = 0.5,
    noise_lower: float = 0.0,
    distractors: Sequence[Distractor] = (),
    wording: Wording | None = None,
) -> Rendered:
    """Render one note. Only facts present in the record are written.

    `distractors` (true but irrelevant sentences, see rihai.gen.distractors) are written in the
    wording of `wording`, each either right after the identity sentence (before the facts) or at the
    end of the note. They add no fact part: `parts_used` and `extras` are unchanged.
    """
    slots = _slots(record, identity, template.lang, rng)
    present = {
        "id": True,
        "ref": True,
        "fir": record.fir_date is not None,
        "custody": record.custody_start is not None,
        "offences": bool(record.offences),
        "first": record.first_time_offender is not None,
        "pending": record.other_pending_cases is not None,
    }
    values = {"first": record.first_time_offender, "pending": record.other_pending_cases}

    pieces: list[str] = []
    used: list[str] = []
    extras: list[str] = []
    id_at = 0
    for key, text in template.parts:
        if not present[key]:
            continue
        if key == "id":
            id_at = len(pieces)
        if key in BOOL_PARTS:
            assert isinstance(text, dict)
            text = text[bool(values[key])]
        assert isinstance(text, str)
        if template.lang == "hi-Latn":
            text = noisify(text, rng, p=noise_p, p_lower=noise_lower)
        pieces.append(text.format(**slots))
        used.append(key)
        if key == "offences" and stated_max:
            clause = max_clause(template.lang, record.offences)
            pieces.append(clause)
            extras.append(clause)
    extra_sentences: list[str] = []
    if distractors:
        if wording is None:
            raise ValueError("distractors need a wording table")
        placed = render_distractors(
            distractors, wording, template.lang, noise_p=noise_p, noise_lower=noise_lower
        )
        bullet = pieces[id_at].startswith("- ") and template.sep == "\n"
        if template.sep.strip() == ";":  # clause-style notes: no full stop before the separator
            placed = [(b, t.rstrip(".।")) for b, t in placed]
        before = [("- " if bullet else "") + t for b, t in placed if b]
        after = [("- " if bullet else "") + t for b, t in placed if not b]
        pieces[id_at + 1 : id_at + 1] = before
        pieces.extend(after)
        extra_sentences = [*before, *after]
    return Rendered(
        text=template.sep.join(pieces),
        template_id=template.id,
        lang=template.lang,
        style=template.style,
        parts_used=tuple(used),
        extras=tuple(extras),
        distractor_texts=tuple(extra_sentences),
    )
