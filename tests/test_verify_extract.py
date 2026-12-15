"""Extractor: 100% fact recovery on freshly generated train notes, plus natural variants."""

from __future__ import annotations

import datetime as dt
import random

import pytest

from rihai.gen import templates_train
from rihai.gen.names_places import draw_identity, get_pools
from rihai.gen.noise import date_variants
from rihai.gen.prompt import build_prompt
from rihai.gen.sampler import sample_records
from rihai.schema import CaseRecord
from rihai.verify.extract import extract, normalise_section, note_text
from rihai.verify.roundtrip import check

LANGS = ("en", "hi", "hi-Latn")
STYLES = ("fir", "note", "family")
SIGNAL = {None: "unknown", True: "yes", False: "no"}
D = dt.date


def render_rows(pool, lang: str, n: int = 200, seed: int = 31337):
    """n freshly sampled train records rendered in `lang` (all 3 styles, 20% with stated max)."""
    pairs = sample_records(n, "train", seed, pool=pool)
    pools = get_pools("train")
    out = []
    for i, (record, _verdict) in enumerate(pairs):
        rng = random.Random(f"verify-extract:{seed}:{lang}:{i}")
        identity = draw_identity(rng, pools, lang)
        rendered = templates_train.render(
            record,
            identity,
            lang=lang,
            style=STYLES[i % 3],
            rng=rng,
            stated_max=i % 5 == 0 and bool(record.offences),
        )
        out.append((record, rendered))
    return out


@pytest.mark.parametrize("lang", LANGS)
def test_extractor_recovers_every_fact_from_generated_notes(gen_pool, lang):
    rows = render_rows(gen_pool, lang)
    errors = []
    for record, rendered in rows:
        got = extract(rendered.text)
        want_sections = {(o.code.value, normalise_section(o.section)) for o in record.offences}
        want_dates = {
            d for d in (record.custody_start, record.fir_date, record.reference_date) if d
        }
        if set(got.sections) != want_sections:
            errors.append(("sections", rendered.template_id, rendered.text))
        if set(got.dates) != want_dates:
            errors.append(("dates", rendered.template_id, rendered.text))
        if got.first_offence != SIGNAL[record.first_time_offender]:
            errors.append(("first", rendered.template_id, rendered.text))
        if got.other_cases != SIGNAL[record.other_pending_cases]:
            errors.append(("pending", rendered.template_id, rendered.text))
        assert not got.conflicts
    assert len(rows) == 200
    assert not errors, f"{len(errors)} extraction errors, first: {errors[0]}"


def test_every_noise_date_format_is_parsed():
    """Every format noise.date_variants lists, for every language, parses back to the same date."""
    for d in (D(2024, 3, 14), D(2019, 1, 1), D(2027, 12, 31), D(2025, 2, 28), D(2026, 11, 7)):
        for lang in ("en", "hi", "hi-Latn", "mr"):
            for variant in date_variants(d, lang):
                assert extract(f"Date: {variant}.").dates == {d}, (lang, variant)


@pytest.mark.parametrize(
    "variant",
    [
        "14th March 2024",
        "14th of March, 2024",
        "March 14, 2024",
        "March 14th, 2024",
        "14 Mar 2024",
        "14.03.2024",
        "14/3/2024",
        "14-3-24",
        "2024-03-14",
        "14 मार्च 2024",
        "१४ मार्च २०२४",
        "१४/०३/२०२४",
        "१४.०३.२०२४",
        "chaudah march 2024",
        "चौदह मार्च 2024",
        "fourteenth March 2024",
    ],
)
def test_natural_date_variants(variant):
    assert extract(f"He was arrested on {variant} by the police.").dates == {D(2024, 3, 14)}


def test_months_in_all_scripts():
    cases = {
        "5 फरवरी 2025": D(2025, 2, 5),
        "5 फ़रवरी 2025": D(2025, 2, 5),
        "9 सितम्बर 2025": D(2025, 9, 9),
        "9 सितंबर 2025": D(2025, 9, 9),
        "11 अक्तूबर 2025": D(2025, 10, 11),
        "20 disambar 2025": D(2025, 12, 20),
        "20 janvari 2025": D(2025, 1, 20),
        "3 mai 2025": D(2025, 5, 3),
        "3 मई 2025": D(2025, 5, 3),
    }
    for text, want in cases.items():
        assert extract(text).dates == {want}, text


def test_invalid_dates_and_years_are_ignored():
    got = extract("Filed 31/02/2024, case 12/2024, 45 days, section 303(2) IPC, 3 years.")
    assert got.dates == frozenset()


NATURAL = [
    (
        "He was arrested on 14th March 2024 under Section 303(2) of the Bharatiya Nyaya Sanhita. "
        "No other case is pending and he has never been convicted before.",
        {("BNS", "303(2)")},
        {D(2024, 3, 14)},
        "yes",
        "no",
    ),
    (
        "Arrested 14 मार्च 2024, धारा 379 भारतीय दंड संहिता के अंतर्गत। पहले कभी सजा नहीं हुई।",
        {("IPC", "379")},
        {D(2024, 3, 14)},
        "yes",
        "unknown",
    ),
    (
        "गिरफ्तारी १४.०३.२०२४ को हुई, धारा ३०३(२) और १०९(१) BNS, एक और मुकदमा लंबित है।",
        {("BNS", "303(2)"), ("BNS", "109(1)")},
        {D(2024, 3, 14)},
        "unknown",
        "yes",
    ),
    (
        "Police ne chaudah march 2024 ko pakda, IPC 379 aur 411 lagi hai. "
        "Pehle kabhi saza nahi hui.",
        {("IPC", "379"), ("IPC", "411")},
        {D(2024, 3, 14)},
        "yes",
        "unknown",
    ),
    (
        "Arrest date: March 14, 2024. FIR on 2024-03-10. Charged under BNS sections 303(2), 3(5).",
        {("BNS", "303(2)"), ("BNS", "3(5)")},
        {D(2024, 3, 14), D(2024, 3, 10)},
        "unknown",
        "unknown",
    ),
    (
        "He is eligible under Section 479 of the BNSS. Arrested on 14.03.2024 for section 379 IPC.",
        {("IPC", "379")},
        {D(2024, 3, 14)},
        "unknown",
        "unknown",
    ),
    (
        "He has a previous conviction and another case is also pending against him.",
        set(),
        set(),
        "no",
        "yes",
    ),
    ("This is not his first offence.", set(), set(), "no", "unknown"),
    ("He is a first-time offender; no other cases pending.", set(), set(), "yes", "no"),
    (
        "Accused has no criminal record and there are no other cases against him.",
        set(),
        set(),
        "yes",
        "no",
    ),
    (
        "Uske khilaf koi aur case nahi hai, aur pehle bhi kabhi jail nahi gaya.",
        set(),
        set(),
        "unknown",
        "no",
    ),
    ("पहले एक बार सजा हो चुकी है और एक और मामला लंबित है।", set(), set(), "no", "yes"),
    ("उस पर कोई दूसरा मामला नहीं है।", set(), set(), "unknown", "no"),
    (
        "Sections 20(b)(ii)(C) and 25 of the NDPS Act, 14/3/24",
        set(),
        {D(2024, 3, 14)},
        "unknown",
        "unknown",
    ),
    ("Held for 3 years and 5 months, 479 days in custody.", set(), set(), "unknown", "unknown"),
]


@pytest.mark.parametrize("text,sections,dates,first,pending", NATURAL)
def test_natural_rewrites(text, sections, dates, first, pending):
    got = extract(text)
    assert (set(got.sections), set(got.dates), got.first_offence, got.other_cases) == (
        sections,
        dates,
        first,
        pending,
    )


def test_contradicting_clauses_become_unknown_and_are_reported():
    got = extract("He has never been convicted before. He was convicted once before.")
    assert got.first_offence == "unknown"
    assert "first_offence" in got.conflicts


def test_section_code_must_be_stated():
    assert extract("Charged under section 303(2).").sections == {("?", "303(2)")}
    assert extract("Charged under section 303(2) BNS and section 379 IPC.").sections == {
        ("BNS", "303(2)"),
        ("IPC", "379"),
    }


def test_note_text_strips_the_instruction_block():
    note = "Accused Ram. Arrested on 14/03/2024. Section 303(2) BNS. Today is 01/12/2026."
    prompt = build_prompt(note)
    assert note_text(prompt) == note
    polluted = extract(prompt)
    clean = extract(note_text(prompt))
    assert clean.first_offence == "unknown" and clean.other_cases == "unknown"
    # the instruction talks about convictions and pending cases, so it must not be extracted from
    assert (
        polluted.first_offence != clean.first_offence or polluted.other_cases != clean.other_cases
    )
    assert note_text("no marker here") == "no marker here"


# --------------------------------------------------------------------------- Adaption probe misses
# Real phrasings from data/probe/probe500_adapted.jsonl (docs/FIDELITY_REPORT.md) that the first
# extractor missed although the fact was stated. (text, sections, first_offence, other_cases)
PROBE_MISSES = [
    pytest.param(
        "**Pehli Baar Mujrim:** Nahi (Pehele ek saza ho chuki hai).\n"
        "**Doosre Pending Cases:** Koyi case nahi chal raha hai.",
        set(),
        "no",
        "no",
        id="markdown-bold-roman",
    ),
    pytest.param(
        "वर्तमान में इस बंदी के नाम पर कोई अन्य मामले लंबित (pending) नहीं हैं।",
        set(),
        "unknown",
        "no",
        id="english-gloss-in-brackets",
    ),
    pytest.param(
        "आपराधिक पूर्ववृत्त: शून्य (प्रथम अपराध)। अन्य लंबित मामले: हाँ।",
        set(),
        "yes",
        "yes",
        id="purvavritt-shunya",
    ),
    pytest.param(
        "4. **पूर्व आपराधिक रिकॉर्ड:** पहले कभी सजा नहीं हुई (प्रथम अपराधी)।\n"
        "5. **अन्य लंबित मामले:** नहीं (कोई अन्य मामला लंबित नहीं है)।",
        set(),
        "yes",
        "no",
        id="numbered-bold-hindi",
    ),
    pytest.param(
        "क्या यह पहला अपराध है? नहीं (बंदी को पहले भी सजा हो चुकी है)।\n"
        "क्या कोई अन्य मामला लंबित है? नहीं।",
        set(),
        "no",
        "no",
        id="question-and-answer",
    ),
    pytest.param(
        "इन्हें पहले कभी सजा नहीं हुई है और न ही इन पर कोई अन्य मुकदमा चल रहा है।",
        set(),
        "yes",
        "no",
        id="na-hi",
    ),
    pytest.param(
        "बंदी पहली बार अपराधी नहीं है; इन पर पहले भी सजा हो चुकी है।",
        set(),
        "no",
        "unknown",
        id="not-first-time-offender",
    ),
    pytest.param(
        "कोई पूर्व दोष नहीं, प्रथम बार अपराधी। आरोपी के विरुद्ध कोई अन्य मामला लंबित नहीं है।",
        set(),
        "yes",
        "no",
        id="purv-dosh-nahi",
    ),
    pytest.param(
        "पूर्व आपराधिक रिकॉर्ड: नहीं (बंदी पहले भी सजा भुगत चुका है)",
        set(),
        "unknown",
        "unknown",
        id="contradictory-label-is-not-a-vote",
    ),
    pytest.param(
        "प्रथम बार सजा (पहले कोई सजा नहीं)", set(), "yes", "unknown", id="first-time-sentence"
    ),
    pytest.param(
        "Pehla Apraadh (First Offence): Haan\nAnya Lambit Muqadme (Other Pending Cases): Nahi",
        set(),
        "yes",
        "no",
        id="roman-labels-with-gloss",
    ),
    pytest.param(
        "Pending Cases: koi nahi. Pehla Apraadh (First Offence): Haan",
        set(),
        "yes",
        "no",
        id="pending-cases-koi-nahi",
    ),
    pytest.param(
        "Criminal antecedents: nil (first offence). Other pending cases: none.",
        set(),
        "yes",
        "no",
        id="nil-then-first-offence",
    ),
    pytest.param(
        "वर्तमान मामले के अतिरिक्त अन्य लंबित मामलों का उल्लेख नहीं किया गया है।",
        set(),
        "unknown",
        "unknown",
        id="not-mentioned-is-not-no",
    ),
    pytest.param(
        "धारा 125(क) भारतीय न्याय संहिता (BNS)",
        {("BNS", "125(a)")},
        "unknown",
        "unknown",
        id="devanagari-subclause",
    ),
    pytest.param(
        "बी.एन.एस. की धारा 189(9), 271 और 318(4) के तहत।",
        {("BNS", "189(9)"), ("BNS", "271"), ("BNS", "318(4)")},
        "unknown",
        "unknown",
        id="dotted-bns",
    ),
    pytest.param(
        "Case registered under Sections 105, 74, and 332(b) of the Bharatiya Nyaya Sanhita (BNS).",
        {("BNS", "105"), ("BNS", "74"), ("BNS", "332(b)")},
        "unknown",
        "unknown",
        id="oxford-comma",
    ),
    pytest.param(
        "भारतीय न्याय संहिता (BNS) की धाराएं:\n1. धारा 106(1)\n2. धारा 329(4)\n3. धारा 351(4)",
        {("BNS", "106(1)"), ("BNS", "329(4)"), ("BNS", "351(4)")},
        "unknown",
        "unknown",
        id="numbered-list-is-not-a-section",
    ),
    pytest.param(
        "उन पर BNS की धारा 351(2) (अधिकतम सजा 2 वर्ष) और 304(2) (अधिकतम सजा 3 वर्ष) लगाई गई है।",
        {("BNS", "351(2)"), ("BNS", "304(2)")},
        "unknown",
        "unknown",
        id="maximum-in-brackets-inside-list",
    ),
]


@pytest.mark.parametrize("text,sections,first,pending", PROBE_MISSES)
def test_probe_phrasings_the_first_extractor_missed(text, sections, first, pending):
    got = extract(text)
    assert (set(got.sections), got.first_offence, got.other_cases) == (sections, first, pending)


# Real rewrites that state a fact the source note never gave (record value None), or change one.
# They must still be flagged: widening the extractor must never make them pass.
def _record(**kw):
    base = {"offences": [{"code": "BNS", "section": "308(2)"}], "reference_date": D(2027, 1, 19)}
    return CaseRecord.model_validate({**base, **kw})


def test_invented_pending_status_is_still_caught():
    # the source note had no pending-case sentence, the rewrite added one
    rec = _record(first_time_offender=True)
    note = (
        "BNS section 308(2). Date: 19/01/2027. Pichla itihaas: Pehle kabhi saja nahi hui.\n"
        "Anye mamle: Koi anya lambit mamla darj nahi hai."
    )
    res = check(rec, note)
    assert not res.ok and res.flag_mismatches == ["other_pending_cases: record=unknown text=no"]


def test_invented_first_offence_is_still_caught():
    rec = _record(other_pending_cases=False)
    note = "BNS 308(2). 19/01/2027. Ye unka pehla apradh hai, unpar koi aur mukadma nahi hai."
    res = check(rec, note)
    assert not res.ok and res.flag_mismatches == ["first_time_offender: record=unknown text=yes"]


def test_not_mentioned_answer_in_brackets_is_still_caught():
    rec = _record(first_time_offender=True)
    note = "BNS 308(2), 19/01/2027. पहला अपराध है। क्या कोई अन्य मामले लंबित हैं? नहीं (नोट में उल्लेख नहीं है)।"
    assert not check(rec, note).ok


def test_wrong_flag_after_loosening_is_still_caught():
    rec = _record(first_time_offender=False, other_pending_cases=False)
    ok = "BNS 308(2), 19/01/2027. **Pehli Baar Mujrim:** Nahi. **Doosre Pending Cases:** nahi hai."
    assert check(rec, ok).ok
    assert not check(rec, ok.replace("Nahi.", "Haan.", 1)).ok
    assert not check(rec, ok.replace("nahi hai", "lambit hai")).ok


def test_changed_date_is_still_caught():
    rec = _record(fir_date=D(2021, 3, 31), first_time_offender=True, other_pending_cases=False)
    base = "BNS 308(2). FIR तारीख: {} मार्च 2021। 19/01/2027। प्रथम अपराध: हाँ। अन्य लंबित मामले: नहीं।"
    assert check(rec, base.format(31)).ok
    res = check(rec, base.format(23))
    assert res.missing_dates == ["2021-03-31"] and res.extra_dates == ["2021-03-23"]


def test_dropped_or_added_section_is_still_caught():
    rec = _record(first_time_offender=True, other_pending_cases=False)
    tail = " 19/01/2027. पहला अपराध है। कोई अन्य मामला लंबित नहीं है।"
    assert check(rec, "BNS की धारा 308(2)." + tail).ok
    assert check(rec, "BNS की धारा 309." + tail).missing_sections == ["BNS 308(2)"]
    assert check(rec, "BNS की धारा 308(2) और 309." + tail).extra_sections == ["BNS 309"]
    # 125(क) in the note is 125(a), not 125 and not 125(b)
    rec125 = _record(
        offences=[{"code": "BNS", "section": "125(a)"}],
        first_time_offender=True,
        other_pending_cases=False,
    )
    assert check(rec125, "BNS की धारा 125(क)." + tail).ok
    assert check(rec125, "BNS की धारा 125(ख)." + tail).missing_sections == ["BNS 125(a)"]


def test_gold_json_pasted_into_the_note_is_still_caught():
    rec = _record(first_time_offender=True, other_pending_cases=False)
    note = (
        '{"offences":[{"code":"BNS","section":"308(2)"}],"reference_date":"2027-01-19",'
        '"eligible_from":"2027-03-20"}\n'
        "BNS 308(2). 19/01/2027. पहला अपराध है। कोई अन्य मामला लंबित नहीं है।"
    )
    assert check(rec, note).extra_dates == ["2027-03-20"]


# Section 479 asks "never convicted of any offence", not "first case" (review fix).
def test_first_case_is_not_read_as_never_convicted():
    assert extract("Pehla case hai.").first_offence == "unknown"
    assert extract("यह उसका पहला मामला है।").first_offence == "unknown"
    assert extract("Pehle kabhi saza nahi hui. Ek aur mukadma pending hai.").first_offence == "yes"
    assert extract("Pichhli saza: nahi").first_offence == "yes"
    assert extract("पिछली सजा: हाँ").first_offence == "no"


def test_no_first_offence_template_talks_about_a_first_case():
    import re

    from rihai.gen import templates_test, templates_train

    banned = re.compile(r"first offen|first case|pehla case|pehla apradh|पहला अपराध|पहला मामला")
    for module in (templates_train, templates_test):
        for template in module.TEMPLATES:
            if template.lang == "mr":
                continue
            texts = dict(template.parts)["first"]
            for text in texts.values():
                assert not banned.search(text.lower()), (template.id, text)
