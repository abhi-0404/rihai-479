"""Grounding check (rihai/eval/grounding.py): unsupported facts are nulled, supported ones kept.

The false-null tests run on the real generator (every note format, three languages, distractors):
a perfect model's output (the gold facts) must never lose a value.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pytest

from rihai.eval import grounding
from rihai.eval.grounding import ground_output
from rihai.eval.pipeline import run_pipeline, table_authoritative
from rihai.eval.score import gold_from_row, note_of, score_rows
from rihai.gen.export import make_rows
from rihai.schema import Code, ModelOutput, Offence, Status
from rihai.verify.extract import _find_dates, normalise

D = dt.date
FLAGS = ["first_time_offender", "other_pending_cases"]


def out(**kw) -> ModelOutput:
    base = {
        "offences": [Offence(code=Code.BNS, section="303(2)", max_years=3, life_or_death=False)],
        "custody_start": D(2025, 3, 31),
        "reference_date": D(2026, 12, 22),
        "first_time_offender": False,
        "other_pending_cases": False,
        "status": Status.ELIGIBLE_NOW,
    }
    base.update(kw)
    return ModelOutput(**base)


NOTE_FULL = (
    "[22-12-2026] legal aid desk\nClient: A / B / Rewa\nFIR: March 29, 2025\n"
    "Arrest date: 31-3-2025\nUnder: BNS section 303(2)\nConvicted earlier? Yes\n"
    "Second case pending? No\n"
)


def test_everything_supported_is_kept():
    o = out()
    new, changed = ground_output(o, NOTE_FULL)
    assert changed == [] and new == o


def test_custody_date_not_in_note_is_nulled():
    new, changed = ground_output(out(custody_start=D(2024, 1, 5)), NOTE_FULL)
    assert changed == ["custody_start"] and new.custody_start is None


def test_custody_copied_from_reference_date_is_nulled():
    note = "Report generated: 4/1/27\nUnder: BNS section 303(2)\nFIR: 3-6-2026\n"
    o = out(custody_start=D(2027, 1, 4), reference_date=D(2027, 1, 4))
    new, changed = ground_output(o, note)
    assert "custody_start" in changed and new.custody_start is None


def test_custody_taken_from_a_distractor_date_is_nulled():
    note = (
        "Today 07-01-2027. BNS section 303(2). The chargesheet was filed on 21/07/2026. "
        "The FIR is from 12-04-2026. Next hearing on 12/02/2027."
    )
    for wrong in (D(2026, 7, 21), D(2026, 4, 12), D(2027, 2, 12)):
        new, _ = ground_output(out(custody_start=wrong, reference_date=D(2027, 1, 7)), note)
        assert new.custody_start is None, wrong


@pytest.mark.parametrize(
    "note",
    [
        "Taken into custody on 14-03-2024. Today 01-01-2027. BNS 303(2).",
        "14 मार्च 2024 को हिरासत में लिया गया। आज 1 जनवरी 2027। BNS धारा 303(2)।",
        "१४/०३/२०२४ को गिरफ्तार किया गया। आज 01-01-2027। BNS धारा 303(2)।",
        "chaudah march 2024 ko giraftaari hui. aaj 01/01/27. BNS dhara 303(2).",
        "14-3-2024 wo din hai jab unko le gaye. 01-01-2027 ko likh raha hoon. BNS 303(2)",
        "अटक १४ मार्च २०२४ रोजी झाली. आज १ जानेवारी २०२७. BNS कलम 303(2)",
    ],
)
def test_custody_date_in_any_generator_format_is_kept(note):
    date = D(2024, 3, 14)
    new, changed = ground_output(out(custody_start=date, reference_date=D(2027, 1, 1)), note)
    assert "custody_start" not in changed and new.custody_start == date


def test_custody_start_equal_to_reference_is_kept_when_written_twice():
    note = "Arrested on 07-01-2027 and brought to jail. Report date 07-01-2027. BNS 303(2)."
    new, _ = ground_output(out(custody_start=D(2027, 1, 7), reference_date=D(2027, 1, 7)), note)
    assert new.custody_start == D(2027, 1, 7)


def test_invented_section_is_dropped_and_real_one_kept():
    two = [
        Offence(code=Code.BNS, section="303(2)", max_years=3, life_or_death=False),
        Offence(code=Code.BNS, section="304B", max_years=0, life_or_death=False),
    ]
    new, changed = ground_output(out(offences=two), NOTE_FULL)
    assert changed == ["offences"] and [o.section for o in new.offences] == ["303(2)"]


def test_section_digits_inside_a_date_do_not_support_a_section():
    note = "Arrest date: 14-03-2024. Convicted earlier? No. Second case pending? No."
    o = out(offences=[Offence(code=Code.BNS, section="14", max_years=1, life_or_death=False)])
    new, _ = ground_output(o, note)
    assert new.offences == []


def test_section_after_a_slash_is_found():
    note = "Under Sections 302/307/120B of the Indian Penal Code. Arrested on 01-01-2020."
    o = out(
        offences=[
            Offence(code=Code.IPC, section="120B", max_years=7, life_or_death=False),
            Offence(code=Code.IPC, section="307", max_years=10, life_or_death=False),
        ]
    )
    new, _ = ground_output(o, note)
    assert len(new.offences) == 2


def test_flags_without_any_wording_are_nulled():
    note = "Arrest date: 31-3-2025\nUnder: BNS section 303(2)\nReport: 22-12-2026\n"
    new, changed = ground_output(out(), note, lang="en")
    assert set(changed) == {"first_time_offender", "other_pending_cases"}
    assert new.first_time_offender is None and new.other_pending_cases is None
    # an unknown language is not guessed: the flag checks are skipped
    new, changed = ground_output(out(), note)
    assert changed == [] and new.first_time_offender is False


def test_flags_kept_when_the_note_talks_about_them_in_training_wording():
    note = (
        "Arrest date: 31-3-2025. BNS section 303(2). He was convicted once. "
        "No other case is pending against him. Report 22-12-2026."
    )
    new, changed = ground_output(out(), note, lang="en")
    assert changed == [] and new.first_time_offender is False


def test_old_acquitted_case_does_not_count_as_a_pending_case_statement():
    note = (
        "Arrest date: 31-3-2025. BNS section 303(2). Never convicted before. "
        "A 2008 trial under IPC section 396 finished with the person acquitted. Report 22-12-2026."
    )
    new, changed = ground_output(out(), note, lang="en")
    assert changed == ["other_pending_cases"] and new.other_pending_cases is None
    assert new.first_time_offender is False


def test_marathi_notes_skip_the_flag_checks_but_not_the_date_check():
    note = "अटक १४ मार्च २०२४ रोजी झाली. आज १ जानेवारी २०२७. BNS कलम 303(2)"
    o = out(custody_start=D(2024, 3, 14), reference_date=D(2027, 1, 1))
    new, changed = ground_output(o, note, lang="mr")
    assert changed == [] and new.first_time_offender is False
    new, changed = ground_output(o, note, lang="hi")
    assert set(changed) == {"first_time_offender", "other_pending_cases"}
    new, changed = ground_output(o, note, lang=None)
    assert changed == []


def test_fields_argument_limits_the_checks_and_input_is_not_mutated():
    o = out(custody_start=D(2024, 1, 5))
    new, changed = ground_output(o, NOTE_FULL, fields=["offences"])
    assert changed == [] and new.custody_start == D(2024, 1, 5)
    new, changed = ground_output(o, NOTE_FULL)
    assert changed == ["custody_start"] and o.custody_start == D(2024, 1, 5)
    with pytest.raises(ValueError):
        ground_output(o, NOTE_FULL, fields=["name"])


def test_run_pipeline_uses_grounding_only_with_a_note_and_the_flag():
    invented = out(custody_start=D(2024, 1, 5))
    off = run_pipeline(invented, note=NOTE_FULL, ground=False)
    assert off.verdict.status != Status.INSUFFICIENT_INFO
    on = run_pipeline(invented, note=NOTE_FULL, ground=True)
    assert on.verdict.status == Status.INSUFFICIENT_INFO
    assert "custody_start" in [str(m) for m in on.verdict.missing_facts]
    # no note: nothing to check against, the output goes to the engine unchanged
    assert run_pipeline(invented, ground=True).verdict.status != Status.INSUFFICIENT_INFO
    # a field list limits the checks
    only_offences = run_pipeline(invented, note=NOTE_FULL, ground=["offences"])
    assert only_offences.verdict.status != Status.INSUFFICIENT_INFO


def test_score_rows_ground_flag():
    rows = make_rows(60, "dev", 21)
    bench, preds = [], []
    for row in rows:
        gold = gold_from_row(row)
        if gold.custody_start is None:
            raw = gold.model_copy(update={"custody_start": gold.reference_date}).model_dump_json()
            bench.append(row)
            preds.append({"id": row["id"], "raw": raw})
    assert bench, "sample has no row with a missing custody date"
    off, _ = score_rows(bench, preds, ground=False)
    on, _ = score_rows(bench, preds, ground=True)
    assert on["P"]["status_accuracy"] > off["P"]["status_accuracy"]


# ------------------------------------------------------------ false nulls on generated notes


def _lost_values(rows, fields=None):
    lost = []
    for row in rows:
        gold = gold_from_row(row)
        _, changed = ground_output(gold, note_of(row), lang=row["lang"])
        for field in changed:
            if fields is not None and field not in fields:
                continue
            had = bool(gold.offences) if field == "offences" else getattr(gold, field) is not None
            if had:
                lost.append((row["id"], field))
    return lost


def test_perfect_model_output_never_loses_a_value_on_training_wording():
    assert _lost_values(make_rows(400, "train", 31)) == []


@pytest.mark.parametrize("split, seed", [("test", 32), ("dev", 33)])
def test_dates_and_sections_survive_on_the_other_wording(split, seed):
    # The flag lexicon is train wording only, so flags may be lost on test wording (that is the
    # price of no leakage, measured in docs/MISSING_FACTS.md); dates and sections must not be.
    extra = {"langs": ("en", "hi", "hi-Latn", "mr")} if split == "test" else {}
    rows = make_rows(240, split, seed, **extra)
    assert _lost_values(rows, {"offences", "custody_start"}) == []


@pytest.mark.parametrize("split, seed", [("train", 41), ("test", 42)])
def test_invented_facts_in_generated_notes_are_mostly_caught(split, seed):
    rows = make_rows(400, split, seed)
    tried = caught = 0
    for row in rows:
        gold = gold_from_row(row)
        fake = {}
        if gold.custody_start is None:
            fake["custody_start"] = gold.reference_date
        if gold.other_pending_cases is None:
            fake["other_pending_cases"] = False
        if gold.first_time_offender is None:
            fake["first_time_offender"] = False
        if not fake:
            continue
        _, changed = ground_output(gold.model_copy(update=fake), note_of(row), lang=row["lang"])
        tried += len(fake)
        caught += sum(1 for f in fake if f in changed)
    assert tried >= 20 and caught / tried >= 0.85


def test_module_exports_field_names():
    assert grounding.ALL_FIELDS == {
        "offences",
        "custody_start",
        "first_time_offender",
        "other_pending_cases",
    }


# ------------------------------------------------------------- lexicon comes from train wording


def _pattern_words(rx) -> set[str]:
    pattern = re.sub(r"\\[a-zA-Z.]", " ", rx.pattern)
    parts = re.split(r"[|()?:+*\\\s\[\]{}^$<>!=]+", pattern)
    return {normalise(p) for p in parts if len(p) > 1 and not re.fullmatch(r"[\W\d_-]+", p)}


def _tokens(src: str) -> set[str]:
    return set(re.findall(r"[^\W\d_][ऀ-ॿ]*|[ऀ-ॿ]+", normalise(src)))


def _occurs(tokens: set[str], word: str) -> bool:
    return any(t == word or t.startswith(word) for t in tokens)


def _lexicons() -> dict[str, set[str]]:
    g = grounding
    return {
        "_CASE_ISH": set(g._CASE_ISH),
        "_PENDING_ISH": set(g._PENDING_ISH),
        "_CONV_STEMS": set(g._CONV_STEMS),
        "_RECORD_WORDS": set(g._RECORD_WORDS),
        "_OTHER_PHRASE": _pattern_words(g._OTHER_PHRASE),
        "_OLD_CASE": _pattern_words(g._OLD_CASE),
        "_MAX_CLAUSE": _pattern_words(g._MAX_CLAUSE),
        "_FIRST_LOOSE": _pattern_words(g._FIRST_LOOSE),
        "_OTHER_EVENT_EN_HI": _pattern_words(g._OTHER_EVENT_EN_HI),
        "_CUSTODY_STRONG": _pattern_words(g._CUSTODY_STRONG),
    }


def test_no_lexicon_word_occurs_only_in_the_test_templates():
    # _OTHER_EVENT_MR, _CUSTODY_STRONG_MR (no Marathi training templates exist) and _SAME_DAY
    # (whole phrases asked for by the reviewer) are outside this check by design.
    gen = Path(grounding.__file__).resolve().parents[1] / "gen"
    train = _tokens((gen / "templates_train.py").read_text(encoding="utf-8"))
    test = _tokens((gen / "templates_test.py").read_text(encoding="utf-8"))
    leaked = {
        name: sorted(w for w in words if _occurs(test, w) and not _occurs(train, w))
        for name, words in _lexicons().items()
    }
    assert {k: v for k, v in leaked.items() if v} == {}


def test_words_taken_out_of_the_lexicon_stay_out():
    words = set().union(*_lexicons().values())
    for gone in (
        "file", "files", "open", "khuli", "else", "chalte", "guilt", "dismiss", "finished",
        "nipta", "फाइल", "खुली",
    ):  # fmt: skip
        assert gone not in words, gone
    for gone in ("against", "ek", "एक", "aur", "our", "और"):
        assert gone not in grounding._PENDING_ISH, gone


def test_test_wording_the_lexicon_does_not_know_is_not_supported():
    note = "He was found guilty once. Another file is open against him. Arrest 31-3-2025."
    _, changed = ground_output(out(), note, lang="en", fields=FLAGS)
    assert set(changed) == {"first_time_offender", "other_pending_cases"}


# ------------------------------------------------------------------ section forms


@pytest.mark.parametrize(
    "written",
    [
        "u/s.302 IPC", "Sec.302 IPC", "S.302 IPC", "section-302 IPC", "IPC-302", "धारा-302 IPC",
        "u/s302 IPC", "u/s 302 IPC", "Section 302/307/120B IPC", "धारा ३०२ आईपीसी",
    ],
)  # fmt: skip
def test_abbreviated_section_forms_are_supported(written):
    note = f"Charged {written}. Arrested on 14-03-2024."
    o = out(
        offences=[Offence(code=Code.IPC, section="302", max_years=None, life_or_death=True)],
        custody_start=D(2024, 3, 14),
    )
    new, changed = ground_output(o, note)
    assert "offences" not in changed and len(new.offences) == 1


def test_section_glued_to_a_digit_is_not_support():
    o = out(offences=[Offence(code=Code.BNS, section="302", max_years=1, life_or_death=False)])
    new, _ = ground_output(o, "Charged under 1.302 and 5302. Arrested on 14-03-2024.")
    assert new.offences == []


def test_dropping_a_life_offence_empties_the_list_instead_of_a_partial_one():
    two = [
        Offence(code=Code.IPC, section="379", max_years=3, life_or_death=False),
        Offence(code=Code.IPC, section="302", max_years=None, life_or_death=None),  # table: life
    ]
    note = "Charged u/s 379 IPC. Arrested on 31-3-2025. Report 22-12-2026."
    new, changed = ground_output(out(offences=two), note, fields=["offences"])
    assert changed == ["offences"] and new.offences == []
    verdict = run_pipeline(out(offences=two), note=note, ground=["offences"]).verdict
    assert verdict.status == Status.INSUFFICIENT_INFO
    # the model's own life flag counts too
    flagged = [
        Offence(code=Code.BNS, section="999", max_years=0, life_or_death=True),
        two[0],
    ]
    assert ground_output(out(offences=flagged), note, fields=["offences"])[0].offences == []
    # a note that carries both sections keeps both
    both = "Charged u/s 379 IPC and s.302 IPC. Arrested on 31-3-2025. Report 22-12-2026."
    assert len(ground_output(out(offences=two), both, fields=["offences"])[0].offences) == 2
    # a non-life offence dropped on its own leaves the others
    note2 = "Charged s.302 IPC. Arrested on 31-3-2025."
    new, _ = ground_output(out(offences=[two[1], two[0]]), note2, fields=["offences"])
    assert [o.section for o in new.offences] == ["302"]


# ------------------------------------------------------------------ table-wins safety


def test_table_never_clears_a_life_flag_the_model_asserted():
    note = "Charged u/s 302 IPC (murder). Arrested on 14-03-2024. Never convicted before."
    mislabelled = out(
        offences=[Offence(code=Code.BNS, section="302", max_years=0, life_or_death=True)],
        custody_start=D(2024, 3, 14),
        first_time_offender=True,
        other_pending_cases=False,
    )
    for ground in (False, True):
        result = run_pipeline(mislabelled, note=note, lang="en", ground=ground)
        assert result.verdict.status == Status.EXCLUDED_LIFE_OR_DEATH
    # the table still turns a missed life section into True and still sets max_years
    missed = out(offences=[Offence(code=Code.IPC, section="302", max_years=5, life_or_death=False)])
    assert run_pipeline(missed).verdict.status == Status.EXCLUDED_LIFE_OR_DEATH
    plain = out(offences=[Offence(code=Code.IPC, section="379", max_years=9, life_or_death=False)])
    fixed = table_authoritative(plain)
    assert fixed.offences[0].max_years == 3.0 and fixed.offences[0].life_or_death is False


# ------------------------------------------------------------------ dates, sentences, clauses


@pytest.mark.parametrize(
    "arrest",
    ["14-Mar-2024", "the 14th day of March, 2024", "14 March 24", "14th March 2024"],
)
def test_more_date_formats_support_custody(arrest):
    note = f"Charged u/s 302 IPC. Arrested on {arrest}. Report 01-01-2027."
    new, changed = ground_output(out(custody_start=D(2024, 3, 14)), note, fields=["custody_start"])
    assert changed == [] and new.custody_start == D(2024, 3, 14)


def test_two_digit_year_does_not_turn_roman_hindi_words_into_dates():
    found, _ = _find_dates(normalise("hum Jhansi 3 mai 12 log rehte hain"))
    assert found == set()


def test_arrest_the_same_day_inherits_the_sentence_before():
    cases = [
        "FIR No. 12 was registered on 14-03-2024 under section 302 IPC. "
        "He was arrested the same day. Report 01-01-2027.",
        "एफआईआर 14-03-2024 को दर्ज हुई। उसी दिन उन्हें गिरफ्तार किया गया। आज 01-01-2027।",
        "FIR 14-03-2024 ko darj hui. Isi din giraftaari hui. Aaj 01-01-2027.",
    ]
    for note in cases:
        _, changed = ground_output(
            out(custody_start=D(2024, 3, 14)), note, fields=["custody_start"]
        )
        assert changed == [], note
    # without the same-day sentence the FIR date is not a custody date
    no = "FIR No. 12 was registered on 14-03-2024 under section 302 IPC. Report 01-01-2027."
    _, changed = ground_output(out(custody_start=D(2024, 3, 14)), no, fields=["custody_start"])
    assert changed == ["custody_start"]


@pytest.mark.parametrize(
    "note",
    [
        "आरोपीवर कलम 302. पुढील सुनावणी 14-03-2024 रोजी.",
        "कलम 302. जामीन अर्ज 14-03-2024 रोजी फेटाळला.",
        "कलम 302. दोषारोपपत्र 14-03-2024 रोजी दाखल.",
        "कलम 302. गुन्हा 14-03-2024 रोजी नोंद झाला.",
        "कलम 302. रिमांड 14-03-2024 रोजी वाढवली.",
    ],
)
def test_marathi_event_dates_are_not_custody(note):
    o = out(custody_start=D(2024, 3, 14), reference_date=D(2027, 1, 1))
    _, changed = ground_output(o, note, lang="mr", fields=["custody_start"])
    assert changed == ["custody_start"]
    arrest = "कलम 302. अटक 14-03-2024 रोजी झाली."
    assert ground_output(o, arrest, lang="mr", fields=["custody_start"])[1] == []


def test_a_maximum_punishment_clause_is_not_conviction_wording():
    cases = [
        ("Charged u/s 302 IPC. Arrested on 14-03-2024. Maximum sentence: 10 years.", "en"),
        ("धारा 302 आईपीसी। 14-03-2024 को गिरफ्तार। अधिकतम सजा: 10 वर्ष।", "hi"),
        ("dhara 302 IPC. 14-03-2024 ko giraftaari. Adhiktam saza 10 saal.", "hi-Latn"),
    ]
    for note, lang in cases:
        _, changed = ground_output(out(other_pending_cases=None), note, lang=lang, fields=FLAGS)
        assert changed == ["first_time_offender"], note


def test_the_word_against_alone_is_not_pending_case_wording():
    note = "A case was registered against him u/s 302 IPC. Arrested on 14-03-2024."
    _, changed = ground_output(
        out(first_time_offender=None), note, lang="en", fields=FLAGS
    )
    assert changed == ["other_pending_cases"]
