"""Round-trip check: clean notes pass, planted corruptions are caught, files join back to source."""

from __future__ import annotations

import datetime as dt
import json
import random

import pytest

from rihai.gen import templates_train
from rihai.gen.export import make_rows, write_jsonl
from rihai.gen.names_places import draw_identity, get_pools
from rihai.gen.prompt import build_prompt
from rihai.gen.sampler import sample_records
from rihai.schema import CaseRecord, Offence
from rihai.verify.roundtrip import (
    RoundTripResult,
    allowed_from_meta,
    check,
    dominant_script,
    filter_file,
)

LANGS = ("en", "hi", "hi-Latn")
STYLES = ("fir", "note", "family")
ONE_DAY = dt.timedelta(days=1)


def _render(record: CaseRecord, lang: str, style: str, seed: str) -> str:
    """Same rng seed for the original and the corrupted record, so only the facts differ."""
    rng = random.Random(seed)
    identity = draw_identity(rng, get_pools("train"), lang)
    return templates_train.render(record, identity, lang=lang, style=style, rng=rng).text


def _full_records(pool, n=400, seed=2024) -> list[CaseRecord]:
    """Records with custody, FIR, both flags and 2+ offences (so every corruption applies)."""
    out = []
    for record, _ in sample_records(n, "train", seed, pool=pool):
        if (
            record.custody_start
            and record.fir_date
            and record.first_time_offender is not None
            and record.other_pending_cases is not None
            and len(record.offences) >= 2
            # distinct dates, so a shifted or dropped one cannot hide behind another date
            and len({record.custody_start, record.fir_date, record.reference_date}) == 3
            and not {
                record.custody_start + ONE_DAY,
                record.fir_date - ONE_DAY,
                record.reference_date + ONE_DAY,
            }
            & {record.custody_start, record.fir_date, record.reference_date}
        ):
            out.append(record)
    return out


def _other_section(pool, record: CaseRecord) -> Offence:
    have = {o.section for o in record.offences}
    code = record.offences[0].code
    for info in pool.sections:
        if info.code == code and info.section not in have:
            return Offence(
                code=info.code,
                section=info.section,
                max_years=info.max_years,
                life_or_death=info.life_or_death,
            )
    raise AssertionError("no spare section")


def _corruptions(pool, record: CaseRecord) -> dict[str, tuple[CaseRecord, str]]:
    """name -> (corrupted record to render, the result category that must flag it)."""
    spare = _other_section(pool, record)
    swapped = [spare, *record.offences[1:]]
    return {
        "date_shifted": (
            record.model_copy(update={"custody_start": record.custody_start + ONE_DAY}),
            "missing_dates",
        ),
        "fir_date_shifted": (
            record.model_copy(update={"fir_date": record.fir_date - ONE_DAY}),
            "missing_dates",
        ),
        "reference_shifted": (
            record.model_copy(update={"reference_date": record.reference_date + ONE_DAY}),
            "missing_dates",
        ),
        "section_swapped": (record.model_copy(update={"offences": swapped}), "missing_sections"),
        "section_added": (
            record.model_copy(update={"offences": [*record.offences, spare]}),
            "extra_sections",
        ),
        "section_removed": (
            record.model_copy(update={"offences": record.offences[:-1]}),
            "missing_sections",
        ),
        "first_flipped": (
            record.model_copy(update={"first_time_offender": not record.first_time_offender}),
            "flag_mismatch",
        ),
        "pending_flipped": (
            record.model_copy(update={"other_pending_cases": not record.other_pending_cases}),
            "flag_mismatch",
        ),
        "first_dropped": (
            record.model_copy(update={"first_time_offender": None}),
            "flag_mismatch",
        ),
        "custody_dropped": (record.model_copy(update={"custody_start": None}), "missing_dates"),
    }


@pytest.mark.parametrize("lang", LANGS)
def test_clean_notes_pass_and_planted_corruptions_are_caught(gen_pool, lang):
    records = _full_records(gen_pool)[:60]
    assert len(records) >= 40
    for i, record in enumerate(records):
        style = STYLES[i % 3]
        seed = f"rt:{lang}:{i}"
        clean = check(record, _render(record, lang, style, seed))
        assert clean.ok, (clean.reason, record)
        for name, (bad_record, category) in _corruptions(gen_pool, record).items():
            result = check(record, _render(bad_record, lang, style, seed))
            assert not result.ok, (lang, name, i)
            assert category in result.categories() or (
                category == "missing_dates" and "extra_dates" in result.categories()
            ), (lang, name, result)
            assert result.reason


def test_check_result_fields():
    record = CaseRecord(
        offences=[Offence(code="BNS", section="303(2)", max_years=3)],
        custody_start=dt.date(2024, 3, 14),
        reference_date=dt.date(2026, 12, 1),
        first_time_offender=True,
        other_pending_cases=None,
    )
    text = (
        "Arrested 14.03.2024, charged under BNS section 303(2) and section 109(1). Today is "
        "1 December 2026. He was convicted earlier. FIR 10-03-2024."
    )
    res = check(record, text)
    assert isinstance(res, RoundTripResult)
    assert not res.ok
    assert res.missing_sections == []
    assert res.extra_sections == ["BNS 109(1)"]
    assert res.extra_dates == ["2024-03-10"]
    assert res.missing_dates == []
    assert res.flag_mismatches == ["first_time_offender: record=yes text=no"]
    assert "extra sections" in res.reason


def test_unknown_is_accepted_only_when_the_record_value_is_none():
    base = dict(
        offences=[Offence(code="IPC", section="379", max_years=3)],
        custody_start=dt.date(2024, 3, 14),
        reference_date=dt.date(2026, 12, 1),
    )
    text = "Arrested 14/03/2024, section 379 IPC, today 01/12/2026."
    assert check(CaseRecord(**base), text).ok
    assert not check(CaseRecord(**base, first_time_offender=True), text).ok
    stated = text + " He has never been convicted."
    assert not check(CaseRecord(**base), stated).ok  # invented a fact the record leaves null
    assert check(CaseRecord(**base, first_time_offender=True), stated).ok


# --------------------------------------------------------------------------- filter_file


def _adapted(row: dict, enhanced_text: str | None = None, **extra) -> dict:
    """One adapted-export row without the id column (the platform may drop it)."""
    prompt = row["prompt"] if enhanced_text is None else build_prompt(enhanced_text)
    return {
        "original_prompt": row["prompt"],
        "original_completion": row["completion"],
        "enhanced_prompt": prompt,
        "enhanced_completion": row["completion"],
        **extra,
    }


def _write(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return path


def test_filter_file_joins_by_prompt_text_and_reports(tmp_path):
    rows = make_rows(18, "train", seed=77)
    source = write_jsonl(tmp_path / "source.jsonl", rows)

    victim = next(r for r in rows[2:] if r["record"]["custody_start"])
    date_bad = CaseRecord.model_validate(victim["record"])
    shifted = date_bad.model_copy(update={"custody_start": date_bad.custody_start + ONE_DAY})
    bad_text = _render(shifted, victim["lang"], victim["style"], "filter:bad")

    adapted = [_adapted(r) for r in rows if r is not victim]
    adapted.append(_adapted(victim, bad_text))  # custody date shifted
    changed = _adapted(rows[1])
    changed["enhanced_completion"] = changed["enhanced_completion"].replace("{", "{ ", 1)
    adapted.append(changed)  # completion no longer byte-identical (also a duplicate join)
    stranger = {**_adapted(rows[0]), "original_prompt": "not a source prompt at all"}
    adapted.append(stranger)

    res = filter_file(
        _write(tmp_path / "adapted.jsonl", adapted),
        source,
        tmp_path / "ok.jsonl",
        tmp_path / "dropped.jsonl",
    )
    assert res["n_adapted"] == len(adapted)
    assert res["joined_by"]["prompt"] == len(adapted) - 1
    assert res["joined_by"]["none"] == 1
    assert res["drop_reasons"]["unjoined"] == 1
    assert res["drop_reasons"]["missing_dates"] == 1
    assert res["drop_reasons"]["completion_changed"] == 1
    assert res["completion_changed"] == 1
    assert res["n_ok"] + res["n_dropped"] == len(adapted)
    assert res["n_ok"] == len(rows) - 1  # every untouched row passes, the corrupted one does not
    assert res["n_dropped"] == 3
    assert res["duplicate_joins"] == 1
    assert (tmp_path / "ok.summary.json").exists()

    dropped = [
        json.loads(line) for line in (tmp_path / "dropped.jsonl").read_text("utf-8").splitlines()
    ]
    by_reason = {d["verify"]["reason"] for d in dropped}
    assert any("missing dates" in r for r in by_reason)
    assert any(d["source_id"] == victim["id"] for d in dropped)


def test_filter_file_joins_by_id_and_by_note_text(tmp_path):
    rows = make_rows(6, "train", seed=78)
    source = write_jsonl(tmp_path / "source.jsonl", rows)
    by_id = [
        {"id": r["id"], "enhanced_prompt": r["prompt"], "enhanced_completion": r["completion"]}
        for r in rows[:3]
    ]
    by_text = [
        {
            "original_prompt": r["text"],
            "enhanced_prompt": r["prompt"],
            "enhanced_completion": r["completion"],
        }
        for r in rows[3:]
    ]
    res = filter_file(
        _write(tmp_path / "a.jsonl", by_id + by_text),
        source,
        tmp_path / "ok.jsonl",
        tmp_path / "bad.jsonl",
        tmp_path / "summary.json",
    )
    assert res["joined_by"] == {"id": 3, "text": 3}
    assert res["n_ok"] == 6 and res["n_dropped"] == 0
    assert json.loads((tmp_path / "summary.json").read_text("utf-8"))["n_ok"] == 6


def test_filter_file_can_ignore_completion_changes(tmp_path):
    rows = make_rows(3, "train", seed=79)
    source = write_jsonl(tmp_path / "source.jsonl", rows)
    adapted = [_adapted(r, enhanced_completion="{}") for r in rows]
    strict = filter_file(
        _write(tmp_path / "a.jsonl", adapted), source, tmp_path / "ok1.jsonl", tmp_path / "d1.jsonl"
    )
    assert strict["n_ok"] == 0 and strict["completion_changed"] == 3
    loose = filter_file(
        tmp_path / "a.jsonl",
        source,
        tmp_path / "ok2.jsonl",
        tmp_path / "d2.jsonl",
        require_same_completion=False,
    )
    assert loose["n_ok"] == 3 and loose["completion_changed"] == 3


# --------------------------------------------------------------------------- distractors


def _plain_record() -> CaseRecord:
    return CaseRecord(
        offences=[Offence(code="BNS", section="303(2)", max_years=3)],
        custody_start=dt.date(2025, 3, 14),
        fir_date=dt.date(2025, 3, 10),
        reference_date=dt.date(2026, 12, 10),
        first_time_offender=True,
        other_pending_cases=False,
    )


_PLAIN_NOTE = (
    "Accused Ravi Kumar. FIR dated 10-03-2025. Arrested on 14-03-2025. Charged under BNS section "
    "303(2). No previous conviction. No other case is pending. Today is 10-12-2026."
)
_HINDI_NOTE = (
    "BNS धारा 303(2): गिरफ्तारी 14-03-2025, एफआईआर 10-03-2025, आज 10-12-2026। "
    "पहला अपराध है। कोई अन्य मामला लंबित नहीं है।"
)
_CO_ACCUSED = " Co-accused Asha Devi is booked under BNS sections 115(2) and 351(2)."
_HEARING = " Next date in court: 20-01-2027."


def test_the_plain_note_passes_and_extras_without_permission_fail():
    record = _plain_record()
    assert check(record, _PLAIN_NOTE).ok
    res = check(record, _PLAIN_NOTE + _CO_ACCUSED)
    assert not res.ok and res.extra_sections == ["BNS 115(2)", "BNS 351(2)"]
    assert res.categories() == ["extra_sections"]
    res = check(record, _PLAIN_NOTE + _HEARING)
    assert not res.ok and res.extra_dates == ["2027-01-20"]
    assert res.categories() == ["extra_dates"]


def test_allowed_extra_sections_and_dates_pass():
    record = _plain_record()
    note = _PLAIN_NOTE + _CO_ACCUSED + _HEARING
    for sections in ([("BNS", "115(2)"), ("BNS", "351(2)")], ["BNS 115(2)", "bns 351(2)"]):
        for dates in ([dt.date(2027, 1, 20)], ["2027-01-20"]):
            res = check(record, note, allowed_extra_sections=sections, allowed_extra_dates=dates)
            assert res.ok, res.reason
            assert res.extra_sections == [] and res.extra_dates == []
    # a rewrite may also leave a distractor out
    res = check(
        record,
        _PLAIN_NOTE,
        allowed_extra_sections=[("BNS", "115(2)")],
        allowed_extra_dates=["2027-01-20"],
    )
    assert res.ok


def test_anything_not_allowed_still_fails():
    record = _plain_record()
    allowed = {
        "allowed_extra_sections": [("BNS", "115(2)"), ("BNS", "351(2)")],
        "allowed_extra_dates": ["2027-01-20"],
    }
    note = _PLAIN_NOTE + _CO_ACCUSED + _HEARING
    assert check(record, note, **allowed).ok
    # one more section, one more date, and an allowed section number under the other code
    res = check(record, note + " Also BNS section 999.", **allowed)
    assert res.extra_sections == ["BNS 999"] and not res.ok
    res = check(record, note + " Hearing on 21-01-2027.", **allowed)
    assert res.extra_dates == ["2027-01-21"] and not res.ok
    res = check(record, note + " Old case under IPC section 351(2).", **allowed)
    assert res.extra_sections == ["IPC 351(2)"] and not res.ok
    # a partly allowed list: the section that is not allowed is the only one reported
    res = check(
        record,
        note,
        allowed_extra_sections=[("BNS", "115(2)")],
        allowed_extra_dates=["2027-01-20"],
    )
    assert res.extra_sections == ["BNS 351(2)"] and not res.ok


def test_allowed_extras_never_excuse_a_missing_or_changed_real_fact():
    record = _plain_record()
    allowed = {
        "allowed_extra_sections": [("BNS", "115(2)")],
        "allowed_extra_dates": ["2027-01-20"],
    }
    note = _PLAIN_NOTE + " BNS section 115(2). Next date 20-01-2027."
    assert check(record, note, **allowed).ok
    res = check(record, note.replace("14-03-2025", "15-03-2025"), **allowed)
    assert not res.ok and res.missing_dates == ["2025-03-14"] and res.extra_dates == ["2025-03-15"]
    res = check(record, note.replace("303(2)", "304"), **allowed)
    assert not res.ok and res.missing_sections == ["BNS 303(2)"]
    # an allowed date does not stand in for a dropped real date
    res = check(record, note.replace("14-03-2025", "20-01-2027"), **allowed)
    assert res.missing_dates == ["2025-03-14"] and not res.ok


def test_every_generated_row_passes_with_its_own_distractors_only():
    rows = make_rows(400, "train", seed=91, distractor_rate=1.0)
    needs_permission = 0
    for row in rows:
        record = CaseRecord.model_validate(row["record"])
        sections, dates = allowed_from_meta(row["meta"]["distractors"])
        res = check(
            record,
            row["text"],
            allowed_extra_sections=sections,
            allowed_extra_dates=dates,
            lang=row["lang"],
        )
        assert res.ok, (row["id"], res.reason)
        bare = check(record, row["text"])
        if sections or dates:
            needs_permission += 1
            assert not bare.ok
            assert set(bare.categories()) <= {"extra_sections", "extra_dates"}
    assert needs_permission > 300


def test_dominant_script():
    assert dominant_script("Arrested on 14-03-2025 under BNS 303(2).") == "latin"
    assert dominant_script("अभियुक्त को गिरफ्तार किया गया। BNS 303(2)") == "devanagari"
    assert dominant_script("12-03-2025 ... 303(2)") == ""
    assert dominant_script("abc अबस") == "mixed"


@pytest.mark.parametrize(
    ("lang", "text", "ok"),
    [
        ("en", _PLAIN_NOTE, True),
        ("hi-Latn", _PLAIN_NOTE, True),
        ("hi", _PLAIN_NOTE, False),
        ("mr", _PLAIN_NOTE, False),
        ("hi", _HINDI_NOTE, True),
        ("mr", _HINDI_NOTE, True),
        ("en", _HINDI_NOTE, False),
        ("hi-Latn", _HINDI_NOTE, False),
    ],
)
def test_script_mismatch(lang, text, ok):
    res = check(_plain_record(), text, lang=lang)
    if ok:
        assert res.script_mismatch == ""
        assert "script_mismatch" not in res.categories()
    else:
        assert not res.ok
        assert "script_mismatch" in res.categories()
        assert "script_mismatch" in res.reason
        assert res.script_mismatch
        # no lang given, no script check
        assert "script_mismatch" not in check(_plain_record(), text).categories()


def test_script_check_passes_a_right_script_with_right_facts():
    assert check(_plain_record(), _PLAIN_NOTE, lang="en").ok
    assert check(_plain_record(), _PLAIN_NOTE, lang="hi-Latn").ok
    assert check(_plain_record(), _PLAIN_NOTE, lang="xx").ok  # unknown language: not checked


def test_filter_file_keeps_rows_with_distractors_and_drops_a_wrong_script(tmp_path):
    rows = make_rows(40, "train", seed=92, distractor_rate=1.0)
    source = write_jsonl(tmp_path / "source.jsonl", rows)
    adapted = [_adapted(r) for r in rows]
    # one hi row and one en row come back in the other script, facts unchanged
    hi = next(r for r in rows if r["lang"] == "hi")
    en = next(r for r in rows if r["lang"] == "en")
    latin = _render(CaseRecord.model_validate(hi["record"]), "en", "note", "script:1")
    deva = _render(CaseRecord.model_validate(en["record"]), "hi", "note", "script:2")
    adapted[rows.index(hi)] = _adapted(hi, latin)
    adapted[rows.index(en)] = _adapted(en, deva)

    res = filter_file(
        _write(tmp_path / "a.jsonl", adapted), source, tmp_path / "ok.jsonl", tmp_path / "d.jsonl"
    )
    assert res["drop_reasons"]["script_mismatch"] == 2
    dropped = [json.loads(x) for x in (tmp_path / "d.jsonl").read_text("utf-8").splitlines()]
    assert {hi["id"], en["id"]} <= {d["source_id"] for d in dropped}
    # every untouched row, distractors included, is kept
    assert res["n_ok"] == len(rows) - 2


# ------------------------------------------------------------------ distractor binding (review fix)

_BIND_RECORD = CaseRecord(
    offences=[Offence(code="BNS", section="303(2)", max_years=3, life_or_death=False)],
    custody_start=dt.date(2025, 3, 14),
    reference_date=dt.date(2026, 12, 10),
    first_time_offender=True,
    other_pending_cases=False,
)
_BIND_DISTRACTORS = [
    {"kind": "bail_rejected", "date": "2025-06-01", "sections": []},
    {
        "kind": "co_accused",
        "date": None,
        "sections": [["BNS", "351(3)"]],
        "name_roman": "Mohan Lal",
        "name_deva": None,
    },
]
_BIND_NOTE = (
    "Accused Ram Kumar, s/o Shyam Kumar, Patna. Arrested on 14-03-2025. Case under BNS section "
    "303(2). Never convicted before. No other case is pending. The bail application was rejected "
    "on 01-06-2025. Co-accused Mohan Lal is booked under BNS section 351(3). Today is 10-12-2026."
)


def test_binding_keeps_a_faithful_note():
    assert check(_BIND_RECORD, _BIND_NOTE, lang="en", distractors=_BIND_DISTRACTORS).ok


def test_binding_catches_custody_date_swapped_with_a_distractor_date():
    swapped = (
        _BIND_NOTE.replace("14-03-2025", "@")
        .replace("01-06-2025", "14-03-2025")
        .replace("@", "01-06-2025")
    )
    # the old set-only check cannot see it: same dates, same sections
    assert check(
        _BIND_RECORD,
        swapped,
        allowed_extra_sections=[("BNS", "351(3)")],
        allowed_extra_dates=["2025-06-01"],
    ).ok
    res = check(_BIND_RECORD, swapped, distractors=_BIND_DISTRACTORS)
    assert not res.ok and "distractor_misplaced" in res.categories()


def test_binding_catches_a_co_accused_section_moved_onto_the_accused():
    moved = (
        "Accused Ram Kumar, s/o Shyam Kumar, Patna. Arrested on 14-03-2025. Case under BNS "
        "sections 303(2) and 351(3). Never convicted before. No other case is pending. The bail "
        "application was rejected on 01-06-2025. Today is 10-12-2026."
    )
    res = check(_BIND_RECORD, moved, distractors=_BIND_DISTRACTORS)
    assert not res.ok and res.misplaced == ["co_accused section BNS 351(3)"]


def test_binding_accepts_a_dropped_distractor():
    dropped = _BIND_NOTE.replace(" Co-accused Mohan Lal is booked under BNS section 351(3).", "")
    assert check(_BIND_RECORD, dropped, distractors=_BIND_DISTRACTORS).ok


def test_every_generated_row_passes_the_binding_check():
    for row in make_rows(300, "train", seed=93, distractor_rate=1.0):
        res = check(
            CaseRecord.model_validate(row["record"]),
            row["text"],
            lang=row["lang"],
            distractors=row["meta"]["distractors"],
        )
        assert res.ok, (row["id"], res.reason)
