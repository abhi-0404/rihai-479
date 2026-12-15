"""Distractor facts: consistency rules, unchanged gold, disjoint train/test wording, rendering."""

from __future__ import annotations

import datetime as dt
import json
import random
import re

import pytest
from typer.testing import CliRunner

from rihai.bench import build as bb
from rihai.cli import app
from rihai.gen import templates_test, templates_train
from rihai.gen.distractors import (
    DEFAULT_DISTRACTOR_RATE,
    KINDS,
    OLD_CASE_OUTCOMES,
    Distractor,
    allowed_extras,
    check_consistency,
    distractors_from_meta,
    sample_distractors,
)
from rihai.gen.export import make_rows
from rihai.gen.names_places import all_pool_words, draw_identity, get_pools
from rihai.gen.noise import all_date_variants
from rihai.gen.render_core import WORDING_KEYS, render_template
from rihai.gen.sampler import sample_records
from rihai.rules.bnss479 import Section479Engine
from rihai.schema import CaseRecord, Code, Offence, Verdict
from rihai.verify.dedup import words
from rihai.verify.extract import extract, normalise_section

TRAIN_LANGS = ("en", "hi", "hi-Latn")
TEST_LANGS = ("en", "hi", "hi-Latn", "mr")
ENGINE = Section479Engine()


@pytest.fixture(scope="module")
def train_rows():
    return make_rows(600, "train", 479)


@pytest.fixture(scope="module")
def train_plain():
    return make_rows(600, "train", 479, distractor_rate=0.0)


@pytest.fixture(scope="module")
def test_rows():
    return make_rows(800, "test", 479, langs=TEST_LANGS)


@pytest.fixture(scope="module")
def test_plain():
    return make_rows(800, "test", 479, langs=TEST_LANGS, distractor_rate=0.0)


def _with(rows):
    return [r for r in rows if r["meta"]["distractors"]]


def _record(**kw) -> CaseRecord:
    base = {
        "offences": [Offence(code=Code.BNS, section="303(2)", max_years=3, life_or_death=False)],
        "custody_start": dt.date(2025, 3, 14),
        "reference_date": dt.date(2026, 12, 10),
        "first_time_offender": True,
        "other_pending_cases": False,
        "fir_date": dt.date(2025, 3, 10),
    }
    base.update(kw)
    return CaseRecord(**base)


# --------------------------------------------------------------------------- sampling


def test_rate_is_about_half_by_default(train_rows, test_rows):
    assert DEFAULT_DISTRACTOR_RATE == 0.5
    for rows in (train_rows, test_rows):
        share = len(_with(rows)) / len(rows)
        assert 0.42 < share < 0.58, share
        sizes = {len(r["meta"]["distractors"]) for r in rows}
        assert sizes == {0, 1, 2, 3}


def test_rate_zero_and_one(gen_pool):
    pools = get_pools("train")
    record = _record()
    assert all(
        not sample_distractors(record, random.Random(i), pools, gen_pool, rate=0.0)
        for i in range(50)
    )
    assert all(
        sample_distractors(record, random.Random(i), pools, gen_pool, rate=1.0) for i in range(50)
    )
    with pytest.raises(ValueError):
        sample_distractors(record, random.Random(1), pools, gen_pool, rate=1.5)


def test_every_row_is_consistent(train_rows, test_rows):
    for row in [*train_rows, *test_rows]:
        record = CaseRecord.model_validate(row["record"])
        ds = distractors_from_meta(row["meta"]["distractors"])
        assert check_consistency(record, ds) == [], row["id"]


def test_consistency_rules_on_many_random_records(gen_pool):
    pools = get_pools("train")
    seen_kinds: set[str] = set()
    for i, (record, _verdict) in enumerate(sample_records(500, "train", 5, pool=gen_pool)):
        ds = sample_distractors(record, random.Random(f"c:{i}"), pools, gen_pool, rate=1.0)
        assert 1 <= len(ds) <= 3
        assert check_consistency(record, ds) == [], (i, record, ds)
        record_dates = {record.custody_start, record.fir_date, record.reference_date}
        for d in ds:
            seen_kinds.add(d.kind)
            if d.date is not None:
                assert d.date not in record_dates
                if d.kind == "next_hearing":
                    assert d.date > record.reference_date
                else:
                    assert d.date < record.reference_date
                    if record.custody_start and d.kind in ("bail_rejected", "remand_extended"):
                        assert d.date > record.custody_start
            for code, section in d.sections:
                assert not gen_pool.is_trackb(code, section)
                assert (code, section) not in {(o.code.value, o.section) for o in record.offences}
            if d.kind == "old_case":
                # never a conviction: it would change first_time_offender
                assert d.outcome in ("acquitted", "discharged")
                anchor = record.custody_start or record.fir_date or record.reference_date
                assert d.year < anchor.year
        if record.custody_start is None:
            assert not {d.kind for d in ds} & {"bail_rejected", "remand_extended"}
        if not record.offences:
            assert not {d.kind for d in ds} & {"co_accused", "old_case"}
    assert seen_kinds == set(KINDS)


def test_old_cases_never_end_in_conviction():
    assert set(OLD_CASE_OUTCOMES) == {"acquitted", "discharged"}
    assert "convicted" not in OLD_CASE_OUTCOMES
    record = _record()
    bad = Distractor("old_case", sections=(("IPC", "323"),), year=2015, outcome="convicted")
    assert any("only acquittal or discharge" in p for p in check_consistency(record, [bad]))


def test_consistency_checker_catches_violations():
    record = _record()
    ref, custody = record.reference_date, record.custody_start
    cases = {
        "date equals custody": Distractor("chargesheet", date=custody),
        "date equals reference": Distractor("bail_rejected", date=ref),
        "hearing in the past": Distractor("next_hearing", date=ref - dt.timedelta(days=3)),
        "past date in the future": Distractor("remand_extended", date=ref + dt.timedelta(days=3)),
        "bail before arrest": Distractor("bail_rejected", date=custody - dt.timedelta(days=2)),
        "section repeats the record": Distractor(
            "co_accused", sections=(("BNS", "303(2)"),), name_roman="Asha Devi", name_deva="x"
        ),
        "modern old case": Distractor(
            "old_case", sections=(("IPC", "323"),), year=2025, outcome="acquitted"
        ),
    }
    for name, d in cases.items():
        assert check_consistency(record, [d]), name
    ok = Distractor("next_hearing", date=ref + dt.timedelta(days=9))
    assert check_consistency(record, [ok]) == []
    same = Distractor("chargesheet", date=custody + dt.timedelta(days=5))
    again = Distractor("bail_rejected", date=custody + dt.timedelta(days=5))
    assert check_consistency(record, [same, again])  # two distractors on one date


def test_skips_what_the_record_cannot_support(gen_pool):
    pools = get_pools("train")
    nothing = _record(custody_start=None, offences=[], fir_date=None)
    for i in range(60):
        kinds = {
            d.kind
            for d in sample_distractors(nothing, random.Random(i), pools, gen_pool, rate=1.0)
        }
        assert kinds <= {"next_hearing", "chargesheet"}, kinds


def test_co_accused_has_another_name_and_the_record_code(gen_pool):
    pools = get_pools("train")
    rng = random.Random(3)
    identity = draw_identity(rng, pools, "en")
    ipc = _record(offences=[Offence(code=Code.IPC, section="379", max_years=3)])
    found = 0
    for i in range(80):
        for d in sample_distractors(
            ipc, random.Random(i), pools, gen_pool, rate=1.0, identity=identity
        ):
            if d.kind == "co_accused":
                found += 1
                assert 1 <= len(d.sections) <= 2
                assert {c for c, _ in d.sections} == {"IPC"}
                assert d.name_roman not in (identity.name_roman, identity.father_roman)
    assert found > 10


def test_dict_round_trip_and_allowed_extras():
    d = Distractor("co_accused", sections=(("BNS", "115(2)"),), name_roman="A B", name_deva="ए बी")
    h = Distractor("next_hearing", date=dt.date(2027, 1, 5))
    assert Distractor.from_dict(d.as_dict()) == d
    assert Distractor.from_dict(h.as_dict()) == h
    sections, dates = allowed_extras([d, h])
    assert sections == {("BNS", "115(2)")} and dates == {dt.date(2027, 1, 5)}
    assert distractors_from_meta(None) == []


# --------------------------------------------------------------------------- gold unchanged


@pytest.mark.parametrize("split", ["train", "test"])
def test_gold_and_facts_do_not_depend_on_distractors(split):
    langs = TEST_LANGS if split == "test" else TRAIN_LANGS
    with_d = make_rows(300, split, 17, langs=langs, distractor_rate=1.0)
    plain = make_rows(300, split, 17, langs=langs, distractor_rate=0.0)
    for a, b in zip(with_d, plain, strict=True):
        for key in ("id", "lang", "style", "record", "verdict", "completion"):
            assert a[key] == b[key], (a["id"], key)
        assert a["meta"]["template_id"] == b["meta"]["template_id"]
        assert a["meta"]["identity"] == b["meta"]["identity"]
        assert b["meta"]["distractors"] == []
        assert a["text"] != b["text"] and len(a["text"]) > len(b["text"])
        record = CaseRecord.model_validate(a["record"])
        assert ENGINE.evaluate(record) == Verdict.model_validate(a["verdict"])


def test_rows_without_a_distractor_keep_their_text(train_rows, train_plain):
    same = 0
    for a, b in zip(train_rows, train_plain, strict=True):
        if not a["meta"]["distractors"]:
            assert a["text"] == b["text"]
            same += 1
    assert same > 200


def test_export_is_deterministic():
    assert make_rows(50, "train", 9) == make_rows(50, "train", 9)
    assert make_rows(50, "train", 9) != make_rows(50, "train", 10)


def test_bench_gold_is_unchanged_by_distractors():
    for name in ("dev", "trackb", "marathi"):
        a = bb.build_slice(name, 479)
        b = bb.build_slice(name, 479, distractor_rate=0.0)
        assert [r["gold"] for r in a] == [r["gold"] for r in b], name
        assert [r["record"] for r in a] == [r["record"] for r in b], name
        assert [r["verdict"] for r in a] == [r["verdict"] for r in b], name
        assert [r["meta"]["identity"] for r in a] == [r["meta"]["identity"] for r in b]
        assert any(r["meta"]["distractors"] for r in a)
        assert not any(r["meta"]["distractors"] for r in b)


# --------------------------------------------------------------------------- wording


def _sentences(wording) -> set[str]:
    return {v for per_lang in wording.values() for variants in per_lang.values() for v in variants}


def _chunks(wording, min_words: int = 4) -> set[str]:
    out = set()
    for lang, per_lang in wording.items():
        if lang == "hi-Latn":
            continue  # Roman Hindi shares ordinary words by nature
        for variants in per_lang.values():
            for v in variants:
                for piece in re.split(r"\{[^}]*\}", v):
                    if len(words(piece)) >= min_words:
                        out.add(" ".join(words(piece)))
    return out


def test_wording_tables_are_complete():
    for wording, langs in (
        (templates_train.DISTRACTOR_WORDING, TRAIN_LANGS),
        (templates_test.DISTRACTOR_WORDING, TEST_LANGS),
    ):
        assert set(wording) == set(langs)
        for lang in langs:
            assert set(wording[lang]) == set(WORDING_KEYS)
            assert all(len(v) >= 2 for v in wording[lang].values())


def test_train_and_test_distractor_wording_are_disjoint():
    train = _sentences(templates_train.DISTRACTOR_WORDING)
    test = _sentences(templates_test.DISTRACTOR_WORDING)
    assert not train & test
    assert not _chunks(templates_train.DISTRACTOR_WORDING) & _chunks(
        templates_test.DISTRACTOR_WORDING
    )
    # and neither distractor wording reuses a sentence of the other side's fact templates
    def parts(templates):
        out = set()
        for t in templates:
            for _k, text in t.parts:
                out.update(text.values() if isinstance(text, dict) else [text])
        return out

    assert not train & parts(templates_test.TEMPLATES)
    assert not test & parts(templates_train.TEMPLATES)


def test_marathi_distractors_exist_only_in_the_test_wording():
    assert "mr" in templates_test.DISTRACTOR_WORDING
    assert "mr" not in templates_train.DISTRACTOR_WORDING


def test_bench_notes_never_carry_train_distractor_wording():
    chunks = _chunks(templates_train.DISTRACTOR_WORDING, min_words=3)
    assert len(chunks) > 10
    for name in ("core", "dev", "trackb"):
        for row in bb.build_slice(name, 479):
            if row["lang"] == "hi-Latn":
                continue
            text = " ".join(words(row["text"]))
            assert not [c for c in chunks if c in text], row["id"]


# --------------------------------------------------------------------------- rendering


def _check_rows(rows, plain):
    """Real facts are all still there and nothing but the distractors was added."""
    for row, base in zip(rows, plain, strict=True):
        ds = distractors_from_meta(row["meta"]["distractors"])
        if not ds:
            continue
        sections, dates = allowed_extras(ds)
        sections = {(c, normalise_section(s)) for c, s in sections}
        got, clean = extract(row["text"]), extract(base["text"])
        assert got.sections == clean.sections | sections, row["id"]
        assert got.dates == clean.dates | dates, row["id"]
        # the two yes/no facts read exactly as in the note without distractors
        assert got.first_offence == clean.first_offence, row["id"]
        assert got.other_cases == clean.other_cases, row["id"]


def test_train_distractors_add_only_their_own_sections_and_dates(train_rows, train_plain):
    _check_rows(train_rows, train_plain)


def test_test_distractors_add_only_their_own_sections_and_dates(test_rows, test_plain):
    assert {r["lang"] for r in _with(test_rows)} == set(TEST_LANGS)
    _check_rows(test_rows, test_plain)


def test_real_facts_still_present_in_every_template():
    record = _record()
    ds = [
        Distractor("next_hearing", date=dt.date(2027, 1, 20)),
        Distractor("bail_rejected", date=dt.date(2025, 6, 2)),
        Distractor(
            "co_accused", sections=(("BNS", "115(2)"),), name_roman="Asha Devi", name_deva="आशा देवी"
        ),
        Distractor("old_case", sections=(("IPC", "323"),), year=2015, outcome="discharged"),
    ]
    for module, split in ((templates_train, "train"), (templates_test, "test")):
        for template in module.TEMPLATES:
            rng = random.Random(5)
            identity = draw_identity(rng, get_pools(split), template.lang)
            plain = render_template(template, record, identity, random.Random(8))
            rendered = render_template(
                template,
                record,
                identity,
                random.Random(8),
                distractors=ds,
                wording=module.DISTRACTOR_WORDING,
            )
            assert rendered.parts_used == plain.parts_used
            assert len(rendered.distractor_texts) == len(ds)
            assert all(t in rendered.text for t in rendered.distractor_texts)
            assert "{" not in rendered.text and "}" not in rendered.text
            rest = rendered.text
            for sentence in rendered.distractor_texts:
                rest = rest.replace(sentence, " ")
            squash = r"[\s;\-]+"
            assert re.sub(squash, "", rest) == re.sub(squash, "", plain.text), template.id


def test_placement_varies_between_before_and_after(train_rows):
    before = after = 0
    for row in _with(train_rows):
        text = row["text"]
        for d in row["meta"]["distractors"]:
            if d["kind"] != "next_hearing":
                continue
            date = dt.date.fromisoformat(d["date"])
            at = min((text.find(v) for v in all_date_variants(date) if v in text), default=-1)
            assert at >= 0
            if at < len(text) / 2:
                before += 1
            else:
                after += 1
    assert before > 10 and after > 10


def test_distractor_rendering_does_not_depend_on_the_name():
    record = _record()
    ds = [Distractor("next_hearing", date=dt.date(2027, 1, 20))]
    pools = get_pools("test")
    texts = []
    for seed in (1, 2):
        rng = random.Random(seed)
        identity = draw_identity(rng, pools, "en")
        out = templates_test.render(
            record, identity, lang="en", style="note", rng=random.Random(4), distractors=ds
        )
        texts.append(out.distractor_texts)
    assert texts[0] == texts[1]


def test_distractor_names_come_from_the_split_pool(train_rows, test_rows):
    train_words = all_pool_words(get_pools("train"))
    test_words = all_pool_words(get_pools("test"))
    for rows, mine, other in (
        (train_rows, train_words, test_words),
        (test_rows, test_words, train_words),
    ):
        seen = 0
        for row in rows:
            for d in row["meta"]["distractors"]:
                if d["kind"] == "co_accused":
                    seen += 1
                    parts = set(d["name_roman"].split())
                    assert parts <= mine and not parts & other
        assert seen > 10


def test_cli_distractor_rate_option(tmp_path):
    runner = CliRunner()
    for rate, expect_some in (("0", False), ("1", True)):
        out = tmp_path / rate
        res = runner.invoke(
            app,
            ["gen", "--n", "40", "--sample", "0", "--out-dir", str(out), "--distractor-rate", rate],
        )
        assert res.exit_code == 0, res.output
        rows = [json.loads(x) for x in (out / "train.jsonl").read_text("utf-8").splitlines()]
        assert any(r["meta"]["distractors"] for r in rows) == expect_some
        if rate == "1":
            assert all(r["meta"]["distractors"] for r in rows)
