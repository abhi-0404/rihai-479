"""Roman Hindi noise and date formats."""

from __future__ import annotations

import datetime as dt
import random

import pytest

from rihai.gen.noise import (
    LEXICON,
    all_date_variants,
    date_variants,
    format_date,
    noisify,
)


def test_lexicon_contains_the_documented_variants():
    assert {"giraftari", "griftari"} <= set(LEXICON["giraftaari"])
    assert "dhaara" in LEXICON["dhara"]
    assert "tarikh" in LEXICON["tareekh"]
    for canonical, variants in LEXICON.items():
        assert canonical in variants


def test_noisify_varies_spelling_but_keeps_slots_and_unknown_words():
    text = "Giraftaari ki tareekh {custody} hai, dhara {sections} {code} Ramesh"
    outs = {noisify(text, random.Random(s), p=1.0) for s in range(60)}
    assert len(outs) > 5
    for out in outs:
        assert "{custody}" in out and "{sections}" in out and "{code}" in out
        assert "Ramesh" in out
    assert any("riftari" in o.lower() for o in outs)
    assert any("dhaara" in o for o in outs)
    assert noisify(text, random.Random(0), p=0.0) == text


def test_noisify_is_seeded():
    text = "Giraftaari ki tareekh {custody} hai"
    assert noisify(text, random.Random(5), p=0.8) == noisify(text, random.Random(5), p=0.8)


@pytest.mark.parametrize("lang", ["en", "hi", "hi-Latn", "mr"])
def test_format_date_comes_from_variants(lang):
    rng = random.Random(3)
    for day in range(1, 29):
        d = dt.date(2024, 3, day)
        assert format_date(d, lang, rng) in date_variants(d, lang)


def test_documented_date_formats_exist():
    d = dt.date(2024, 3, 14)
    roman = date_variants(d, "hi-Latn")
    for expected in ("14-03-2024", "14/3/24", "14 March 2024", "chaudah march 2024"):
        assert expected in roman, expected
    assert "१४-०३-२०२४" in date_variants(d, "hi")
    assert "14 मार्च 2024" in date_variants(d, "hi")


def test_all_date_variants_sorted_longest_first_and_unique():
    out = all_date_variants(dt.date(2027, 1, 31))
    assert len(out) == len(set(out))
    assert [len(x) for x in out] == sorted((len(x) for x in out), reverse=True)


def test_day_words_cover_every_day():
    for day in range(1, 32):
        assert date_variants(dt.date(2026, 12, day), "hi-Latn")
