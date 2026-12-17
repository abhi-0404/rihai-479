"""expand_abbreviations: each rule, word boundaries, untouched text, idempotence."""

from __future__ import annotations

import pytest

from rihai.eval.normalize import expand_abbreviations, has_abbreviation


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("arrested u/s 303(2) BNS", "arrested under section 303(2) BNS"),
        ("arrested U/S 303(2) BNS", "arrested under section 303(2) BNS"),
        ("DOA 14.03.2026", "date of arrest 14.03.2026"),
        ("JC extended on 02.04.2026", "judicial custody extended on 02.04.2026"),
        ("PS Kotwali registered FIR 12/2026", "police station Kotwali registered FIR 12/2026"),
    ],
)
def test_each_rule(raw: str, expected: str) -> None:
    assert expand_abbreviations(raw) == expected


def test_all_rules_in_one_note() -> None:
    raw = "PS Civil Lines, u/s 318(4), DOA 05.01.2026, JC since 06.01.2026."
    assert expand_abbreviations(raw) == (
        "police station Civil Lines, under section 318(4), date of arrest 05.01.2026, "
        "judicial custody since 06.01.2026."
    )


def test_punctuation_and_newline_neighbours() -> None:
    assert expand_abbreviations("(DOA)") == "(date of arrest)"
    assert expand_abbreviations("x\nJC.") == "x\njudicial custody."
    assert expand_abbreviations("u/s.") == "under section."
    assert expand_abbreviations("u/s-103") == "under section-103"


@pytest.mark.parametrize(
    "text",
    [
        "PSI Sharma",  # longer word
        "UPS battery",  # inside a word
        "JCB machine",
        "DOAB region",
        "ADOA",
        "TJC",
        "u/sec 303",
        "bu/s 12",
        "a/u/s",
        "u/s/o",
        "doa jc ps",  # lower case: not an abbreviation here
        "Doa Jc Ps",
        "U/s 303",  # mixed case is not in the rule list
        "u/S 303",
        "P.S. Kotwali",
        "J.C. 5 din",
        "PS2",
        "JC_1",
    ],
)
def test_word_boundaries_leave_text_alone(text: str) -> None:
    assert expand_abbreviations(text) == text


def test_dates_and_section_numbers_untouched() -> None:
    raw = "FIR 45/2026 dated 2026-03-14, sections 303(2), 115(2), 351(3); bail 12.04.2026."
    assert expand_abbreviations(raw) == raw


def test_devanagari_and_roman_hindi_untouched_otherwise() -> None:
    hindi = "आरोपी को 14.03.2026 को गिरफ्तार किया गया, धारा 303(2) के तहत।"
    roman = "Aaropi ko 14.03.2026 ko giraftar kiya gaya, dhara 303(2) ke tahat."
    assert expand_abbreviations(hindi) == hindi
    assert expand_abbreviations(roman) == roman
    mixed = "थाना PS कोतवाली, JC में है, DOA 14.03.2026 u/s 303(2)"
    assert expand_abbreviations(mixed) == (
        "थाना police station कोतवाली, judicial custody में है, date of arrest 14.03.2026 "
        "under section 303(2)"
    )


def test_devanagari_neighbour_is_not_a_word_character() -> None:
    assert expand_abbreviations("उसेJC में") == "उसेjudicial custody में"
    assert expand_abbreviations("PSने") == "police stationने"


def test_empty_and_plain_text() -> None:
    assert expand_abbreviations("") == ""
    assert expand_abbreviations("nothing to expand here") == "nothing to expand here"


@pytest.mark.parametrize(
    "raw",
    [
        "PS Kotwali u/s 303(2) U/S 115, DOA 14.03.2026, JC 20.03.2026",
        "already: under section 303, date of arrest, judicial custody, police station",
        "",
    ],
)
def test_idempotent(raw: str) -> None:
    once = expand_abbreviations(raw)
    assert expand_abbreviations(once) == once
    assert not has_abbreviation(once)


def test_has_abbreviation() -> None:
    assert has_abbreviation("JC ext")
    assert has_abbreviation("a u/s 3")
    assert not has_abbreviation("PSI JCB")
