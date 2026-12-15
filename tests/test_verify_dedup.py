"""Dedup: exact and 13-gram overlap between two text sets."""

from __future__ import annotations

import json

from rihai.verify.dedup import compare, compare_files, shingles, words

TRAIN = [
    "Ram Kumar son of Shyam Kumar of Siwan was arrested on 14-03-2024 under section 303(2) "
    "of the BNS and no other case is pending against him.",
    "Sita Devi has been in jail since 02/01/2025 for section 109(1) BNS and she was convicted "
    "once before by a court in Patna district.",
    "Mohit Pasi, resident of Gopalganj, was held on 09-02-2019 under IPC 274 and 474, he has "
    "no other case.",
]


def test_exact_duplicates_ignore_case_spacing_and_punctuation():
    test = [
        "A completely different note about nothing in common with anything else here at all today.",
        TRAIN[1].upper().replace(" ", "  "),
    ]
    report = compare(test, TRAIN)
    assert [(h.a_index, h.b_index) for h in report.exact] == [(1, 1)]
    assert report.ngram == []
    assert report.flagged_a == {1}


def test_13gram_overlap_is_found_and_fraction_reported():
    # plant a 13-word snippet of TRAIN[0] inside an otherwise new note
    snippet = " ".join(words(TRAIN[0])[3:16])
    assert len(snippet.split()) == 13
    planted = (
        f"Totally new first sentence about a different person and place. {snippet} "
        "Then more new words."
    )
    clean = (
        "Anita Rao was arrested last week under another section and has two other cases "
        "pending now."
    )
    report = compare([clean, planted], TRAIN)
    assert report.exact == []
    assert [(h.a_index, h.b_index) for h in report.ngram] == [(1, 0)]
    hit = report.ngram[0]
    assert hit.shared >= 1 and 0 < hit.fraction < 1
    assert report.flagged_a == {1}


def test_twelve_shared_words_are_not_enough():
    snippet = " ".join(words(TRAIN[0])[3:15])  # 12 words
    other = f"Alpha beta gamma. {snippet} delta epsilon zeta eta theta iota."
    assert compare([other], TRAIN).ngram == []
    assert compare([other], TRAIN, n=12).ngram != []


def test_min_fraction_filters_small_overlaps():
    snippet = " ".join(words(TRAIN[0])[3:16])
    planted = f"{snippet} " + " ".join(f"w{i}" for i in range(60))
    assert compare([planted], TRAIN, min_fraction=0.5).ngram == []
    assert len(compare([planted], TRAIN, min_fraction=0.0).ngram) == 1


def test_devanagari_and_short_texts():
    a = ["पहला अपराध: हाँ"]
    b = ["अन्य मुकदमे लंबित: नहीं", "पहला अपराध: हाँ।"]
    report = compare(a, b)
    assert [(h.a_index, h.b_index) for h in report.exact] == [(0, 1)]
    assert shingles([]) == set()
    assert len(shingles(words("one two three"))) == 1


def test_compare_files_reads_jsonl_text_field(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_text(
        "".join(json.dumps({"text": t, "id": i}) + "\n" for i, t in enumerate([TRAIN[2], "new"])),
        encoding="utf-8",
    )
    b.write_text("".join(json.dumps({"text": t}) + "\n" for t in TRAIN), encoding="utf-8")
    report = compare_files(a, b)
    assert report.summary()["exact_duplicates"] == 1
    assert report.summary()["flagged_a_indices"] == [0]
    assert json.dumps(report.to_dict())
