"""Sampler: class mix, determinism, split hygiene, era and date constraints."""

from __future__ import annotations

import datetime as dt

import pytest

from rihai.gen.sampler import (
    CLASS_NAMES,
    CUSTODY_MIN,
    WINDOW_END,
    WINDOW_START,
    Mix,
    class_counts,
    class_of,
    sample_records,
)
from rihai.rules.bnss479 import BNSS_COMMENCEMENT, Section479Engine
from rihai.schema import Code, Status

TARGET = {
    "boundary": 0.20,
    "life_death": 0.15,
    "other_pending": 0.15,
    "insufficient": 0.10,
    "normal": 0.40,
}


def test_class_mix_within_two_percent_on_5000(gen_pool):
    pairs = sample_records(5000, "train", seed=11, pool=gen_pool)
    counts = class_counts(pairs)
    assert sum(counts.values()) == 5000
    for name in CLASS_NAMES:
        assert abs(counts[name] / 5000 - TARGET[name]) <= 0.02, (name, counts)


def test_test_split_mix_and_normal_now_on_date_balance(gen_pool):
    pairs = sample_records(2000, "test", seed=12, pool=gen_pool)
    counts = class_counts(pairs)
    for name in CLASS_NAMES:
        assert abs(counts[name] / 2000 - TARGET[name]) <= 0.02, (name, counts)
    normal = [v.status for r, v in pairs if class_of(r, v) == "normal"]
    now = normal.count(Status.ELIGIBLE_NOW) / len(normal)
    assert 0.45 <= now <= 0.55


def test_custom_mix_is_respected(gen_pool):
    mix = Mix(boundary=0.5, life_death=0.1, other_pending=0.1, insufficient=0.1)
    counts = class_counts(sample_records(1000, "train", seed=1, mix=mix, pool=gen_pool))
    assert counts["boundary"] == 500
    assert counts["normal"] == 200


def test_mix_over_one_is_rejected():
    with pytest.raises(ValueError):
        Mix(boundary=0.6, life_death=0.3, other_pending=0.2)


def test_gold_verdict_is_the_default_engine_and_facts_are_consistent(gen_pool):
    engine = Section479Engine()
    for record, verdict in sample_records(1500, "train", seed=2, pool=gen_pool):
        assert engine.evaluate(record) == verdict
        ref = record.reference_date
        assert WINDOW_START <= ref <= WINDOW_END
        if record.custody_start is not None:
            assert CUSTODY_MIN <= record.custody_start <= ref
            if record.fir_date is not None:
                assert record.fir_date <= record.custody_start
        keys = [(o.code, o.section) for o in record.offences]
        assert len(keys) == len(set(keys)), "duplicate offence in one record"
        assert len(record.offences) <= 3
        codes = {o.code for o in record.offences}
        assert len(codes) <= 1
        if record.fir_date is not None and codes:
            era_ipc = record.fir_date < BNSS_COMMENCEMENT
            assert (codes == {Code.IPC}) == era_ipc
        for o in record.offences:
            if not o.life_or_death:
                assert o.max_years is not None and o.max_years > 0


def test_boundary_records_sit_within_three_days(gen_pool):
    seen_offsets = set()
    for record, verdict in sample_records(1000, "train", seed=3, pool=gen_pool):
        if class_of(record, verdict) == "boundary":
            offset = (record.reference_date - verdict.eligible_from).days
            assert -3 <= offset <= 3
            seen_offsets.add(offset)
    assert seen_offsets == set(range(-3, 4))


def test_definite_exclusions_can_have_missing_facts(gen_pool):
    pairs = sample_records(2000, "train", seed=4, pool=gen_pool)
    life = [(r, v) for r, v in pairs if v.status == Status.EXCLUDED_LIFE_OR_DEATH]
    assert any(r.custody_start is None for r, _ in life)
    assert all(v.missing_facts == [] for _, v in life)
    insufficient = [(r, v) for r, v in pairs if v.status == Status.INSUFFICIENT_INFO]
    assert all(v.missing_facts for _, v in insufficient)


def test_multi_offence_share_and_eras(gen_pool):
    pairs = sample_records(3000, "train", seed=5, pool=gen_pool)
    with_offences = [r for r, _ in pairs if r.offences]
    multi = sum(len(r.offences) > 1 for r in with_offences) / len(with_offences)
    assert 0.28 <= multi <= 0.42
    ipc = sum(r.offences[0].code == Code.IPC for r in with_offences) / len(with_offences)
    assert 0.10 <= ipc <= 0.35
    mix = Mix(multi_offence_share=0.0)
    no_multi = sample_records(300, "train", seed=5, mix=mix, pool=gen_pool)
    assert all(len(r.offences) <= 1 for r, _ in no_multi)


def test_deterministic_and_seed_sensitive(gen_pool):
    a = sample_records(200, "train", seed=7, pool=gen_pool)
    b = sample_records(200, "train", seed=7, pool=gen_pool)
    c = sample_records(200, "train", seed=8, pool=gen_pool)
    assert a == b
    assert a != c
    dev = sample_records(50, "dev", seed=7, pool=gen_pool)
    assert dev != sample_records(50, "train", seed=7, pool=gen_pool)


def test_train_and_dev_never_use_track_b(gen_pool):
    assert gen_pool.trackb, "pool has no Track B sections to test against"
    for split in ("train", "dev"):
        for record, _ in sample_records(2000, split, seed=6, pool=gen_pool):
            for o in record.offences:
                assert not gen_pool.is_trackb(o.code, o.section), (split, o.code, o.section)


def test_test_split_uses_track_b_for_about_a_fifth(gen_pool):
    pairs = sample_records(1500, "test", seed=6, pool=gen_pool)
    with_offences = [r for r, _ in pairs if r.offences]
    share = sum(
        any(gen_pool.is_trackb(o.code, o.section) for o in r.offences) for r in with_offences
    ) / len(with_offences)
    assert 0.12 <= share <= 0.30


def test_works_against_the_in_test_fixture_pool(small_pool):
    pairs = sample_records(600, "train", seed=9, pool=small_pool)
    counts = class_counts(pairs)
    for name in CLASS_NAMES:
        assert abs(counts[name] / 600 - TARGET[name]) <= 0.02
    for record, _ in pairs:
        for o in record.offences:
            assert not small_pool.is_trackb(o.code, o.section)


def test_window_constants():
    assert dt.date(2026, 11, 1) == WINDOW_START and dt.date(2027, 3, 31) == WINDOW_END
