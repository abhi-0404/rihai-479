"""Structured case-record sampler with a controlled class mix.

`sample_records(n, split, seed, mix)` returns `(CaseRecord, Verdict)` pairs. The gold verdict is
always the Section479Engine with the default config (the sampler never depends on a non-default
switch). Class quotas are exact (largest remainder), so the realised mix equals the requested mix to
within one record. Each record is rejection-checked: the engine's verdict must fall in the class the
quota asked for.

Classes (see `class_of`):
  boundary       ELIGIBLE_* and the reference date is within 3 days of eligible_from
  life_death     EXCLUDED_LIFE_OR_DEATH
  other_pending  EXCLUDED_MULTIPLE_CASES
  insufficient   INSUFFICIENT_INFO
  normal         ELIGIBLE_NOW or ELIGIBLE_ON_DATE, more than 3 days from the threshold

Splits: "train" and "dev" never use Track B sections. "test" uses Track B sections (the held-out
open-book track) in `mix.trackb_share` of its records.

Offence maximum terms and life/death flags come from the offence tables. A record's Offence always
carries them (they are table facts, not narrative facts); whether a narrative states them is the
renderer's choice (Track B notes do, Track A notes do not).
"""

from __future__ import annotations

import datetime as dt
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from rihai.rules.bnss479 import BNSS_COMMENCEMENT, Section479Engine
from rihai.schema import CaseRecord, Code, Offence, Status, Verdict

Split = Literal["train", "dev", "test"]

WINDOW_START = dt.date(2026, 11, 1)
WINDOW_END = dt.date(2027, 3, 31)
CUSTODY_MIN = dt.date(2019, 1, 1)
IPC_CUSTODY_MAX = dt.date(2025, 12, 31)
BOUNDARY_DAYS = 3
MAX_ATTEMPTS = 600

CLASS_NAMES = ("boundary", "life_death", "other_pending", "insufficient", "normal")


# --------------------------------------------------------------------------- offence pool


@dataclass(frozen=True)
class SectionInfo:
    code: Code
    section: str
    max_years: float | None
    life_or_death: bool


class OffencePool:
    """Sections the sampler may charge, plus the Track B (held-out) set."""

    def __init__(
        self,
        sections: list[SectionInfo] | tuple[SectionInfo, ...],
        trackb: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
        common: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
    ):
        seen: set[tuple[Code, str]] = set()
        unique = []
        for info in sections:
            key = (info.code, info.section)
            if key not in seen:
                seen.add(key)
                unique.append(info)
        self.sections = tuple(unique)
        self.trackb = frozenset((Code(c), s) for c, s in trackb)
        self.common = frozenset((Code(c), s) for c, s in common)

    def is_trackb(self, code: Code | str, section: str) -> bool:
        return (Code(code), section) in self.trackb

    def is_common(self, info: SectionInfo) -> bool:
        return (info.code, info.section) in self.common

    def candidates(self, code: Code, *, life: bool, trackb: bool) -> list[SectionInfo]:
        out = []
        for info in self.sections:
            if info.code != code or info.life_or_death != life:
                continue
            if not life and (info.max_years is None or info.max_years <= 0):
                continue
            if self.is_trackb(info.code, info.section) != trackb:
                continue
            out.append(info)
        return out

    def codes(self) -> set[Code]:
        return {s.code for s in self.sections}


@lru_cache(maxsize=1)
def default_pool() -> OffencePool:
    """The pool built from rihai/tables (never edited by the generator)."""
    from rihai.gen.pool_loader import pool_from_tables

    return pool_from_tables()


# --------------------------------------------------------------------------- mix


@dataclass(frozen=True)
class Mix:
    boundary: float = 0.20
    life_death: float = 0.15
    other_pending: float = 0.15
    insufficient: float = 0.10
    normal_now_share: float = 0.5  # of the normal class, share that is ELIGIBLE_NOW
    multi_offence_share: float = 0.35  # records with 2 or 3 offences
    ipc_share: float = 0.25  # IPC-era records
    first_time_share: float = 0.45  # first_time_offender True, where present
    partial_facts_share: float = (
        0.12  # chance a fact is left out where the verdict does not need it
    )
    fir_date_share: float = 0.75
    trackb_share: float = 0.20  # test split only
    common_share: float = 0.40  # chance an offence is drawn from the "common" subset when it can

    @property
    def normal(self) -> float:
        return 1.0 - self.boundary - self.life_death - self.other_pending - self.insufficient

    def __post_init__(self) -> None:
        if self.normal < -1e-9:
            raise ValueError("class shares add up to more than 1")


def _quotas(n: int, mix: Mix) -> dict[str, int]:
    """Largest-remainder allocation of n records to the six generation categories."""
    normal = max(mix.normal, 0.0)
    shares = {
        "boundary": mix.boundary,
        "life_death": mix.life_death,
        "other_pending": mix.other_pending,
        "insufficient": mix.insufficient,
        "normal_now": normal * mix.normal_now_share,
        "normal_on_date": normal * (1 - mix.normal_now_share),
    }
    raw = {k: v * n for k, v in shares.items()}
    counts = {k: math.floor(v) for k, v in raw.items()}
    leftover = n - sum(counts.values())
    for key in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[:leftover]:
        counts[key] += 1
    return counts


# --------------------------------------------------------------------------- classification


def class_of(record: CaseRecord, verdict: Verdict) -> str:
    """Class of a (record, verdict) pair, one of CLASS_NAMES."""
    status = verdict.status
    if status == Status.INSUFFICIENT_INFO:
        return "insufficient"
    if status == Status.EXCLUDED_LIFE_OR_DEATH:
        return "life_death"
    if status == Status.EXCLUDED_MULTIPLE_CASES:
        return "other_pending"
    assert verdict.eligible_from is not None
    if abs((record.reference_date - verdict.eligible_from).days) <= BOUNDARY_DAYS:
        return "boundary"
    return "normal"


# --------------------------------------------------------------------------- generation helpers

_ENGINE = Section479Engine()


def _eligible_from(offences: list[Offence], first: bool, custody: dt.date) -> dt.date:
    probe = CaseRecord(
        offences=offences,
        custody_start=custody,
        reference_date=custody + dt.timedelta(days=36500),
        first_time_offender=first,
        other_pending_cases=False,
    )
    result = _ENGINE.evaluate(probe).eligible_from
    assert result is not None
    return result


def _custody_for(offences: list[Offence], first: bool, target: dt.date) -> dt.date:
    """A custody start whose engine threshold date is (as near as possible to) `target`."""
    governing = max(o.max_years for o in offences if o.max_years is not None)
    fraction = 1 / 3 if first else 1 / 2
    start = target - dt.timedelta(days=round(governing * fraction * 365.2425))
    for _ in range(4):
        diff = (target - _eligible_from(offences, first, start)).days
        if diff == 0:
            break
        start += dt.timedelta(days=diff)
    return start


def _rand_date(rng: random.Random, lo: dt.date, hi: dt.date) -> dt.date:
    return lo + dt.timedelta(days=rng.randint(0, (hi - lo).days))


def _draw_offences(
    rng: random.Random,
    pool: OffencePool,
    code: Code,
    n: int,
    *,
    need_life: bool,
    trackb: bool,
    common_share: float = 0.0,
) -> list[Offence] | None:
    """n distinct offences (no section repeated). need_life: at least one life/death offence;
    otherwise none. trackb: the first offence is a Track B section (test split only); every other
    offence is a non-Track-B section."""
    first_pool = pool.candidates(code, life=need_life, trackb=trackb)
    rest_non_life = pool.candidates(code, life=False, trackb=False)
    rest_life = pool.candidates(code, life=True, trackb=False) if need_life else []
    if not first_pool:
        return None

    def choose(options: list[SectionInfo]) -> SectionInfo:
        common = [s for s in options if pool.is_common(s)]
        if common and rng.random() < common_share:
            return rng.choice(common)
        return rng.choice(options)

    picks = [choose(first_pool)]
    while len(picks) < n:
        use_life = bool(rest_life) and rng.random() < 0.3
        options = [s for s in (rest_life if use_life else rest_non_life) if s not in picks]
        if not options:
            break
        picks.append(choose(options))
    rng.shuffle(picks)
    return [
        Offence(
            code=p.code,
            section=p.section,
            max_years=p.max_years,
            life_or_death=p.life_or_death,
        )
        for p in picks
    ]


def _fir_date(rng: random.Random, era: Code, custody: dt.date | None, ref: dt.date) -> dt.date:
    """Registration date consistent with the era: IPC-era before 1 Jul 2024, BNS-era on or after."""
    ipc_last = BNSS_COMMENCEMENT - dt.timedelta(days=1)
    if custody is not None:
        lag = dt.timedelta(days=rng.randint(0, 30))
        if era == Code.IPC:
            return min(max(custody - lag, CUSTODY_MIN), ipc_last)
        return max(custody - lag, BNSS_COMMENCEMENT)
    if era == Code.IPC:
        return _rand_date(rng, CUSTODY_MIN, ipc_last)
    return _rand_date(rng, BNSS_COMMENCEMENT, ref - dt.timedelta(days=1))


def _custody_range(era: Code, ref: dt.date) -> tuple[dt.date, dt.date]:
    if era == Code.IPC:
        return CUSTODY_MIN, min(IPC_CUSTODY_MAX, ref)
    return BNSS_COMMENCEMENT, ref


def _log_uniform_days(rng: random.Random, lo: int, hi: int) -> int:
    return int(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _try_case(
    rng: random.Random, category: str, split: str, mix: Mix, pool: OffencePool
) -> tuple[CaseRecord, Verdict] | None:
    ref = _rand_date(rng, WINDOW_START, WINDOW_END)
    codes = pool.codes()
    era = Code.IPC if (Code.IPC in codes and rng.random() < mix.ipc_share) else Code.BNS
    if era not in codes:
        era = next(iter(codes))
    trackb = split == "test" and bool(pool.trackb) and rng.random() < mix.trackb_share
    n_off = 1
    if rng.random() < mix.multi_offence_share:
        n_off = 2 if rng.random() < 0.7 else 3
    life_class = category == "life_death"
    offences = _draw_offences(
        rng,
        pool,
        era,
        n_off,
        need_life=life_class,
        trackb=trackb,
        common_share=mix.common_share,
    )
    if offences is None:
        return None

    first: bool | None = rng.random() < mix.first_time_share
    pending: bool | None = False
    custody: dt.date | None
    lo, hi = _custody_range(era, ref)
    eligible_cat = category in ("boundary", "normal_now", "normal_on_date")

    if eligible_cat:
        assert first is not None
        if category == "boundary":
            target = _rand_date(rng, WINDOW_START - dt.timedelta(days=3), WINDOW_END)
            custody = _custody_for(offences, first, target)
            if not lo <= custody <= hi:
                return None
            ref = _eligible_from(offences, first, custody) + dt.timedelta(
                days=rng.randint(-BOUNDARY_DAYS, BOUNDARY_DAYS)
            )
            if not WINDOW_START <= ref <= WINDOW_END:
                return None
        else:
            delta = _log_uniform_days(rng, 4, 900 if category == "normal_now" else 700)
            if category == "normal_on_date":
                delta = -delta
            custody = _custody_for(offences, first, ref - dt.timedelta(days=delta))
            if not lo <= custody <= min(hi, ref):
                return None
    else:
        custody = _rand_date(rng, lo, min(hi, ref))
        partial = mix.partial_facts_share
        if category == "life_death":
            pending = rng.random() < 0.3
            if rng.random() < partial:
                custody = None
            if rng.random() < partial:
                first = None
            if rng.random() < partial:
                pending = None
        elif category == "other_pending":
            pending = True
            if rng.random() < partial:
                custody = None
            if rng.random() < partial:
                first = None
        elif category == "insufficient":
            missing = _draw_missing(rng)
            if "custody_start" in missing:
                custody = None
            if "first_time_offender" in missing:
                first = None
            if "other_pending_cases" in missing:
                pending = None
            if "offences" in missing:
                offences = []

    fir = _fir_date(rng, era, custody, ref) if rng.random() < mix.fir_date_share else None
    record = CaseRecord(
        offences=offences,
        custody_start=custody,
        reference_date=ref,
        first_time_offender=first,
        other_pending_cases=pending,
        fir_date=fir,
    )
    verdict = _ENGINE.evaluate(record)
    wanted = {"normal_now": "normal", "normal_on_date": "normal"}.get(category, category)
    if class_of(record, verdict) != wanted:
        return None
    if category == "normal_now" and verdict.status != Status.ELIGIBLE_NOW:
        return None
    if category == "normal_on_date" and verdict.status != Status.ELIGIBLE_ON_DATE:
        return None
    return record, verdict


_MISSING_SETS: list[tuple[tuple[str, ...], float]] = [
    (("custody_start",), 0.30),
    (("first_time_offender",), 0.20),
    (("other_pending_cases",), 0.20),
    (("offences",), 0.08),
    (("custody_start", "first_time_offender"), 0.06),
    (("custody_start", "other_pending_cases"), 0.06),
    (("first_time_offender", "other_pending_cases"), 0.05),
    (("custody_start", "first_time_offender", "other_pending_cases"), 0.05),
]


def _draw_missing(rng: random.Random) -> tuple[str, ...]:
    sets, weights = zip(*_MISSING_SETS, strict=True)
    return rng.choices(sets, weights=weights)[0]


# --------------------------------------------------------------------------- public API


def sample_records(
    n: int,
    split: Split = "train",
    seed: int = 479,
    mix: Mix | None = None,
    pool: OffencePool | None = None,
) -> list[tuple[CaseRecord, Verdict]]:
    """n gold (CaseRecord, Verdict) pairs for `split`, deterministic given (n, split, seed, mix)."""
    if split not in ("train", "dev", "test"):
        raise ValueError(f"unknown split {split!r}")
    mix = mix or Mix()
    pool = pool or default_pool()

    quotas = _quotas(n, mix)
    categories = [cat for cat, count in quotas.items() for _ in range(count)]
    random.Random(f"rihai-gen:{seed}:{split}:order").shuffle(categories)

    out: list[tuple[CaseRecord, Verdict]] = []
    for index, category in enumerate(categories):
        rng = random.Random(f"rihai-gen:{seed}:{split}:{index}")
        for _ in range(MAX_ATTEMPTS):
            result = _try_case(rng, category, split, mix, pool)
            if result is not None:
                out.append(result)
                break
        else:
            raise RuntimeError(
                f"could not generate a {category!r} record in {MAX_ATTEMPTS} attempts: "
                "check that the offence pool has enough non-life and life sections"
            )
    return out


def class_counts(pairs: list[tuple[CaseRecord, Verdict]]) -> dict[str, int]:
    counts = dict.fromkeys(CLASS_NAMES, 0)
    for record, verdict in pairs:
        counts[class_of(record, verdict)] += 1
    return counts
