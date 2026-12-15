"""Distractor facts: true but irrelevant details that real jail case files carry.

A clean synthetic note states only the facts the Section 479 rule needs, so a regex extractor
scores about 97% on it. Real notes also mention the next hearing, a rejected bail application, an
extended remand, the chargesheet, a co-accused and an old case that ended long ago. Those details
look like the facts the rule needs (they carry dates, sections and the word "case") but change none
of them, so the gold label is unchanged and stays exactly verifiable.

`sample_distractors(record, rng, pools)` draws 0-3 distractors for one record. They are stored in
the row metadata (`meta["distractors"]`, never in CaseRecord) and rendered by render_core with the
wording of the train or the test template module. The verifier receives their sections and dates as
`allowed_extra_sections` / `allowed_extra_dates`, so a legitimate distractor is not mistaken for an
invented fact.

Consistency rules (all enforced here and checked by tests/test_gen_distractors.py):
  * An old case always ENDED in acquittal or discharge. A conviction is never a distractor: it would
    change first_time_offender. A disposed case never makes other_pending_cases true.
  * A distractor date never equals custody_start, fir_date or reference_date, nor another distractor
    date. A next hearing is after the reference date; every other date is before it (and after the
    arrest / FIR where the record has one).
  * Distractor sections never repeat a section of the record (same code and section) nor each other,
    and are never Track B sections (those stay held out of training). A co-accused is charged under
    the record's own code; an old case (year before 2024) is charged under the IPC.
  * No distractor that could be read as the missing fact itself: bail and remand dates are skipped
    when custody_start is unknown, and sections of a co-accused or an old case are skipped when the
    record lists no offence.
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rihai.gen.names_places import Identity, Pools, draw_identity
from rihai.gen.sampler import OffencePool, default_pool
from rihai.schema import CaseRecord, Code

DEFAULT_DISTRACTOR_RATE = 0.5  # share of rows that get at least one distractor
COUNT_WEIGHTS = ((1, 0.55), (2, 0.30), (3, 0.15))  # how many, given at least one

KINDS = (
    "next_hearing",
    "bail_rejected",
    "remand_extended",
    "chargesheet",
    "co_accused",
    "old_case",
)
OLD_CASE_OUTCOMES = ("acquitted", "discharged")  # never a conviction

OLD_CASE_YEAR_MIN = 2004
OLD_CASE_YEAR_MAX = 2022
HEARING_DAYS = (7, 60)  # next hearing: this many days after the reference date
FALLBACK_WINDOW_DAYS = 300  # past-date window when the record has no custody date and no FIR date


@dataclass(frozen=True)
class Distractor:
    """One distractor. Only the fields of its kind are set."""

    kind: str
    date: dt.date | None = None
    sections: tuple[tuple[str, str], ...] = ()  # (code, section), all of one code
    name_roman: str | None = None
    name_deva: str | None = None
    year: int | None = None
    outcome: str | None = None  # old_case only: "acquitted" or "discharged"

    @property
    def wording_key(self) -> str:
        return f"{self.kind}_{self.outcome}" if self.outcome else self.kind

    @property
    def code(self) -> str | None:
        return self.sections[0][0] if self.sections else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "date": self.date.isoformat() if self.date else None,
            "sections": [list(s) for s in self.sections],
            "name_roman": self.name_roman,
            "name_deva": self.name_deva,
            "year": self.year,
            "outcome": self.outcome,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Distractor:
        return cls(
            kind=data["kind"],
            date=dt.date.fromisoformat(data["date"]) if data.get("date") else None,
            sections=tuple((str(c), str(s)) for c, s in data.get("sections") or ()),
            name_roman=data.get("name_roman"),
            name_deva=data.get("name_deva"),
            year=data.get("year"),
            outcome=data.get("outcome"),
        )


def distractors_from_meta(items: Iterable[Mapping[str, Any]] | None) -> list[Distractor]:
    """Distractors of a row's `meta["distractors"]` (None or empty gives [])."""
    return [Distractor.from_dict(d) for d in items or ()]


def allowed_extras(
    distractors: Iterable[Distractor],
) -> tuple[set[tuple[str, str]], set[dt.date]]:
    """(sections, dates) a verifier must tolerate in the note because a distractor wrote them."""
    sections: set[tuple[str, str]] = set()
    dates: set[dt.date] = set()
    for d in distractors:
        sections.update(d.sections)
        if d.date is not None:
            dates.add(d.date)
    return sections, dates


# --------------------------------------------------------------------------- sampling


def _record_dates(record: CaseRecord) -> set[dt.date]:
    return {
        d for d in (record.custody_start, record.fir_date, record.reference_date) if d is not None
    }


def _pick_date(
    rng: random.Random, lo: dt.date, hi: dt.date, forbidden: set[dt.date]
) -> dt.date | None:
    """A random date in [lo, hi] that is not forbidden, or None if there is none."""
    if lo > hi:
        return None
    days = [lo + dt.timedelta(days=k) for k in range((hi - lo).days + 1)]
    days = [d for d in days if d not in forbidden]
    return rng.choice(days) if days else None


def _pick_sections(
    rng: random.Random,
    pool: OffencePool,
    code: Code,
    avoid: set[tuple[str, str]],
    k: int,
) -> tuple[tuple[str, str], ...] | None:
    options = [
        s
        for s in pool.sections
        if s.code == code
        and not pool.is_trackb(s.code, s.section)
        and (s.code.value, s.section) not in avoid
    ]
    if len(options) < k:
        return None
    return tuple((s.code.value, s.section) for s in rng.sample(options, k))


def _pick_name(
    rng: random.Random, pools: Pools, avoid: set[str]
) -> tuple[str, str] | None:
    for _ in range(30):
        who = draw_identity(rng, pools)
        if who.name_roman not in avoid and who.name_deva not in avoid:
            return who.name_roman, who.name_deva
    return None


def sample_distractors(
    record: CaseRecord,
    rng: random.Random,
    pools: Pools,
    pool: OffencePool | None = None,
    *,
    rate: float = DEFAULT_DISTRACTOR_RATE,
    identity: Identity | None = None,
) -> list[Distractor]:
    """0-3 distractors for `record`: none with probability 1 - rate, else 1-3 of different kinds.

    `pools` is the name pool of the record's split (a co-accused is drawn from it, never with the
    accused's own or father's name). Deterministic given `rng`.
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be between 0 and 1")
    if rng.random() >= rate:
        return []
    pool = pool or default_pool()
    counts, weights = zip(*COUNT_WEIGHTS, strict=True)
    want = rng.choices(counts, weights=weights)[0]

    custody = record.custody_start
    forbidden = _record_dates(record)
    avoid_sections = {(o.code.value, o.section) for o in record.offences}
    avoid_names: set[str] = set()
    if identity is not None:
        avoid_names = {
            identity.name_roman,
            identity.name_deva,
            identity.father_roman,
            identity.father_deva,
        }

    kinds = ["next_hearing", "chargesheet"]
    if custody is not None:
        kinds += ["bail_rejected", "remand_extended"]
    if record.offences:
        kinds += ["co_accused", "old_case"]
    rng.shuffle(kinds)

    out: list[Distractor] = []
    for kind in kinds:
        if len(out) >= want:
            break
        made = _make(
            kind,
            record,
            rng,
            pools,
            pool,
            forbidden,
            avoid_sections,
            avoid_names,
        )
        if made is None:
            continue
        out.append(made)
        if made.date is not None:
            forbidden.add(made.date)
        avoid_sections.update(made.sections)
    return out


def _make(
    kind: str,
    record: CaseRecord,
    rng: random.Random,
    pools: Pools,
    pool: OffencePool,
    forbidden: set[dt.date],
    avoid_sections: set[tuple[str, str]],
    avoid_names: set[str],
) -> Distractor | None:
    custody, fir, ref = record.custody_start, record.fir_date, record.reference_date
    one_day = dt.timedelta(days=1)
    if kind == "next_hearing":
        lo, hi = HEARING_DAYS
        date = _pick_date(rng, ref + dt.timedelta(days=lo), ref + dt.timedelta(days=hi), forbidden)
        return Distractor(kind, date=date) if date else None
    if kind in ("bail_rejected", "remand_extended"):
        assert custody is not None
        date = _pick_date(rng, custody + one_day, ref - one_day, forbidden)
        return Distractor(kind, date=date) if date else None
    if kind == "chargesheet":
        anchors = [d for d in (custody, fir) if d is not None]
        lo = max(anchors) + one_day if anchors else ref - dt.timedelta(days=FALLBACK_WINDOW_DAYS)
        date = _pick_date(rng, lo, ref - one_day, forbidden)
        return Distractor(kind, date=date) if date else None
    if kind == "co_accused":
        code = record.offences[0].code
        sections = _pick_sections(rng, pool, code, avoid_sections, 1 if rng.random() < 0.6 else 2)
        name = _pick_name(rng, pools, avoid_names)
        if sections is None or name is None:
            return None
        return Distractor(kind, sections=sections, name_roman=name[0], name_deva=name[1])
    if kind == "old_case":
        code = Code.IPC if Code.IPC in pool.codes() else record.offences[0].code
        sections = _pick_sections(rng, pool, code, avoid_sections, 1)
        anchor = custody or fir or ref
        year_max = min(OLD_CASE_YEAR_MAX, anchor.year - 1)
        if sections is None or year_max < OLD_CASE_YEAR_MIN:
            return None
        return Distractor(
            kind,
            sections=sections,
            year=rng.randint(OLD_CASE_YEAR_MIN, year_max),
            outcome=rng.choice(OLD_CASE_OUTCOMES),
        )
    raise ValueError(f"unknown distractor kind {kind!r}")


def check_consistency(record: CaseRecord, distractors: Sequence[Distractor]) -> list[str]:
    """Rule violations of a distractor list for `record` (empty list: consistent)."""
    problems: list[str] = []
    forbidden = _record_dates(record)
    seen_dates: set[dt.date] = set()
    seen_sections = {(o.code.value, o.section) for o in record.offences}
    kinds = [d.kind for d in distractors]
    if len(distractors) > 3:
        problems.append("more than 3 distractors")
    if len(set(kinds)) != len(kinds):
        problems.append("a kind is repeated")
    for d in distractors:
        if d.kind not in KINDS:
            problems.append(f"unknown kind {d.kind}")
        if d.date is not None:
            if d.date in forbidden or d.date in seen_dates:
                problems.append(f"{d.kind}: date {d.date} repeats another date")
            seen_dates.add(d.date)
            if d.kind == "next_hearing" and d.date <= record.reference_date:
                problems.append("next hearing is not after the reference date")
            if d.kind != "next_hearing" and d.date >= record.reference_date:
                problems.append(f"{d.kind}: date is not before the reference date")
            if d.kind in ("bail_rejected", "remand_extended") and (
                record.custody_start is None or d.date <= record.custody_start
            ):
                problems.append(f"{d.kind}: date is not after the arrest")
        if d.kind == "old_case":
            if d.outcome not in OLD_CASE_OUTCOMES:
                problems.append(f"old case ended in {d.outcome!r}, only acquittal or discharge")
            if d.year is None or d.year >= 2024:
                problems.append("old case year is not an IPC-era year")
        elif d.outcome is not None:
            problems.append(f"{d.kind}: outcome is only for old cases")
        for pair in d.sections:
            if pair in seen_sections:
                problems.append(f"{d.kind}: section {pair} repeats another section")
            seen_sections.add(pair)
        if d.kind in ("co_accused", "old_case") and not d.sections:
            problems.append(f"{d.kind}: no section")
        if d.kind == "co_accused" and not (1 <= len(d.sections) <= 2 and d.name_roman):
            problems.append("co-accused needs a name and 1-2 sections")
    return problems
