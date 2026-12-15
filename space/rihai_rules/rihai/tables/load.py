"""Loader for the sourced offence tables (see README.md in this folder).

lookup() has the engine's lookup signature: Callable[[Offence], tuple[float | None, bool | None]].
It returns (max_years, life_or_death), or (None, None) when the section is not in the table
(or a bare section such as "303" is ambiguous), so the engine can abstain with INSUFFICIENT_INFO.

max_years is the base term for a first-time offender under the cited sub-section (no
repeat-offender enhancement, no conditional uplift; uplifts are listed in the notes column).
life_or_death is true when the sub-section text offers death or imprisonment for life as any
possible punishment. For rows where life_or_death is true and there is no finite alternative
term, max_years is 0.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

from rihai.schema import Code, Offence

TABLES_DIR = Path(__file__).resolve().parent

Row = dict[str, str]

# The 30 most commonly charged BNS sub-sections. Used to keep the Track B held-out set disjoint
# from anything the training data leans on most. Adjust together with the data sampler's class mix.
COMMON_30: tuple[str, ...] = (
    "103(1)", "105", "109(1)", "64(1)", "70(1)", "74", "75(2)", "80(2)", "85", "106(1)",
    "281", "115(2)", "117(2)", "118(1)", "118(2)", "303(2)", "304(2)", "305", "308(2)",
    "309(4)", "310(2)", "316(2)", "317(2)", "318(2)", "318(4)", "324(2)", "329(4)",
    "351(2)", "351(3)", "191(2)",
)  # fmt: skip


def normalize_section(section: str) -> str:
    """'303 (2)' -> '303(2)'; strips spaces and upper-cases letters ('376ab' -> '376AB')."""
    s = re.sub(r"\s+", "", section)
    m = re.match(r"^(\d+)([A-Za-z]{0,2})(.*)$", s)
    if not m:
        return s
    return f"{m.group(1)}{m.group(2).upper()}{m.group(3)}"


def _read(name: str) -> dict[str, Row]:
    with (TABLES_DIR / name).open(newline="", encoding="utf-8") as f:
        return {row["section"]: row for row in csv.DictReader(f)}


@lru_cache(maxsize=1)
def load_bns() -> dict[str, Row]:
    """BNS 2023 offence table keyed by section string, e.g. '303(2)'."""
    return _read("offences_bns.csv")


@lru_cache(maxsize=1)
def load_ipc() -> dict[str, Row]:
    """IPC 1860 offence table keyed by section string, e.g. '379' or '354A(2)'."""
    return _read("offences_ipc.csv")


@lru_cache(maxsize=1)
def load_trackb() -> dict[str, Row]:
    """The 40 BNS sections held out of training for the open-book track."""
    return _read("trackb_sections.csv")


@lru_cache(maxsize=1)
def load_ipc_bns_map() -> list[Row]:
    with (TABLES_DIR / "ipc_bns_map.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ipc_to_bns(ipc_section: str) -> list[str]:
    key = normalize_section(ipc_section)
    return [r["bns_section"] for r in load_ipc_bns_map() if r["ipc_section"] == key]


def bns_to_ipc(bns_section: str) -> list[str]:
    key = normalize_section(bns_section)
    return [r["ipc_section"] for r in load_ipc_bns_map() if r["bns_section"] == key]


def _as_tuple(row: Row) -> tuple[float, bool]:
    return float(row["max_years"]), row["life_or_death"].strip().lower() == "true"


def _resolve(table: dict[str, Row], section: str) -> tuple[float | None, bool | None]:
    key = normalize_section(section)
    row = table.get(key)
    if row is not None:
        return _as_tuple(row)
    # A bare section ("303") that the table only holds as sub-sections: answer only if unambiguous.
    subs = [r for k, r in table.items() if k.startswith(key + "(")]
    if not subs:
        return None, None
    values = {_as_tuple(r) for r in subs}
    if len(values) == 1:
        return values.pop()
    if all(life for _, life in values):
        return max(m for m, _ in values), True
    return None, None


def lookup(offence: Offence) -> tuple[float | None, bool | None]:
    """Engine lookup: (max_years, life_or_death) for an Offence, or (None, None) if unknown."""
    table = load_bns() if offence.code == Code.BNS else load_ipc()
    return _resolve(table, offence.section)
