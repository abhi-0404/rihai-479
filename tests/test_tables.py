"""Sanity tests for the sourced offence tables in rihai/tables/."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from rihai.schema import Code, Offence
from rihai.tables import load
from rihai.tables.load import (
    COMMON_30,
    bns_to_ipc,
    ipc_to_bns,
    load_bns,
    load_ipc,
    load_ipc_bns_map,
    load_trackb,
    lookup,
)

TABLES = Path(load.__file__).resolve().parent
COLUMNS = [
    "section",
    "title",
    "max_years",
    "life_or_death",
    "fine_only",
    "min_years",
    "source_url",
    "notes",
]


def _raw_sections(name: str) -> list[str]:
    with (TABLES / name).open(newline="", encoding="utf-8") as f:
        return [r["section"] for r in csv.DictReader(f)]


@pytest.mark.parametrize("name", ["offences_bns.csv", "offences_ipc.csv", "trackb_sections.csv"])
def test_sections_unique(name):
    sections = _raw_sections(name)
    assert len(sections) == len(set(sections))


@pytest.mark.parametrize("table", [load_bns, load_ipc])
def test_rows_well_formed(table):
    rows = table()
    assert rows
    for sec, row in rows.items():
        assert list(row.keys()) == COLUMNS
        assert float(row["max_years"]) >= 0, sec
        assert row["life_or_death"] in {"true", "false"}, sec
        assert row["fine_only"] in {"true", "false"}, sec
        assert row["source_url"].startswith("https://"), sec
        if row["min_years"]:
            assert float(row["min_years"]) >= 0, sec
            within = float(row["min_years"]) <= float(row["max_years"])
            assert within or row["life_or_death"] == "true", sec
        if row["fine_only"] == "true":
            assert float(row["max_years"]) == 0 and row["life_or_death"] == "false", sec
        # zero term but not fine-only means "no finite maximum": only life/death rows
        if float(row["max_years"]) == 0 and row["fine_only"] == "false":
            assert row["life_or_death"] == "true", sec


def test_size():
    assert len(load_bns()) >= 150
    assert len(load_ipc()) >= 150


def test_life_or_death_rows_present():
    bns = load_bns()
    for sec in ("103(1)", "104", "105", "109(1)", "64(1)", "80(2)", "140(2)", "147"):
        assert bns[sec]["life_or_death"] == "true", sec
    assert load_ipc()["302"]["life_or_death"] == "true"
    assert load_ipc()["307"]["life_or_death"] == "true"


def test_known_terms():
    bns = load_bns()
    assert float(bns["303(2)"]["max_years"]) == 3
    assert bns["303(2)"]["life_or_death"] == "false"
    assert float(bns["304(2)"]["max_years"]) == 3
    assert float(bns["309(4)"]["max_years"]) == 10
    assert float(bns["115(2)"]["max_years"]) == 1
    assert float(bns["318(4)"]["max_years"]) == 7
    assert float(bns["316(2)"]["max_years"]) == 5
    assert float(bns["351(2)"]["max_years"]) == 2
    assert float(bns["106(1)"]["max_years"]) == 5
    assert float(bns["281"]["max_years"]) == 0.5
    ipc = load_ipc()
    assert float(ipc["379"]["max_years"]) == 3
    assert float(ipc["420"]["max_years"]) == 7
    assert float(ipc["304A"]["max_years"]) == 2


def test_trackb_valid_and_disjoint_from_common():
    trackb = load_trackb()
    bns = load_bns()
    assert len(trackb) == 40
    assert len(COMMON_30) == 30 and len(set(COMMON_30)) == 30
    assert set(COMMON_30) <= set(bns)
    assert set(trackb).isdisjoint(COMMON_30)
    assert set(trackb) <= set(bns)
    for sec, row in trackb.items():
        assert 1 <= float(row["max_years"]) <= 10, sec
        assert float(row["max_years"]) == float(bns[sec]["max_years"]), sec
        assert bns[sec]["life_or_death"] == "false", sec
    # varied terms
    assert len({float(r["max_years"]) for r in trackb.values()}) >= 5


def test_map_references_existing_rows():
    bns, ipc = load_bns(), load_ipc()
    pairs = set()
    for row in load_ipc_bns_map():
        assert row["ipc_section"] in ipc, row
        assert row["bns_section"] in bns, row
        assert row["source_url"].startswith("https://")
        pairs.add((row["ipc_section"], row["bns_section"]))
    assert len(pairs) == len(load_ipc_bns_map())
    assert ("379", "303(2)") in pairs
    assert ("420", "318(4)") in pairs
    assert ("302", "103(1)") in pairs
    assert ipc_to_bns("379") == ["303(2)"]
    assert "304B" in bns_to_ipc("80(2)")


def test_lookup_matches_engine_signature():
    assert lookup(Offence(code=Code.BNS, section="303(2)")) == (3.0, False)
    assert lookup(Offence(code=Code.BNS, section="303 (2)")) == (3.0, False)
    assert lookup(Offence(code=Code.BNS, section="103(1)")) == (0.0, True)
    assert lookup(Offence(code=Code.IPC, section="379")) == (3.0, False)
    assert lookup(Offence(code=Code.IPC, section="376ab")) == (0.0, True)
    # unknown section -> abstain
    assert lookup(Offence(code=Code.BNS, section="999")) == (None, None)
    # bare section with one sub-section row resolves; ambiguous one abstains
    assert lookup(Offence(code=Code.BNS, section="303")) == (3.0, False)
    assert lookup(Offence(code=Code.BNS, section="64")) == (0.0, True)
    assert lookup(Offence(code=Code.BNS, section="127")) == (None, None)


def test_no_long_dashes_in_tables():
    banned = (chr(0x2014), chr(0x2013))
    for p in TABLES.iterdir():
        if p.suffix in {".csv", ".md", ".py"}:
            text = p.read_text(encoding="utf-8")
            assert not any(ch in text for ch in banned), p.name
