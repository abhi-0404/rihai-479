"""Shared fixtures. `gen_pool` is the real offence pool from rihai/tables unless
RIHAI_GEN_FIXTURE=1, which forces the small in-test pool (checks the sampler against the interface
only)."""

from __future__ import annotations

import os

import pytest

from rihai.gen.sampler import OffencePool, SectionInfo
from rihai.schema import Code


def fixture_pool() -> OffencePool:
    sections: list[SectionInfo] = []
    for code, prefix in ((Code.BNS, "B"), (Code.IPC, "I")):
        for i, years in enumerate([1, 2, 3, 3, 5, 5, 7, 7, 7, 10, 10, 14]):
            sections.append(SectionInfo(code, f"{prefix}{100 + i}", float(years), False))
        for i in range(4):
            sections.append(SectionInfo(code, f"{prefix}{200 + i}", 0.0, True))
        for i in range(4):
            sections.append(SectionInfo(code, f"{prefix}{300 + i}", 3.0, False))
    trackb = {("BNS", "B300"), ("BNS", "B301"), ("IPC", "I300"), ("IPC", "I301"),
              ("BNS", "B302"), ("IPC", "I302")}  # fmt: skip
    common = {("BNS", "B102"), ("IPC", "I102")}
    return OffencePool(sections, trackb=trackb, common=common)


@pytest.fixture(scope="session")
def gen_pool() -> OffencePool:
    if os.environ.get("RIHAI_GEN_FIXTURE") == "1":
        return fixture_pool()
    from rihai.gen.sampler import default_pool

    return default_pool()


@pytest.fixture(scope="session")
def small_pool() -> OffencePool:
    return fixture_pool()
