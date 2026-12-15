"""Build the sampler's OffencePool from rihai/tables (read only; the generator never edits tables).

Rules applied here:
- fine-only rows and rows whose notes say UNVERIFIED are never sampled;
- the 40 Track B BNS sections, and the IPC sections they correspond to (ipc_bns_map.csv), are marked
  Track B, so training never sees the same offence under either code;
- the "common" subset (more weight in sampling, so the closed-book table the model must memorise is
  dense where real cases are) is rihai.tables.load.COMMON_30 plus the IPC sections that map to it.
"""

from __future__ import annotations

from rihai.gen.sampler import OffencePool, SectionInfo
from rihai.schema import Code
from rihai.tables import load


def _usable(row: dict[str, str]) -> bool:
    if row.get("fine_only", "").strip().lower() == "true":
        return False
    return "UNVERIFIED" not in row.get("notes", "")


def _infos(code: Code, table: dict[str, dict[str, str]]) -> list[SectionInfo]:
    out = []
    for section, row in table.items():
        if not _usable(row):
            continue
        out.append(
            SectionInfo(
                code=code,
                section=section,
                max_years=float(row["max_years"]),
                life_or_death=row["life_or_death"].strip().lower() == "true",
            )
        )
    return out


def pool_from_tables() -> OffencePool:
    bns = load.load_bns()
    ipc = load.load_ipc()
    trackb_rows = load.load_trackb()

    sections = _infos(Code.BNS, bns) + _infos(Code.IPC, ipc)
    have_bns = {s.section for s in sections if s.code == Code.BNS}
    for section, row in trackb_rows.items():
        if section not in have_bns:  # a Track B section the main table lacks: take its own row
            sections.append(SectionInfo(Code.BNS, section, float(row["max_years"]), False))

    trackb: set[tuple[str, str]] = {(Code.BNS.value, s) for s in trackb_rows}
    for s in trackb_rows:
        for ipc_section in load.bns_to_ipc(s):
            trackb.add((Code.IPC.value, ipc_section))

    common: set[tuple[str, str]] = {(Code.BNS.value, s) for s in load.COMMON_30}
    for s in load.COMMON_30:
        for ipc_section in load.bns_to_ipc(s):
            common.add((Code.IPC.value, ipc_section))

    return OffencePool(sections, trackb=trackb, common=common)
