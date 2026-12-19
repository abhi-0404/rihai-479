"""Shared rules for the pre-registered real court order test (docs/REAL_ORDERS_TEST.md).

Section normalisation and the "not stated" value are used both to build the gold labels
(agreement of two independent label passes) and to score model outputs, so they live here.
"""

from __future__ import annotations

import re

NOT_STATED = "not stated"
# Common-intention provisions: not offences, left out on both sides before comparing.
IGNORED = {("IPC", "34"), ("BNS", "3(5)")}


def norm_section(code: str, section: str) -> tuple[str, str]:
    """Upper case, drop spaces, hyphens and dots; a single bracketed letter joins the number."""
    code = str(code).strip().upper()
    sec = re.sub(r"[\s\-.]", "", str(section).upper())
    sec = re.sub(r"\(([A-Z])\)", r"\1", sec)
    return code, sec


def section_set(items) -> frozenset[tuple[str, str]]:
    out = set()
    for it in items or []:
        key = norm_section(it["code"], it["section"])
        if key not in IGNORED:
            out.add(key)
    return frozenset(out)
