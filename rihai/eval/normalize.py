"""Inference-time note normalisation: expand jail abbreviations before the model reads a note.

The final model's training data has no jail abbreviations (u/s, DOA, JC, PS), so a test note that
uses them is out of distribution. This pure function spells them out. It is applied only at
inference time on the note text; frozen benchmark files and training data are never changed.

Rules (case-sensitive, whole tokens only, nothing else is touched):
  u/s, U/S -> under section
  DOA      -> date of arrest
  JC       -> judicial custody
  PS       -> police station

A token is "whole" when the characters next to it are not ASCII letters, digits, underscore (or "/"
for u/s). Devanagari neighbours do not count as word characters, so Hindi text keeps working.
"""

from __future__ import annotations

import re

_NOT_WORD = r"(?<![A-Za-z0-9_])"
_NOT_WORD_AFTER = r"(?![A-Za-z0-9_])"

_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9_/])(?:u/s|U/S)(?![A-Za-z0-9_/])"), "under section"),
    (re.compile(_NOT_WORD + r"DOA" + _NOT_WORD_AFTER), "date of arrest"),
    (re.compile(_NOT_WORD + r"JC" + _NOT_WORD_AFTER), "judicial custody"),
    (re.compile(_NOT_WORD + r"PS" + _NOT_WORD_AFTER), "police station"),
)

# One regex to find any abbreviation (for analysis and tests).
ABBREVIATION_RE = re.compile(
    r"(?<![A-Za-z0-9_/])(?:u/s|U/S)(?![A-Za-z0-9_/])"
    r"|" + _NOT_WORD + r"(?:DOA|JC|PS)" + _NOT_WORD_AFTER
)


def has_abbreviation(note: str) -> bool:
    return ABBREVIATION_RE.search(note) is not None


def expand_abbreviations(note: str) -> str:
    """Return `note` with u/s, U/S, DOA, JC and PS spelled out; everything else is unchanged."""
    for pattern, replacement in _RULES:
        note = pattern.sub(replacement, note)
    return note
