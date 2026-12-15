"""Exact and 13-gram overlap between two sets of texts (test vs train, adapted vs source).

`compare(a, b)` flags every text of `a` that also occurs in `b`, either as an exact duplicate
(after whitespace, punctuation and case normalisation) or by sharing word 13-grams. It is the
standard decontamination check (GPT-3 style 13-gram); MinHash for near duplicates can be added
later.

Texts shorter than `n` words use their whole word sequence as the single shingle, so short notes
are still compared.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Letters, digits and Devanagari combining marks stay inside a word; the danda marks (U+0964,
# U+0965) are punctuation.
_WORD = re.compile(r"[\wऀ-ॣ०-ॿ]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def shingles(tokens: list[str], n: int = 13) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    if len(tokens) <= n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass
class Hit:
    a_index: int
    b_index: int
    kind: str  # "exact" or "ngram"
    shared: int  # shared n-grams (1 for exact)
    fraction: float  # shared / n-grams of the a text


@dataclass
class DedupReport:
    n_a: int
    n_b: int
    n: int
    exact: list[Hit] = field(default_factory=list)
    ngram: list[Hit] = field(default_factory=list)

    @property
    def flagged_a(self) -> set[int]:
        return {h.a_index for h in self.exact} | {h.a_index for h in self.ngram}

    def summary(self) -> dict[str, Any]:
        return {
            "n_a": self.n_a,
            "n_b": self.n_b,
            "ngram_size": self.n,
            "exact_duplicates": len(self.exact),
            "ngram_overlaps": len(self.ngram),
            "flagged_a_texts": len(self.flagged_a),
            "flagged_a_indices": sorted(self.flagged_a),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "exact": [asdict(h) for h in self.exact],
            "ngram": [asdict(h) for h in self.ngram],
        }


def compare(
    a_texts: list[str],
    b_texts: list[str],
    n: int = 13,
    min_shared: int = 1,
    min_fraction: float = 0.0,
) -> DedupReport:
    """Texts of `a` that duplicate or overlap a text of `b`.

    A pair is an n-gram hit when it shares at least `min_shared` n-grams and at least
    `min_fraction` of a's n-grams. Exact duplicates are reported separately (and not again as
    n-gram hits).
    """
    report = DedupReport(n_a=len(a_texts), n_b=len(b_texts), n=n)
    b_norm: dict[str, int] = {}
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for j, text in enumerate(b_texts):
        tokens = words(text)
        b_norm.setdefault(" ".join(tokens), j)
        for sh in shingles(tokens, n):
            index[sh].append(j)

    for i, text in enumerate(a_texts):
        tokens = words(text)
        key = " ".join(tokens)
        if key in b_norm:
            report.exact.append(Hit(i, b_norm[key], "exact", 1, 1.0))
            continue
        grams = shingles(tokens, n)
        if not grams:
            continue
        shared: dict[int, int] = defaultdict(int)
        for sh in grams:
            for j in index.get(sh, ()):
                shared[j] += 1
        for j, count in sorted(shared.items()):
            fraction = count / len(grams)
            if count >= min_shared and fraction >= min_fraction:
                report.ngram.append(Hit(i, j, "ngram", count, round(fraction, 4)))
    return report


def read_texts(path: Path | str, field_name: str = "text") -> list[str]:
    """One text per JSONL line, taken from `field_name` (a bare JSON string line also works)."""
    texts = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            value = json.loads(line)
            texts.append(value if isinstance(value, str) else value[field_name])
    return texts


def compare_files(
    a_path: Path | str,
    b_path: Path | str,
    field_name: str = "text",
    n: int = 13,
    min_shared: int = 1,
    min_fraction: float = 0.0,
) -> DedupReport:
    return compare(
        read_texts(a_path, field_name),
        read_texts(b_path, field_name),
        n=n,
        min_shared=min_shared,
        min_fraction=min_fraction,
    )
