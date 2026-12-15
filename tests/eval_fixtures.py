"""Shared builders for the eval tests: gold-labelled rows from the real generator."""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from typing import Any

from rihai.gen.export import make_rows


@lru_cache(maxsize=8)
def _rows(n: int, seed: int, distractor_rate: float | None) -> tuple[str, ...]:
    extra = {} if distractor_rate is None else {"distractor_rate": distractor_rate}
    return tuple(json.dumps(r, ensure_ascii=False) for r in make_rows(n, "dev", seed, **extra))


def bench_rows(
    n: int = 150, seed: int = 11, distractor_rate: float | None = None
) -> list[dict[str, Any]]:
    """Fresh copies of n dev rows (en, hi, hi-Latn rotate; all five status classes occur).

    `distractor_rate` None uses the generator default (half the rows carry distractor facts); 0.0
    gives clean notes.
    """
    return [json.loads(s) for s in _rows(n, seed, distractor_rate)]


def gold_preds(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"id": r["id"], "raw": r["completion"]} for r in rows]


def pick(rows: list[dict[str, Any]], status: str, n_offences: int = 1) -> dict[str, Any]:
    for row in rows:
        if row["verdict"]["status"] == status and len(row["record"]["offences"]) == n_offences:
            return copy.deepcopy(row)
    raise LookupError(status)


def with_completion(row: dict[str, Any], **changes: Any) -> str:
    """The row's gold completion JSON with some top-level fields replaced."""
    data = json.loads(row["completion"])
    data.update(changes)
    return json.dumps(data, ensure_ascii=False)
