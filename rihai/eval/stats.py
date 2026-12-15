"""Significance tools for comparing two arms on the same items (plan section 4.2 item 4).

* paired_bootstrap: paired bootstrap 95% CI on the accuracy difference (A minus B).
* mcnemar_exact: exact two-sided McNemar test on the discordant pairs (binomial, p = 0.5).
* seed_mean_sd: mean and sample SD (ddof = 1) of a metric across training seeds.
* compare_predictions: scores two prediction files and runs the tests on one protocol.

Per-item correctness vectors come from rihai.eval.score per-item records: "E" is the per-record
exact match of the extracted facts, "R" and "P" are status correctness.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from rihai.eval.score import read_jsonl, score_rows

CORRECT_KEY = {"E": "e_exact", "R": "r_correct", "P": "p_correct"}


def _as_bool_vector(values: Sequence[bool | int]) -> np.ndarray:
    return np.asarray(values, dtype=bool)


def paired_bootstrap(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
    n_boot: int = 10_000,
    seed: int = 479,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap of mean(A) - mean(B) over items. Returns diff, ci_low, ci_high.

    Items are resampled with replacement jointly for both arms (pairing kept). The interval is the
    percentile interval; "excludes_zero" is True when it does not contain 0.
    """
    a, b = _as_bool_vector(correct_a), _as_bool_vector(correct_b)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("correctness vectors must be 1-D and the same length")
    n = a.size
    if n == 0:
        raise ValueError("no items")
    d = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    chunk = max(1, min(n_boot, 4_000_000 // n))
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        means[start : start + size] = d[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "n": float(n),
        "acc_a": float(a.mean()),
        "acc_b": float(b.mean()),
        "diff": float(d.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "excludes_zero": bool(low > 0 or high < 0),
    }


def mcnemar_exact(
    correct_a: Sequence[bool | int], correct_b: Sequence[bool | int]
) -> dict[str, float]:
    """Exact McNemar test. b = A right and B wrong, c = A wrong and B right; two-sided p."""
    a, b_ = _as_bool_vector(correct_a), _as_bool_vector(correct_b)
    if a.shape != b_.shape or a.ndim != 1:
        raise ValueError("correctness vectors must be 1-D and the same length")
    only_a = int(np.sum(a & ~b_))
    only_b = int(np.sum(~a & b_))
    return {"b": only_a, "c": only_b, "p_value": mcnemar_p(only_a, only_b)}


def mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    total = b + c
    if total == 0:
        return 1.0
    return float(scipy_stats.binomtest(min(b, c), total, 0.5, alternative="two-sided").pvalue)


def seed_mean_sd(values: Sequence[float]) -> dict[str, float]:
    """Mean and sample standard deviation across seeds (SD is 0.0 for a single seed)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("no values")
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {"n": float(arr.size), "mean": float(arr.mean()), "sd": sd}


def compare_predictions(
    bench_path: str | Path,
    pred_a: str | Path,
    pred_b: str | Path,
    protocol: str = "R",
    n_boot: int = 10_000,
    seed: int = 479,
) -> dict[str, Any]:
    """Score two prediction files on the same bench and test A against B under one protocol."""
    key = CORRECT_KEY.get(protocol.upper())
    if key is None:
        raise ValueError("protocol must be E, R or P")
    bench = read_jsonl(bench_path)
    _, items_a = score_rows(bench, read_jsonl(pred_a))
    _, items_b = score_rows(bench, read_jsonl(pred_b))
    a = [it[key] for it in items_a]
    b = [it[key] for it in items_b]
    return {
        "protocol": protocol.upper(),
        "metric": "record exact match" if protocol.upper() == "E" else "status accuracy",
        **paired_bootstrap(a, b, n_boot=n_boot, seed=seed),
        "mcnemar": mcnemar_exact(a, b),
    }
