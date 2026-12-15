"""rihai.eval.stats: McNemar, paired bootstrap and seed statistics against known values."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as scipy_stats

from rihai.eval import stats
from rihai.eval.predict import EchoGoldBackend, RandomBackend, run_predictions
from rihai.eval.score import write_jsonl
from tests.eval_fixtures import bench_rows, gold_preds

# --------------------------------------------------------------------------- McNemar


def test_mcnemar_known_value_10_vs_2():
    # worked example: P(X <= 2 | n = 12, p = .5) = (1 + 12 + 66) / 4096, doubled
    assert stats.mcnemar_p(10, 2) == pytest.approx(2 * 79 / 4096)
    assert stats.mcnemar_p(2, 10) == pytest.approx(0.0385742, abs=1e-6)


def test_mcnemar_symmetry_ties_and_empty():
    assert stats.mcnemar_p(5, 5) == 1.0
    assert stats.mcnemar_p(0, 0) == 1.0
    assert stats.mcnemar_p(0, 8) == pytest.approx(2 / 2**8)
    assert stats.mcnemar_p(3, 9) == stats.mcnemar_p(9, 3)


def test_mcnemar_matches_scipy_binomtest():
    for b, c in [(0, 1), (4, 9), (20, 11), (40, 41), (100, 60)]:
        expected = scipy_stats.binomtest(min(b, c), b + c, 0.5).pvalue
        assert stats.mcnemar_p(b, c) == pytest.approx(expected)


def test_mcnemar_from_vectors_counts_discordant_pairs():
    a = [1, 1, 1, 1, 0, 0, 1, 0]
    b = [1, 0, 0, 0, 1, 0, 1, 0]
    res = stats.mcnemar_exact(a, b)
    assert (res["b"], res["c"]) == (3, 1)
    assert res["p_value"] == pytest.approx(stats.mcnemar_p(3, 1))
    assert res["p_value"] == pytest.approx(0.625)  # 2 * (1 + 4) / 16


def test_mcnemar_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        stats.mcnemar_exact([1, 0], [1])


# --------------------------------------------------------------------------- bootstrap


def test_bootstrap_identical_arms():
    v = [1, 0, 1, 1, 0, 1] * 20
    res = stats.paired_bootstrap(v, v, n_boot=500)
    assert res["diff"] == 0.0 and res["ci_low"] == 0.0 and res["ci_high"] == 0.0
    assert res["excludes_zero"] is False


def test_bootstrap_total_separation_has_degenerate_interval():
    res = stats.paired_bootstrap([1] * 50, [0] * 50, n_boot=500)
    assert res["diff"] == 1.0 and res["ci_low"] == 1.0 and res["ci_high"] == 1.0
    assert res["excludes_zero"] is True


def test_bootstrap_known_example_matches_normal_approximation():
    # A right on 80/100, B on 60/100; paired so that the discordant pairs are 25 (A only) and 5.
    a = np.array([1] * 55 + [1] * 25 + [0] * 5 + [0] * 15)
    b = np.array([1] * 55 + [0] * 25 + [1] * 5 + [0] * 15)
    d = a - b
    assert d.mean() == pytest.approx(0.20)
    se = d.std(ddof=0) / math.sqrt(len(d))
    res = stats.paired_bootstrap(a, b, n_boot=10_000, seed=1)
    assert res["acc_a"] == 0.8 and res["acc_b"] == 0.6
    assert res["diff"] == pytest.approx(0.20)
    assert res["ci_low"] == pytest.approx(0.20 - 1.96 * se, abs=0.015)
    assert res["ci_high"] == pytest.approx(0.20 + 1.96 * se, abs=0.015)
    assert res["excludes_zero"] is True
    assert res["ci_low"] < res["diff"] < res["ci_high"]


def test_bootstrap_is_seeded_and_resamples_pairs_together():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    r1 = stats.paired_bootstrap(a, b, n_boot=2000, seed=5)
    r2 = stats.paired_bootstrap(a, b, n_boot=2000, seed=5)
    r3 = stats.paired_bootstrap(a, b, n_boot=2000, seed=6)
    assert r1 == r2 and r1 != r3
    # swapping the arms mirrors the interval exactly (same resampled indices)
    swapped = stats.paired_bootstrap(b, a, n_boot=2000, seed=5)
    assert swapped["ci_low"] == pytest.approx(-r1["ci_high"])
    assert swapped["ci_high"] == pytest.approx(-r1["ci_low"])


def test_bootstrap_input_validation():
    with pytest.raises(ValueError):
        stats.paired_bootstrap([1, 0], [1])
    with pytest.raises(ValueError):
        stats.paired_bootstrap([], [])


# --------------------------------------------------------------------------- seeds


def test_seed_mean_sd():
    res = stats.seed_mean_sd([0.8, 0.9, 1.0])
    assert res["mean"] == pytest.approx(0.9)
    assert res["sd"] == pytest.approx(0.1)  # sample SD (ddof = 1)
    assert res["n"] == 3
    assert stats.seed_mean_sd([0.5])["sd"] == 0.0
    with pytest.raises(ValueError):
        stats.seed_mean_sd([])


# --------------------------------------------------------------------------- files


def test_compare_predictions_end_to_end(tmp_path):
    rows = bench_rows(120, 11)
    bench = write_jsonl(tmp_path / "bench.jsonl", rows)
    good = write_jsonl(tmp_path / "good.jsonl", gold_preds(rows))
    noise = write_jsonl(tmp_path / "noise.jsonl", run_predictions(rows, RandomBackend(3)))
    for proto in ("E", "R", "P"):
        res = stats.compare_predictions(bench, good, noise, proto, n_boot=500)
        assert res["acc_a"] == 1.0 and res["acc_b"] < 0.3
        assert res["excludes_zero"] is True and res["mcnemar"]["c"] == 0
        assert res["mcnemar"]["p_value"] < 1e-6
    tie = stats.compare_predictions(bench, good, good, "R", n_boot=200)
    assert tie["diff"] == 0.0 and tie["mcnemar"]["p_value"] == 1.0
    with pytest.raises(ValueError):
        stats.compare_predictions(bench, good, good, "X")
    assert EchoGoldBackend(rows).generate([rows[0]["prompt"]]) == [rows[0]["completion"]]
