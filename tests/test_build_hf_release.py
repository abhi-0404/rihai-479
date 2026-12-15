"""scripts/build_hf_release.py: dataset release v1.1 folder, card tables and integrity checks."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LONG_DASH = re.compile("[" + chr(0x2013) + chr(0x2014) + "]")
bhr = _load("build_hf_release", "scripts/build_hf_release.py")


def _write_scores(base: Path, accuracy: float, n: int, flip: float | None = None) -> None:
    base.mkdir(parents=True, exist_ok=True)
    p = {"n": n, "status_accuracy": accuracy}
    if flip is not None:
        p["name_swap"] = {"flip_rate": flip}
    (base / "scores.json").write_text(json.dumps({"P": p}), encoding="utf-8")


@pytest.fixture()
def fake_eval(tmp_path, monkeypatch):
    monkeypatch.setattr(bhr, "EVAL", tmp_path)
    monkeypatch.setattr(bhr, "RESULTS_JSON", tmp_path / "no_final_results.json")
    return tmp_path


def test_pct_rounds_half_up_and_marks_missing():
    assert bhr.pct(0.8625) == "86.3%"
    assert bhr.pct(0.8070175438596491) == "80.7%"
    assert bhr.pct(None) == "not run"


def test_read_score_prefers_rescored_and_checks_n(fake_eval):
    base = fake_eval / "m" / "zero_shot" / "dev"
    _write_scores(base / "scores", 0.41, 300)
    _write_scores(base / "scores_rescored", 0.5867, 300)
    assert bhr.status_acc("m", "dev", 300) == 0.5867
    assert bhr.status_acc("m", "messy", 240) is None
    with pytest.raises(SystemExit):
        bhr.status_acc("m", "dev", 114)


def test_regex_row_reads_only_dev(fake_eval):
    _write_scores(fake_eval / "regex" / "dev_v3" / "scores", 0.5233, 300)
    assert bhr.status_acc("regex", "dev", 300) == 0.5233
    assert bhr.status_acc("regex", "messy", 240) is None


def test_stability_mean_spread_and_missing_runs(fake_eval):
    runs = {
        "qwen3.5-4b__v2inv": 0.807,
        "qwen3.5-4b__v2inv-r2": 0.825,
        "qwen3.5-4b__v2inv-r3": 0.807,
    }
    for run, acc in runs.items():
        _write_scores(fake_eval / run / "zero_shot" / "messy3" / "scores", acc, 114)
    _write_scores(fake_eval / "qwen3.5-4b" / "zero_shot" / "messy3" / "scores", 0.667, 114)
    _write_scores(fake_eval / "qwen3.5-4b__v2inv" / "zero_shot" / "dev" / "scores", 0.983, 300)
    st = bhr.stability()
    m3 = st["summary"]["messy3"]
    assert bhr.pct(m3["mean"]) == "81.3%"
    assert round(m3["spread_points"], 1) == 1.8
    assert st["summary"]["dev"] is None  # repeats of dev are not scored
    table = bhr.stability_md(st)
    assert "not run" in table and "81.3%" in table


def test_card_file_paths_reads_first_column():
    text = (
        "## Files in this repository\n\n| Path | What |\n|---|---|\n| `a/b.jsonl` | x |\n"
        "| `c.md` | y |\n\n## Next\n"
    )
    assert bhr.card_file_paths(text) == ["a/b.jsonl", "c.md"]


def test_render_card_rejects_unknown_placeholder(tmp_path, monkeypatch):
    card = tmp_path / "card.md"
    card.write_text("{{LEADERBOARD}} {{OTHER}}", encoding="utf-8")
    monkeypatch.setattr(bhr, "CARD", card)
    with pytest.raises(SystemExit):
        bhr.render_card({"LEADERBOARD": "table"})
    card.write_text("{{LEADERBOARD}}", encoding="utf-8")
    assert bhr.render_card({"LEADERBOARD": "table"}) == "table"
    card.write_text("{{LEADERBOARD}} {{VISUALIZE}}", encoding="utf-8")
    with pytest.raises(SystemExit):  # no blank may be kept for the public card
        bhr.render_card({"LEADERBOARD": "table"})


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    out = tmp_path_factory.mktemp("hf_release") / "release"
    old = bhr.OUT
    bhr.OUT = out
    try:
        bhr.main()
        yield out
    finally:
        bhr.OUT = old
        shutil.rmtree(out.parent, ignore_errors=True)


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_final_file_is_improved_plus_invented(release):
    final = _rows(release / "train/final_v2inv.jsonl")
    improved = _rows(release / "train/improved.jsonl")
    invented = _rows(release / "train/invented.jsonl")
    assert len(final) == 14518 and len(invented) == 4018 and len(improved) == 10500
    key = lambda r: (r["prompt"], r["completion"])  # noqa: E731
    assert {key(r) for r in final} == {key(r) for r in improved} | {key(r) for r in invented}
    assert sum(r["flag_disputed"] for r in invented) == 119
    summary = json.loads(
        (release / "train/invented_audit_summary.json").read_text(encoding="utf-8")
    )
    assert summary["kept"] == 4018


def test_every_file_in_the_card_table_exists(release):
    card = (release / "README.md").read_text(encoding="utf-8")
    paths = bhr.card_file_paths(card)
    assert "train/final_v2inv.jsonl" in paths and "train/invented.jsonl" in paths
    assert len(paths) >= 20
    assert all((release / p).exists() for p in paths)


def test_card_has_no_placeholders_and_no_long_dashes(release):
    # The public card carries no {{...}} or [[...]] blanks and no "to be added" text.
    card = (release / "README.md").read_text(encoding="utf-8")
    assert re.findall(r"\{\{[A-Z_]+\}\}", card) == []
    assert "[[" not in card
    assert "VISUALIZE" not in card and "to be added" not in card and "will be added" not in card
    assert "not measured yet" not in card
    assert not LONG_DASH.search(card)
    template = (ROOT / "docs/DATASET_CARD.md").read_text(encoding="utf-8")
    assert not LONG_DASH.search(template)
    assert "sealed" not in card.lower()
    assert "state of the art" not in card.lower()


def test_card_numbers_match_score_files(release):
    card = (release / "README.md").read_text(encoding="utf-8")
    results = json.loads((release / "results/results.json").read_text(encoding="utf-8"))
    final = next(m for m in results["models"] if m["eval_dir"] == "qwen3.5-4b__v2inv")
    for split in ("dev", "messy", "messy2", "messy3"):
        assert final[split] is not None
        assert bhr.pct(final[split]) in card
    runs = results["final_recipe_repeats"]["runs"]
    for run in ("run 1", "run 2", "run 3"):
        assert bhr.pct(runs[run]["messy3"]) in card
    mean = results["final_recipe_repeats"]["summary"]["messy3"]["mean"]
    assert bhr.pct(mean) == "81.3%"
    lines = card.splitlines()
    head = next(i for i, ln in enumerate(lines) if "core (700)" in ln)
    frozen_lines = lines[head + 2 : head + 2 + len(results["frozen_test"]["models"])]
    for row, line in zip(results["frozen_test"]["models"], frozen_lines, strict=True):
        values = [
            row["core"],
            row["trackb"],
            row["marathi"],
            row["trackb_clean"],
            row["name_swap_flip_rate"],
        ]
        assert line.count("not run") == sum(v is None for v in values)


def test_invented_rows_do_not_overlap_any_bench(release):
    checks = json.loads((release / "results/release_checks.json").read_text(encoding="utf-8"))
    overlap = checks["invented_overlap_with_bench_files"]
    assert overlap["ngram_13_overlaps"] == 0 and overlap["exact_duplicates"] == 0
    assert overlap["invented_rows_checked"] == 4018
    assert checks["rows"]["train/final_v2inv.jsonl"] == 14518


def test_frozen_slices_match_manifest(release):
    manifest = (release / "benchmark/manifest.json").read_text(encoding="utf-8")
    for s in bhr.BENCH:
        assert bhr.sha256(release / "benchmark" / f"{s}.jsonl") in manifest
