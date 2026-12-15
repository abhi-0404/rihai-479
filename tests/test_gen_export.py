"""Export rows, Adaption files and the `rihai gen` command."""

from __future__ import annotations

import csv
import json

import pytest
from typer.testing import CliRunner

from rihai.cli import app
from rihai.gen.export import distribution, make_rows, pick_sample, write_adaption
from rihai.gen.names_places import all_pool_words, get_pools
from rihai.schema import CaseRecord, ModelOutput, Verdict

ROW_KEYS = {
    "id", "split", "lang", "style", "text", "prompt", "completion", "record", "verdict", "meta",
}  # fmt: skip


def test_rows_have_the_documented_schema(gen_pool):
    rows = make_rows(60, "train", seed=3, pool=gen_pool)
    assert len(rows) == 60
    assert len({r["id"] for r in rows}) == 60
    for row in rows:
        assert set(row) == ROW_KEYS
        assert row["split"] == "train"
        assert row["text"] in row["prompt"]
        CaseRecord.model_validate(row["record"])
        Verdict.model_validate(row["verdict"])
        out = ModelOutput.model_validate_json(row["completion"])
        assert out.status.value == row["verdict"]["status"]
    assert {r["lang"] for r in rows} == {"en", "hi", "hi-Latn"}
    assert {r["style"] for r in rows} == {"fir", "note", "family"}


def test_export_is_deterministic(gen_pool):
    assert make_rows(40, "train", 5, pool=gen_pool) == make_rows(40, "train", 5, pool=gen_pool)
    assert make_rows(40, "train", 5, pool=gen_pool) != make_rows(40, "train", 6, pool=gen_pool)


def test_train_rows_use_no_test_names_places_or_track_b(gen_pool):
    test_words = all_pool_words(get_pools("test"))
    rows = make_rows(400, "train", seed=8, pool=gen_pool)
    for row in rows:
        ident = row["meta"]["identity"]
        for field in ("name_roman", "father_roman", "district_roman"):
            assert not set(ident[field].split()) & test_words
        assert row["meta"]["track"] == "A"
        for o in row["record"]["offences"]:
            assert not gen_pool.is_trackb(o["code"], o["section"])
    # and the text itself carries none of the held-out Roman names
    for row in rows:
        if row["lang"] != "hi":
            assert not set(row["text"].replace(",", " ").split()) & test_words


def test_test_rows_use_test_pool_and_state_max_on_track_b(gen_pool):
    train_words = all_pool_words(get_pools("train"))
    rows = make_rows(300, "test", seed=8, pool=gen_pool, langs=("en", "hi", "hi-Latn", "mr"))
    assert {r["lang"] for r in rows} == {"en", "hi", "hi-Latn", "mr"}
    for row in rows:
        ident = row["meta"]["identity"]
        for field in ("name_roman", "father_roman", "district_roman"):
            assert not set(ident[field].split()) & train_words
        assert row["meta"]["stated_max"] == (row["meta"]["track"] == "B")
        assert row["meta"]["template_id"].startswith("T-")
    assert any(r["meta"]["track"] == "B" for r in rows)


def test_marathi_only_for_test_split(gen_pool):
    with pytest.raises(ValueError):
        make_rows(5, "train", 1, pool=gen_pool, langs=("en", "mr"))


def test_adaption_files_have_prompt_and_completion_columns(tmp_path, gen_pool):
    rows = make_rows(20, "train", seed=2, pool=gen_pool)
    paths = write_adaption(rows, tmp_path / "train_adaption", "both")
    assert {p.suffix for p in paths} == {".jsonl", ".csv"}
    with (tmp_path / "train_adaption.csv").open(encoding="utf-8", newline="") as handle:
        got = list(csv.DictReader(handle))
    assert list(got[0]) == ["id", "prompt", "completion"]
    assert got[3]["prompt"] == rows[3]["prompt"] and got[3]["completion"] == rows[3]["completion"]
    first = json.loads(
        (tmp_path / "train_adaption.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert list(first) == ["id", "prompt", "completion"]
    strict = write_adaption(rows, tmp_path / "strict", "jsonl", include_id=False)
    line = json.loads(strict[0].read_text(encoding="utf-8").splitlines()[0])
    assert list(line) == ["prompt", "completion"]
    with pytest.raises(ValueError):
        write_adaption(rows, tmp_path / "x", "parquet")


def test_pick_sample_and_distribution(gen_pool):
    rows = make_rows(100, "train", seed=2, pool=gen_pool)
    sample = pick_sample(rows, 20)
    assert len(sample) == 20 and len({r["id"] for r in sample}) == 20
    assert pick_sample(rows, 500) == rows
    dist = distribution(rows)
    assert sum(dist["class"].values()) == 100
    assert dist["class"]["boundary"] == 20


def test_cli_gen_writes_files_and_prints_distribution(tmp_path):
    result = CliRunner().invoke(
        app, ["gen", "--split", "train", "--n", "50", "--sample", "5", "--out-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "class:" in result.output and "boundary=" in result.output
    lines = (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 50 and set(json.loads(lines[0])) == ROW_KEYS
    assert len((tmp_path / "train_sample.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    assert (tmp_path / "train_adaption.csv").exists()
    assert (tmp_path / "train_adaption.jsonl").exists()


def test_cli_rejects_bad_split(tmp_path):
    result = CliRunner().invoke(app, ["gen", "--split", "prod", "--out-dir", str(tmp_path)])
    assert result.exit_code != 0


def _statuses(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [r["verdict"]["status"] for r in rows]


def test_cli_insufficient_share_raises_the_class_and_default_is_unchanged(tmp_path):
    base, raised = tmp_path / "base", tmp_path / "raised"
    common = ["gen", "--split", "train", "--n", "200", "--sample", "0", "--adaption", "jsonl"]
    r1 = CliRunner().invoke(app, [*common, "--out-dir", str(base)])
    r2 = CliRunner().invoke(app, [*common, "--out-dir", str(raised), "--insufficient-share", "0.2"])
    assert r1.exit_code == 0 and r2.exit_code == 0, r1.output + r2.output
    assert _statuses(base / "train.jsonl").count("INSUFFICIENT_INFO") == 20  # default: 10%
    assert _statuses(raised / "train.jsonl").count("INSUFFICIENT_INFO") == 40
    # the default path is the same as calling make_rows without a mix
    default_rows = make_rows(200, "train", 479)
    written = [
        json.loads(line)
        for line in (base / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert written == default_rows


@pytest.mark.parametrize("share", ["-0.1", "1.5", "0.9"])
def test_cli_rejects_bad_insufficient_share(tmp_path, share):
    result = CliRunner().invoke(
        app, ["gen", "--n", "10", "--insufficient-share", share, "--out-dir", str(tmp_path)]
    )
    assert result.exit_code != 0
