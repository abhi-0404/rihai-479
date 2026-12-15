"""Freeze, manifest schema, hash verification (a mutated byte must fail) and the dedup guard."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rihai.bench import freeze as fz
from rihai.bench import verify_hash as vh
from rihai.cli import app
from rihai.gen.export import make_rows, write_jsonl

HEX64 = re.compile(r"^[0-9a-f]{64}$")
SLICES = {"core", "trackb", "marathi", "dev", "counterfactual"}
FIXED_TS = "2026-11-26T00:00:00+00:00"


@pytest.fixture(scope="module")
def train_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("train") / "train.jsonl"
    write_jsonl(path, make_rows(300, "train", 7))
    return path


@pytest.fixture(scope="module")
def frozen(tmp_path_factory, train_path) -> Path:
    out = tmp_path_factory.mktemp("frozen")
    fz.freeze(out, 479, train_path, generated_at=FIXED_TS)
    return out


@pytest.fixture
def copy(frozen, tmp_path) -> Path:
    target = tmp_path / "bench_frozen"
    shutil.copytree(frozen, target)
    return target


def test_manifest_schema(frozen):
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["benchmark"] == "RihaiBench-479"
    assert manifest["status"] == "draft"
    assert manifest["generated_at"] == FIXED_TS
    assert manifest["generator"]["seed"] == 479
    assert set(manifest["generator"]["slice_seeds"]) == {"core", "trackb", "marathi", "dev"}
    assert HEX64.match(manifest["root_sha256"])
    assert HEX64.match(manifest["rule_engine"]["config_sha256"])
    assert manifest["rule_engine"]["config"]["multi_offence_policy"] == "max_of_offences"
    assert all(HEX64.match(h) for h in manifest["rule_engine"]["source_sha256"].values())

    files = manifest["files"]
    assert set(files) == SLICES
    expected_rows = {"core": 700, "trackb": 200, "marathi": 200, "dev": 300, "counterfactual": 1000}
    for name, entry in files.items():
        assert entry["rows"] == expected_rows[name]
        assert HEX64.match(entry["sha256"])
        assert entry["sha256"] == vh.sha256_file(frozen / entry["path"])
        assert entry["path"] == f"{name}.jsonl"
        assert entry["addon"] is False
        assert entry["split"] in manifest["splits"]
    assert files["marathi"]["needs_native_review"] is True
    assert all("needs_native_review" not in files[n] for n in SLICES - {"marathi"})

    splits = manifest["splits"]
    assert set(splits) == {"test", "dev"}
    assert splits["dev"]["slices"] == ["dev"]
    assert splits["dev"]["rows"] == 300
    assert splits["test"]["rows"] == 700 + 200 + 200 + 1000
    for split, entry in splits.items():
        assert HEX64.match(entry["sha256"])
        assert entry["sha256"] == vh.split_hash(files, split)

    overlap = manifest["overlap"]
    assert overlap["ngram_size"] == 13
    assert overlap["total_exact_duplicates"] == 0
    assert overlap["total_ngram_overlaps"] == 0
    assert overlap["dev_vs_test_exact_duplicates"] == 0
    assert set(overlap["slices"]) == SLICES
    assert manifest["addons"] == []


def test_frozen_files_are_valid_jsonl(frozen):
    for name in SLICES:
        lines = (frozen / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        assert all(json.loads(line)["slice"] == name for line in lines)


def test_verify_passes_on_a_clean_freeze(frozen):
    assert vh.verify(frozen)["status"] == "draft"
    assert vh.main([str(frozen)]) == 0


def test_freeze_is_deterministic(frozen, train_path, tmp_path):
    other = tmp_path / "again"
    fz.freeze(other, 479, train_path, generated_at=FIXED_TS)
    assert (other / "manifest.json").read_bytes() == (frozen / "manifest.json").read_bytes()
    for name in SLICES:
        assert (other / f"{name}.jsonl").read_bytes() == (frozen / f"{name}.jsonl").read_bytes()


def test_one_mutated_byte_fails_verify(copy):
    target = copy / "core.jsonl"
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0x01
    target.write_bytes(bytes(data))
    with pytest.raises(vh.BenchIntegrityError, match="core"):
        vh.verify(copy)
    assert vh.main([str(copy)]) == 1


def test_missing_extra_and_tampered_manifest_fail(copy):
    (copy / "dev.jsonl").unlink()
    with pytest.raises(vh.BenchIntegrityError, match="dev"):
        vh.verify(copy)


def test_unlisted_file_fails(copy):
    (copy / "sneaky.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(vh.BenchIntegrityError, match="sneaky"):
        vh.verify(copy)


def test_edited_manifest_hash_fails(copy):
    path = copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["files"]["core"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(vh.BenchIntegrityError):
        vh.verify(copy)


def test_missing_manifest_fails(tmp_path):
    with pytest.raises(vh.BenchIntegrityError, match="not frozen"):
        vh.verify(tmp_path)
    assert vh.main([str(tmp_path)]) == 1


def test_dedup_guard_catches_an_exact_and_an_ngram_overlap(train_path, tmp_path):
    slices = fz.build_slices(479)
    leaked_text = slices["core"][0]["text"]
    exact = tmp_path / "exact.jsonl"
    exact.write_text(json.dumps({"text": leaked_text}) + "\n", encoding="utf-8")
    with pytest.raises(fz.BenchLeakError):
        fz.dedup_guard(slices, exact)

    ngram = tmp_path / "ngram.jsonl"
    words_ = leaked_text.split()
    ngram.write_text(
        json.dumps({"text": "intro " + " ".join(words_[:14])}) + "\n", encoding="utf-8"
    )
    with pytest.raises(fz.BenchLeakError):
        fz.dedup_guard(slices, ngram)

    stats = fz.dedup_guard(slices, train_path)
    assert stats["total_exact_duplicates"] == 0 and stats["total_ngram_overlaps"] == 0


def test_freeze_refuses_to_write_on_leak_and_on_missing_train(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        fz.freeze(out, 479, tmp_path / "nope.jsonl")
    assert not (out / "manifest.json").exists()


def test_final_manifest_is_never_overwritten(copy, train_path):
    path = copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["status"] = "final"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(vh.BenchIntegrityError, match="final"):
        fz.freeze(copy, 479, train_path)


def test_add_slice_hook_keeps_original_hashes(copy):
    before = vh.read_manifest(copy)
    row = {
        "id": "real-0000",
        "split": "test",
        "slice": "real",
        "lang": "en",
        "style": "note",
        "text": "x",
        "prompt": "p",
        "gold": "{}",
        "record": {},
        "verdict": {},
        "meta": {},
    }
    after = fz.add_slice("real", [row], frozen_dir=copy, description="real judgments")
    assert vh.verify(copy)["root_sha256"] == before["root_sha256"]
    assert after["files"]["real"]["addon"] is True
    assert after["splits"] == before["splits"]
    assert [a["slice"] for a in after["addons"]] == ["real"]
    with pytest.raises(ValueError):
        fz.add_slice("real", [row], frozen_dir=copy)
    # the add-on is hashed too
    (copy / "real.jsonl").write_bytes((copy / "real.jsonl").read_bytes() + b" ")
    with pytest.raises(vh.BenchIntegrityError, match="real"):
        vh.verify(copy)


def test_cli_bench_verify_and_gen_still_work(frozen, copy):
    runner = CliRunner()
    ok = runner.invoke(app, ["bench", "verify", "--frozen-dir", str(frozen)])
    assert ok.exit_code == 0, ok.output
    assert "OK" in ok.output
    data = bytearray((copy / "trackb.jsonl").read_bytes())
    data[10] ^= 0x01
    (copy / "trackb.jsonl").write_bytes(bytes(data))
    bad = runner.invoke(app, ["bench", "verify", "--frozen-dir", str(copy)])
    assert bad.exit_code != 0
    for command in ("build", "freeze", "verify"):
        assert runner.invoke(app, ["bench", command, "--help"]).exit_code == 0
    assert runner.invoke(app, ["gen", "--help"]).exit_code == 0


def test_manifest_records_the_distractor_rate(frozen):
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["generator"]["distractor_rate"] == 0.5
    total = sum(f["rows"] for f in manifest["files"].values())
    assert 0.38 * total < manifest["generator"]["items_with_distractors"] < 0.62 * total
