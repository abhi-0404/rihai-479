"""The merge + GGUF export kernel path of rihai.export.kaggle_runner (fake Kaggle api)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rihai.cli import app
from rihai.export import kaggle_runner as kr
from rihai.export.kaggle_export_template import KERNEL_TEMPLATE
from tests.test_kaggle_runner import FakeApi, make_adapter_tgz, repo, runner  # noqa: F401


def staged_runner(repo, tmp_path, api):  # noqa: F811
    r = runner(repo, api, tmp_path)
    r.stage(["dev"], {"smoke": make_adapter_tgz(tmp_path / "b.tgz")}, upload=False)
    return r


def test_export_pushes_private_cpu_kernel_without_staging(repo, tmp_path):  # noqa: F811
    api = FakeApi()
    r = staged_runner(repo, tmp_path, api)
    job = r.export("smoke", name="t3")
    kinds = [c[0] for c in api.calls]
    assert kinds == ["push"]  # no dataset create or version call
    meta, acc = api.calls[0][1], api.calls[0][2]
    assert acc is None  # CPU session: no accelerator
    assert meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["enable_internet"] is True and meta["id"] == "someuser/rihai-export-t3"
    assert meta["dataset_sources"] == ["someuser/rihai-eval-inputs"]
    assert job["config"]["adapter"] == "smoke" and job["config"]["llama_tag"] == kr.LLAMA_CPP_TAG
    script = (Path(job["folder"]) / "script.py").read_text()
    ast.parse(script)
    assert "__CONFIG_JSON__" not in script and "KGAT" not in script
    assert r.status("t3")["kernel"] == "someuser/rihai-export-t3"  # job lookup by short name


def test_export_rejects_unstaged_or_bad_input(repo, tmp_path):  # noqa: F811
    r = runner(repo, FakeApi(), tmp_path)
    with pytest.raises(kr.KaggleRunnerError):
        r.export("smoke")  # nothing staged
    r.stage(["dev"], upload=False)
    with pytest.raises(kr.KaggleRunnerError):
        r.export("ghost")
    with pytest.raises(kr.KaggleRunnerError):
        r.export("base")
    with pytest.raises(kr.KaggleRunnerError):
        r.export("smoke", dtype="bfloat16")


def test_fetch_export_skips_big_files_and_needs_meta(repo, tmp_path):  # noqa: F811
    api = FakeApi()
    api.output_files = {
        "export/run_meta.json": '{"elapsed_s": 5}',
        "export/sample_outputs.jsonl": '{"id": "dev-0000"}\n',
    }
    r = staged_runner(repo, tmp_path, api)
    r.export("smoke", name="t4")
    placed = r.fetch_export("t4", out_root=tmp_path / "exp")
    assert {p.name for p in placed} == {"run_meta.json", "sample_outputs.jsonl"}
    # the api call carried the pattern that excludes .gguf and .safetensors
    pattern = kr.SMALL_OUTPUT_PATTERN
    assert re.search(pattern, "export/run_meta.json")
    assert not re.search(pattern, "gguf/rihai-479-q4_k_m.gguf")
    assert not re.search(pattern, "model.safetensors")
    empty = FakeApi()
    (tmp_path / "x").mkdir()
    r2 = staged_runner(repo, tmp_path / "x", empty)
    r2.export("smoke", name="t5")
    with pytest.raises(kr.KaggleRunnerError):
        r2.fetch_export("t5", out_root=tmp_path / "exp2")


def test_fetch_export_passes_file_pattern(repo, tmp_path):  # noqa: F811
    seen: list[dict] = []

    class Spy(FakeApi):
        def kernels_output(self, kernel, path, **kw):
            seen.append(kw)
            return super().kernels_output(kernel, path, **kw)

    api = Spy()
    api.output_files = {"export/run_meta.json": "{}"}
    r = staged_runner(repo, tmp_path, api)
    r.export("smoke", name="t6")
    r.fetch_export("t6", out_root=tmp_path / "e1")
    r.fetch_export("t6", out_root=tmp_path / "e2", include_gguf=True)
    assert seen[0]["file_pattern"] == kr.SMALL_OUTPUT_PATTERN
    assert "file_pattern" not in seen[1]


def test_export_template_compiles_and_has_the_steps():
    script = KERNEL_TEMPLATE.replace("__CONFIG_JSON__", json.dumps({"split": "dev"}))
    ast.parse(script)
    for needle in (
        "merge_and_unload",
        "pip uninstall -y -q torchao",
        "convert_hf_to_gguf.py",
        "llama-quantize",
        "llama-completion",
        "Q4_K_M",
        "sha256",
        "run_meta.json",
    ):
        assert needle in script


def test_cli_lists_export_commands():
    res = CliRunner().invoke(app, ["kaggle", "--help"])
    assert res.exit_code == 0
    assert "export" in res.output and "fetch-export" in res.output
