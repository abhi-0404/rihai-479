"""rihai.export.kaggle_runner with a fake Kaggle api: no network, no credentials."""

from __future__ import annotations

import gzip
import json
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from rihai.cli import app
from rihai.export import kaggle_runner as kr


class FakeApi:
    def __init__(self, exists: bool = False, statuses: list[str] | None = None):
        self.exists = exists
        self.calls: list[tuple] = []
        self.statuses = list(statuses or ["complete"])
        self.output_files: dict[str, str] = {}

    def dataset_status(self, ref):
        self.calls.append(("dataset_status", ref))
        if not self.exists:
            raise RuntimeError("404")
        return "ready"

    def dataset_create_new(self, folder, public=False, quiet=False, **kw):
        self.calls.append(("create", folder, public))
        self.exists = True

    def dataset_create_version(self, folder, version_notes, quiet=False, **kw):
        self.calls.append(("version", folder))

    def kernels_push(self, folder, acc=None, **kw):
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text("utf-8"))
        self.calls.append(("push", meta, acc))

    def kernels_status(self, kernel):
        self.calls.append(("status", kernel))
        name = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return SimpleNamespace(status=SimpleNamespace(name=name.upper()), failure_message="")

    def kernels_output(self, kernel, path, force=False, quiet=True, page_token=None, **kw):
        self.calls.append(("output", kernel))
        for rel, text in self.output_files.items():
            target = Path(path) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        return list(self.output_files), None

    def kernels_logs(self, kernel):
        return "log text"


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "rihai" / "eval" / "prompts").mkdir(parents=True)
    (root / "rihai" / "eval" / "prompts" / "__init__.py").write_text("# prompts\n")
    (root / "rihai" / "eval" / "prompts" / "rule_479.txt").write_text("rule\n")
    (root / "rihai" / "__init__.py").write_text("")
    (root / "rihai" / "__pycache__").mkdir()
    (root / "rihai" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"junk")
    (root / "configs" / "eval").mkdir(parents=True)
    (root / "configs" / "eval" / "decoding.yaml").write_text("max_tokens: 400\n")
    (root / "bench_frozen").mkdir()
    (root / "bench_frozen" / "dev.jsonl").write_text('{"id": "d1"}\n')
    return root


def make_adapter_tgz(path: Path) -> Path:
    src = path.parent / "adapter_src"
    src.mkdir()
    (src / "adapter_config.json").write_text("{}")
    (src / "adapter_model.safetensors").write_bytes(b"w" * 100)
    (src / "tokenizer.json").write_text("{}")
    with gzip.open(path, "wb") as raw, tarfile.open(fileobj=raw, mode="w") as tf:
        for f in src.iterdir():
            tf.add(f, arcname="./" + f.name)
    return path


def runner(repo, api, tmp_path):
    return kr.KaggleRunner(
        api, "someuser", root=repo, work_dir=tmp_path / "work", sleep=lambda s: None
    )


# --------------------------------------------------------------------------- credentials


def test_load_credentials_maps_kgat_key_to_api_token(tmp_path, monkeypatch):
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text("KAGGLE_USERNAME=bob\nKAGGLE_KEY=KGAT_abc123\n# c\n")
    assert kr.load_credentials(env) == "bob"
    import os

    assert os.environ["KAGGLE_API_TOKEN"] == "KGAT_abc123"
    monkeypatch.delenv("KAGGLE_API_TOKEN")
    monkeypatch.delenv("KAGGLE_USERNAME")
    monkeypatch.delenv("KAGGLE_KEY", raising=False)


def test_load_credentials_requires_both(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    with pytest.raises(kr.KaggleRunnerError):
        kr.load_credentials(tmp_path / "missing.env")


# --------------------------------------------------------------------------- stage


def test_code_zip_has_code_and_configs_without_caches(repo, tmp_path):
    out = kr.build_code_zip(tmp_path / "c.zip", repo)
    names = set(zipfile.ZipFile(out).namelist())
    assert "rihai/eval/prompts/rule_479.txt" in names
    assert "configs/eval/decoding.yaml" in names
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    again = kr.build_code_zip(tmp_path / "c2.zip", repo)
    assert out.read_bytes() == again.read_bytes()  # deterministic


def test_stage_creates_private_dataset_then_versions(repo, tmp_path):
    adapter = make_adapter_tgz(tmp_path / "best.tgz")
    api = FakeApi(exists=False)
    r = runner(repo, api, tmp_path)
    info = r.stage(["dev"], {"smoke": adapter})
    assert info["action"] == "create" and info["status"] == "ready"
    create = next(c for c in api.calls if c[0] == "create")
    assert create[2] is False  # public=False
    meta = json.loads((r.stage_dir / "dataset-metadata.json").read_text())
    assert meta["id"] == "someuser/rihai-eval-inputs" and meta["isPrivate"] is True
    assert set(info["files"]) >= {"rihai_code.zip", "bench_dev.jsonl", "adapter_smoke.tar.gz"}
    with tarfile.open(r.stage_dir / "adapter_smoke.tar.gz") as tf:
        assert sorted(tf.getnames()) == ["adapter_config.json", "adapter_model.safetensors"]
    assert r.stage(["dev"])["action"] == "version"


def test_stage_without_upload_makes_no_api_call(repo, tmp_path):
    api = FakeApi()
    info = runner(repo, api, tmp_path).stage(["dev"], upload=False)
    assert info["action"] == "none" and api.calls == []


def test_stage_missing_split_or_adapter_fails(repo, tmp_path):
    r = runner(repo, FakeApi(), tmp_path)
    with pytest.raises(kr.KaggleRunnerError):
        r.stage(["nope"], upload=False)
    with pytest.raises(kr.KaggleRunnerError):
        r.stage(["dev"], {"x": tmp_path / "absent.tgz"}, upload=False)


# --------------------------------------------------------------------------- run


def test_run_pushes_private_gpu_kernel_with_internet(repo, tmp_path):
    api = FakeApi()
    r = runner(repo, api, tmp_path)
    r.stage(["dev"], {"smoke": make_adapter_tgz(tmp_path / "b.tgz")}, upload=False)
    job = r.run("Qwen/Qwen3.5-2B", "dev", ["zero_shot", "five_shot"], ["base", "smoke"], name="t1")
    push = next(c for c in api.calls if c[0] == "push")
    meta, acc = push[1], push[2]
    assert acc == "NvidiaTeslaT4"
    assert meta["is_private"] is True and meta["enable_gpu"] is True
    assert meta["enable_internet"] is True and meta["id"] == "someuser/rihai-eval-t1"
    assert meta["dataset_sources"] == ["someuser/rihai-eval-inputs"]
    assert job["config"]["arms"] == ["zero_shot", "few_shot"]
    assert job["config"]["labels"] == {"base": "qwen3.5-2b", "smoke": "qwen3.5-2b__smoke"}
    script = (Path(job["folder"]) / "script.py").read_text()
    compile(script, "script.py", "exec")  # the rendered kernel is valid python
    assert "__CONFIG_JSON__" not in script and "enable_thinking" in script
    assert "KGAT" not in script


def test_run_rejects_unstaged_or_bad_input(repo, tmp_path):
    r = runner(repo, FakeApi(), tmp_path)
    with pytest.raises(kr.KaggleRunnerError):
        r.run("Qwen/Qwen3.5-2B", "dev", ["zero_shot"])  # nothing staged
    r.stage(["dev"], upload=False)
    with pytest.raises(kr.KaggleRunnerError):
        r.run("Qwen/Qwen3.5-2B", "dev", ["zero_shot"], ["ghost"])
    with pytest.raises(kr.KaggleRunnerError):
        r.run("Qwen/Qwen3.5-2B", "dev", ["bad_arm"])
    with pytest.raises(kr.KaggleRunnerError):
        r.run("Qwen/Qwen3.5-2B", "dev", ["zero_shot"], dtype="bfloat16")


# --------------------------------------------------------------------------- status and fetch


def pushed(repo, tmp_path, api):
    r = runner(repo, api, tmp_path)
    r.stage(["dev"], upload=False)
    r.run("Qwen/Qwen3.5-2B", "dev", ["zero_shot"], name="t2")
    return r


def test_status_wait_polls_until_complete(repo, tmp_path):
    api = FakeApi(statuses=["queued", "running", "running", "complete"])
    r = pushed(repo, tmp_path, api)
    seen = []
    final = r.wait("t2", interval=1, on_poll=lambda s: seen.append(s["status"]))
    assert seen == ["queued", "running", "running", "complete"] and final["status"] == "complete"


def test_wait_returns_on_error(repo, tmp_path):
    r = pushed(repo, tmp_path, FakeApi(statuses=["running", "error"]))
    assert r.wait("t2", interval=1)["status"] == "error"


def test_fetch_places_predictions_by_label_arm_split(repo, tmp_path):
    api = FakeApi()
    api.output_files = {
        "out/qwen3.5-2b/zero_shot/dev/predictions.jsonl": '{"id": "d1", "raw": "{}"}\n',
        "out/run_meta.json": '{"elapsed_s": 12}',
    }
    r = pushed(repo, tmp_path, api)
    out_root = tmp_path / "evalroot"
    placed = r.fetch("t2", out_root=out_root)
    target = out_root / "qwen3.5-2b" / "zero_shot" / "dev" / "predictions.jsonl"
    assert placed == [target] and target.read_text().startswith('{"id": "d1"')
    assert r.run_meta("t2") == {"elapsed_s": 12}


def test_fetch_without_predictions_raises(repo, tmp_path):
    r = pushed(repo, tmp_path, FakeApi())
    with pytest.raises(kr.KaggleRunnerError):
        r.fetch("t2", out_root=tmp_path / "o")


def test_fetch_incomplete_run_raises_and_removes_stale_file(repo, tmp_path):
    api = FakeApi()
    api.output_files = {
        "out/qwen3.5-2b/zero_shot/dev/predictions.jsonl": '{"id": "d1", "raw": "{}"}\n',
        "out/run_meta.json": '{"error": "adapter did not load"}',
    }
    r = pushed(repo, tmp_path, api)
    out_root = tmp_path / "evalroot"
    stale = out_root / "qwen3.5-2b" / "zero_shot" / "dev" / "predictions.jsonl"
    stale.parent.mkdir(parents=True)
    stale.write_text("old run")
    with pytest.raises(kr.KaggleRunnerError, match="incomplete"):
        r.fetch("t2", out_root=out_root)
    assert stale.read_text().startswith('{"id": "d1"')  # replaced, never the old file


def test_unknown_job(repo, tmp_path):
    with pytest.raises(kr.KaggleRunnerError):
        runner(repo, FakeApi(), tmp_path).status("ghost")


# --------------------------------------------------------------------------- CLI


def test_cli_kaggle_help_lists_commands():
    res = CliRunner().invoke(app, ["kaggle", "--help"])
    assert res.exit_code == 0
    for cmd in ("stage", "run", "status", "fetch"):
        assert cmd in res.output


def test_cli_stage_rejects_bad_adapter_option():
    res = CliRunner().invoke(app, ["kaggle", "stage", "--adapter", "no_equals_sign"])
    assert res.exit_code != 0


def test_rendered_kernel_script_compiles():
    import ast

    from rihai.export.kaggle_template import KERNEL_TEMPLATE

    script = KERNEL_TEMPLATE.replace("__CONFIG_JSON__", json.dumps({"split": "dev"}))
    ast.parse(script)
