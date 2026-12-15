"""scripts/build_model_release.py: key rename, lora_B check, release folder, standalone rules."""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bmr = _load("build_model_release", "scripts/build_model_release.py")


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Minimal safetensors writer (float32 only) so the tests need no safetensors package."""
    header: dict = {"__metadata__": {"format": "pt"}}
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(blobs))


PREFIX = "base_model.model.model.language_model.layers.0.mlp.down_proj"


def make_adapter(dest: Path, b_value: float = 0.5) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    write_safetensors(
        dest / "adapter_model.safetensors",
        {
            f"{PREFIX}.lora_A.weight": np.ones((2, 3)),
            f"{PREFIX}.lora_B.weight": np.full((3, 2), b_value),
        },
    )
    cfg = {"base_model_name_or_path": "togethercomputer/Qwen3.5-4B", "r": 2, "peft_type": "LORA"}
    (dest / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (dest / "tokenizer.json").write_text("{}", encoding="utf-8")
    (dest / "chat_template.jinja").write_text("{{ x }}", encoding="utf-8")
    return dest


def make_tgz(adapter_dir: Path, tgz: Path) -> Path:
    with tarfile.open(tgz, "w:gz") as tf:
        for p in adapter_dir.iterdir():
            tf.add(p, arcname=p.name)
    return tgz


def test_remap_key_drops_language_model_only():
    assert bmr.remap_key(f"{PREFIX}.lora_A.weight") == (
        "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"
    )
    assert bmr.remap_key("base_model.model.model.layers.3.x") == "base_model.model.model.layers.3.x"


def test_remap_keeps_tensor_bytes(tmp_path):
    src = make_adapter(tmp_path / "a") / "adapter_model.safetensors"
    dst = tmp_path / "out.safetensors"
    info = bmr.remap_safetensors(src, dst)
    assert info == {"tensors": 2, "renamed": 2}
    h_new, start_new = bmr.read_header(dst)
    h_old, start_old = bmr.read_header(src)
    assert start_new % 8 == 0
    assert all(".language_model." not in k for k in h_new)
    assert h_new["__metadata__"] == {"format": "pt"}
    old_data = src.read_bytes()[start_old:]
    new_data = dst.read_bytes()[start_new:]
    assert old_data == new_data
    key = "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"
    assert h_new[key]["data_offsets"] == h_old[f"{PREFIX}.lora_B.weight"]["data_offsets"]


def test_remap_collision_is_refused(tmp_path):
    write_safetensors(
        tmp_path / "c.safetensors",
        {"a.language_model.w": np.ones(2), "a.w": np.ones(2)},
    )
    with pytest.raises(SystemExit, match="collision"):
        bmr.remap_safetensors(tmp_path / "c.safetensors", tmp_path / "o.safetensors")


def test_lora_b_check_sums_and_flags_zero(tmp_path):
    good = make_adapter(tmp_path / "g", b_value=0.5) / "adapter_model.safetensors"
    check = bmr.lora_b_check(good)
    assert check == {"modules": 1, "abs_sum": pytest.approx(3.0), "all_zero_modules": 0}
    assert bmr.adapter_ok(check)
    zero = make_adapter(tmp_path / "z", b_value=0.0) / "adapter_model.safetensors"
    assert not bmr.adapter_ok(bmr.lora_b_check(zero))


def test_lora_b_check_reads_bfloat16(tmp_path):
    path = tmp_path / "bf.safetensors"
    bf16_one = struct.pack("<H", 0x3F80)  # 1.0 in bfloat16
    raw = bf16_one * 4
    header = {"x.lora_B.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + raw)
    assert bmr.lora_b_check(path)["abs_sum"] == pytest.approx(4.0)


def test_build_makes_a_complete_release(tmp_path):
    tgz = make_tgz(make_adapter(tmp_path / "src"), tmp_path / "best.tgz")
    out = tmp_path / "release"
    manifest = bmr.build(tgz, out)
    for name in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "README.md",
        "inference_example.py",
        "merge_and_gguf.md",
        "release_manifest.json",
        "rihai_rules/README.md",
        "rihai_rules/plain_language.py",
        "rihai_rules/rihai/rules/bnss479.py",
        "rihai_rules/rihai/tables/offences_bns.csv",
    ):
        assert (out / name).exists(), name
    cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen3.5-4B"
    assert cfg["r"] == 2
    assert manifest["lora_B"]["abs_sum"] == pytest.approx(3.0)
    assert manifest["key_rename"]["renamed"] == 2
    keys = list(bmr.read_header(out / "adapter_model.safetensors")[0])
    assert not any(".language_model." in k for k in keys)


def test_build_refuses_an_all_zero_adapter(tmp_path):
    tgz = make_tgz(make_adapter(tmp_path / "src", b_value=0.0), tmp_path / "best.tgz")
    with pytest.raises(SystemExit, match="adapter check failed"):
        bmr.build(tgz, tmp_path / "release")


def test_model_card_header_and_placeholders(tmp_path):
    tgz = make_tgz(make_adapter(tmp_path / "src"), tmp_path / "best.tgz")
    out = tmp_path / "release"
    bmr.build(tgz, out)
    card = (out / "README.md").read_text(encoding="utf-8")
    head = card.split("---")[1]
    for needle in (
        "license: apache-2.0",
        "base_model: Qwen/Qwen3.5-4B",
        "library_name: peft",
        "- en",
        "- hi",
        "- mr",
        "abhi-0404/rihaibench-479",
    ):
        assert needle in head, needle
    assert "VISUALIZE" not in card and "to be added" not in card and "will be added" not in card
    assert "```mermaid" not in card
    base = "https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/assets/"
    for image in ("flow.png", "headline_core.png"):
        assert base + image in card
        assert (out / "assets" / image).is_file()
    assert "Best result on RihaiBench-479 (state of the art among the baselines we ran)" in card
    assert "{{" not in card and "[[" not in card
    assert "model-index:" in head
    gguf = (out / "merge_and_gguf.md").read_text(encoding="utf-8")
    assert "{{" not in gguf and "[[" not in gguf
    assert "97b9a24d18eb13fd8956effbd46a42aa2b021e8848f4104889eb52bb584fe9a3" in gguf


def test_release_text_has_no_long_dashes_or_ai_credit():
    for path in (ROOT / "scripts" / "model_release").iterdir():
        if not path.is_file() or path.suffix not in {".md", ".py"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert "\u2013" not in text and "\u2014" not in text, path.name
        assert "claude" not in text.lower(), path.name


def test_rules_folder_decides_without_the_repository(tmp_path):
    """Import the copied engine with only rihai_rules on the path and decide one case."""
    tgz = make_tgz(make_adapter(tmp_path / "src"), tmp_path / "best.tgz")
    out = tmp_path / "release"
    bmr.build(tgz, out)
    code = (
        "import sys, json\n"
        f"sys.path.insert(0, {str(out / 'rihai_rules')!r})\n"
        "import rihai\n"
        "from rihai.eval.parse import parse_model_output\n"
        "from rihai.eval.pipeline import run_pipeline\n"
        "from plain_language import summary_lines\n"
        "raw = json.dumps({'offences': [{'code': 'BNS', 'section': '351(2)', 'max_years': 2,"
        " 'life_or_death': False}], 'custody_start': '2026-03-23', 'reference_date': '2027-03-22',"
        " 'first_time_offender': False, 'other_pending_cases': False, 'missing_facts': [],"
        " 'status': 'INSUFFICIENT_INFO', 'eligible_from': None})\n"
        "facts, err = parse_model_output(raw)\n"
        "v = run_pipeline(facts).verdict\n"
        "print(rihai.__file__)\n"
        "print(v.status.value, v.eligible_from)\n"
        "print('\\n'.join(summary_lines(v)))\n"
    )
    env = {**os.environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert str(out) in lines[0]
    assert lines[1] == "ELIGIBLE_ON_DATE 2027-03-23"
    assert "Eligible from: 23 Mar 2027" in done.stdout


def test_inference_example_decide_ignores_model_status(tmp_path):
    """decide() trusts the engine: a life offence stays excluded whatever the model says."""
    tgz = make_tgz(make_adapter(tmp_path / "src"), tmp_path / "best.tgz")
    out = tmp_path / "release"
    bmr.build(tgz, out)
    code = (
        "import sys, json\n"
        f"sys.path.insert(0, {str(out)!r})\n"
        "import inference_example as ex\n"
        "raw = '```json\\n' + json.dumps({'offences': [{'code': 'BNS', 'section': '103(1)',"
        " 'max_years': None, 'life_or_death': None}], 'custody_start': '2025-01-01',"
        " 'reference_date': '2026-01-01', 'first_time_offender': True,"
        " 'other_pending_cases': False, 'missing_facts': [], 'status': 'ELIGIBLE_NOW',"
        " 'eligible_from': '2025-06-01'}) + '\\n```'\n"
        "facts, lines = ex.decide(raw)\n"
        "print(facts['status'])\n"
        "print('\\n'.join(lines))\n"
        "print(ex.decide('no json here')[1][0])\n"
    )
    env = {**os.environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    assert "ELIGIBLE_NOW" in done.stdout.splitlines()[0]  # the model's own claim is only echoed
    assert "Decision: Not covered: life or death offence" in done.stdout
    assert "could not be read as case facts (no_json)" in done.stdout
