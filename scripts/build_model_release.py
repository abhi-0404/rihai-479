"""Assemble the Hugging Face model release folder for abhi-0404/rihai-479-qwen3.5-4b (final: v2inv).

Output: runs/hf_model_release/ (re-created on every run; nothing outside it is written).
  adapter_model.safetensors  the AutoScientist LoRA with keys renamed to the text-only form
  adapter_config.json        base_model_name_or_path set to Qwen/Qwen3.5-4B, nothing else changed
  tokenizer files            tokenizer.json, tokenizer_config.json, special_tokens_map.json,
                             chat_template.jinja (when the archive has them)
  README.md                  the model card (scripts/model_release/README.template.md), every result
                             number read from runs/eval/final_results.json at build time
  rihai_rules/               rule engine, offence tables, prompt, parser, plain-language text
  assets/flow.png, assets/headline_core.png   the two pictures the card shows (linked by URL)
  inference_example.py       transformers + peft: read one note, run the engine, explain
  merge_and_gguf.md          how the GGUF files are made on Kaggle, with their sizes and hashes
  release_manifest.json      sha256 of every file and the adapter checks

Why the key rename: AutoScientist trains Qwen3.5 as the multimodal wrapper, so adapter keys read
`base_model.model.model.language_model.layers.N...`. `AutoModelForCausalLM` names the same modules
`base_model.model.model.layers.N...`; without the rename peft attaches nothing and the adapter is
silently a no-op (the same fix lives in rihai/export/kaggle_template.py, inside the kernel text).
The rename only touches the safetensors header, so the tensor bytes are copied unchanged. The
script needs no torch or safetensors: numpy reads the lora_B tensors for the check.

A null cell in the results file (a split still being scored) prints "not measured yet" in the
card, so the build is simply rerun once `scripts/final_results.py` has been rerun. The same card is
also written to docs/MODEL_CARD.md (skip with --docs-card "").

Usage: uv run --offline python scripts/build_model_release.py [--adapter PATH] [--out DIR]
                                                              [--results JSON] [--docs-card PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "model_release"
sys.path.insert(0, str(ASSETS))
import card_text  # noqa: E402  (scripts/model_release/card_text.py: numbers and tables for the card)

DEFAULT_RESULTS = ROOT / "runs" / "eval" / "final_results.json"
DEFAULT_DOCS_CARD = ROOT / "docs" / "MODEL_CARD.md"
DEFAULT_NOTEBOOK = ROOT / "notebooks" / "kaggle_rihai479_demo.ipynb"
DEFAULT_ADAPTER = ROOT / "runs" / "autoscientist" / "v2inv_qwen35_4b" / "best.tgz"
DEFAULT_OUT = ROOT / "runs" / "hf_model_release"

BASE_MODEL = "Qwen/Qwen3.5-4B"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)
# Files of the repository's `rihai` package the decision step needs, copied under
# rihai_rules/rihai/ so `sys.path.insert(0, "rihai_rules")` makes `import rihai...` work.
RULE_FILES = (
    "__init__.py",
    "schema.py",
    "rules/__init__.py",
    "rules/base.py",
    "rules/bnss479.py",
    "rules/config.py",
    "rules/config_479.yaml",
    "tables/__init__.py",
    "tables/load.py",
    "tables/offences_bns.csv",
    "tables/offences_ipc.csv",
    "tables/ipc_bns_map.csv",
    "tables/trackb_sections.csv",
    "gen/__init__.py",
    "gen/prompt.py",
    "eval/__init__.py",
    "eval/parse.py",
    "eval/pipeline.py",
    "eval/grounding.py",
    "verify/__init__.py",
    "verify/extract.py",
)
# Pictures the card shows. The card links them by absolute URL
# (https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/assets/<name>) so that they
# render on Hugging Face and on Kaggle; they are copied into the release folder's assets/.
CARD_IMAGES = ("flow.png", "headline_core.png", "results_card.png")
ASSET_COPIES = {
    "inference_example.py": "inference_example.py",
    "plain_language.py": "rihai_rules/plain_language.py",
}

_DTYPES = {"F32": np.float32, "F16": np.float16, "F64": np.float64}

RULES_README = """\
# rihai_rules

The rule engine and offence tables of Rihai-479, copied from the project repository
(https://github.com/abhi-0404/rihai-479) so that the decision step runs
without it. Dataset: https://huggingface.co/datasets/abhi-0404/rihaibench-479

Use: `sys.path.insert(0, "rihai_rules")`, then `import rihai.eval.pipeline`. Needs `pydantic`,
`python-dateutil` and `pyyaml`, no GPU. `plain_language.py` turns a verdict into plain sentences.

Files copied from the repository (unchanged): schema.py, rules/ (Section 479 BNSS engine and its
config), tables/ (BNS and IPC offence tables with maximum punishments), gen/prompt.py (the fixed
model prompt), eval/parse.py (JSON extraction), eval/pipeline.py (model facts to engine verdict),
eval/grounding.py and verify/extract.py (imported by the pipeline; grounding is off by default).
Legal reading of each rule: docs/RULES_SPEC.md in the repository. Screening aid, not legal advice.
"""


# ------------------------------------------------------------------ archive and safetensors
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_archive(src: Path, dest: Path) -> None:
    """Unpack a gzip or zstd tarball (AutoScientist's .tgz is zstd inside) into dest."""
    dest.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as handle:
        magic = handle.read(4)
    if magic[:2] == b"\x1f\x8b":
        with tarfile.open(src, "r:gz") as tf:
            tf.extractall(dest, filter="data")
        return
    for exe in (shutil.which("bsdtar"), r"C:\Windows\System32\tar.exe", shutil.which("tar")):
        if not exe or not Path(exe).exists():
            continue
        done = subprocess.run(
            [exe, "-xf", str(src), "-C", str(dest)], capture_output=True, text=True
        )
        if done.returncode == 0:
            return
    raise SystemExit(f"could not unpack {src} (needs a tar that reads zstd, e.g. bsdtar)")


def read_header(path: Path) -> tuple[dict, int]:
    """(header dict, byte offset where tensor data starts) of a safetensors file."""
    with path.open("rb") as handle:
        (n,) = struct.unpack("<Q", handle.read(8))
        return json.loads(handle.read(n)), 8 + n


def remap_key(key: str) -> str:
    """`...model.language_model.layers.N...` to `...model.layers.N...` (text-only CausalLM)."""
    return key.replace(".language_model.", ".")


def remap_safetensors(src: Path, dst: Path) -> dict:
    """Write `src` to `dst` with remapped tensor names. Tensor bytes are copied unchanged.

    Returns {"tensors": n, "renamed": n_renamed}. Raises if two names collapse into one."""
    header, start = read_header(src)
    meta = header.get("__metadata__")
    new_header: dict = {} if meta is None else {"__metadata__": meta}
    renamed = 0
    for key, value in header.items():
        if key == "__metadata__":
            continue
        new_key = remap_key(key)
        if new_key in new_header:
            raise SystemExit(f"key collision after remap: {new_key}")
        renamed += new_key != key
        new_header[new_key] = value
    blob = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)  # keep tensor data 8-byte aligned
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("<Q", len(blob)))
        fout.write(blob)
        fin.seek(start)
        shutil.copyfileobj(fin, fout, 1 << 22)
    return {"tensors": len(new_header) - (meta is not None), "renamed": renamed}


def _tensor(path: Path, start: int, info: dict) -> np.ndarray:
    lo, hi = info["data_offsets"]
    with path.open("rb") as handle:
        handle.seek(start + lo)
        raw = handle.read(hi - lo)
    dtype = info["dtype"]
    if dtype == "BF16":
        bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return bits.view(np.float32)
    if dtype not in _DTYPES:
        raise SystemExit(f"unsupported tensor dtype {dtype}")
    return np.frombuffer(raw, dtype=_DTYPES[dtype])


def lora_b_check(path: Path) -> dict:
    """{"modules", "abs_sum", "all_zero_modules"} over every lora_B tensor in the file."""
    header, start = read_header(path)
    modules = 0
    total = 0.0
    zero = 0
    for key, info in header.items():
        if key == "__metadata__" or "lora_B" not in key:
            continue
        modules += 1
        s = float(np.abs(_tensor(path, start, info)).sum(dtype=np.float64))
        total += s
        zero += s == 0.0
    return {"modules": modules, "abs_sum": total, "all_zero_modules": zero}


def adapter_ok(check: dict) -> bool:
    return check["modules"] > 0 and check["abs_sum"] > 0.0 and check["all_zero_modules"] == 0


# ------------------------------------------------------------------ release pieces
def find_adapter_dir(root: Path) -> Path:
    hits = sorted(root.rglob("adapter_config.json"))
    if not hits or not (hits[0].parent / "adapter_model.safetensors").exists():
        raise SystemExit(f"no adapter_config.json + adapter_model.safetensors under {root}")
    return hits[0].parent


def write_adapter_config(src: Path, dst: Path) -> None:
    """Same config, base_model_name_or_path pointed at the public base model."""
    cfg = json.loads(src.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = BASE_MODEL
    dst.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def copy_rules(out: Path) -> None:
    for rel in RULE_FILES:
        target = out / "rihai_rules" / "rihai" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "rihai" / rel, target)
    (out / "rihai_rules" / "README.md").write_text(RULES_README, encoding="utf-8", newline="\n")


def render_text(template: str, values: dict[str, str]) -> str:
    """A template from scripts/model_release/ with every [[KEY]] filled in; none may be left."""
    text = (ASSETS / template).read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace(f"[[{key}]]", value)
    if "[[" in text or "{{" in text:
        raise SystemExit(f"{template} has an unfilled placeholder")
    return text


def render_card(values: dict[str, str]) -> str:
    """The model card (README.template.md) with [[KEY]] build values filled in."""
    return render_text("README.template.md", values)


def build(adapter_archive: Path, out: Path, results_path: Path = DEFAULT_RESULTS) -> dict:
    if not adapter_archive.exists():
        raise SystemExit(f"adapter archive not found: {adapter_archive}")
    results = card_text.load_results(results_path)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    with tempfile.TemporaryDirectory() as tmp:
        extract_archive(adapter_archive, Path(tmp))
        adir = find_adapter_dir(Path(tmp))
        weights = adir / "adapter_model.safetensors"
        before = lora_b_check(weights)
        remap = remap_safetensors(weights, out / "adapter_model.safetensors")
        write_adapter_config(adir / "adapter_config.json", out / "adapter_config.json")
        for name in TOKENIZER_FILES:
            if (adir / name).exists():
                shutil.copyfile(adir / name, out / name)

    after = lora_b_check(out / "adapter_model.safetensors")
    if not adapter_ok(after):
        raise SystemExit(f"adapter check failed after the rename: {after}")
    if abs(after["abs_sum"] - before["abs_sum"]) > 1e-6 * max(1.0, before["abs_sum"]):
        raise SystemExit(f"lora_B sum changed in the rename: {before} -> {after}")
    keys = [k for k in read_header(out / "adapter_model.safetensors")[0] if k != "__metadata__"]
    if any(".language_model." in k for k in keys):
        raise SystemExit("a language_model key is still present after the rename")

    copy_rules(out)
    for name, rel in ASSET_COPIES.items():
        shutil.copyfile(ASSETS / name, out / rel)
    (out / "assets").mkdir()
    for name in CARD_IMAGES:
        shutil.copyfile(ROOT / "docs" / "assets" / "charts" / name, out / "assets" / name)
    adapter_sha = sha256_of(out / "adapter_model.safetensors")
    values = {
        **card_text.build_values(results),
        "LORA_B_SUM": f"{after['abs_sum']:,.1f}",
        "LORA_B_MODULES": str(after["modules"]),
        "ADAPTER_SHA256": adapter_sha,
    }
    (out / "README.md").write_text(render_card(values), encoding="utf-8", newline="\n")
    (out / "merge_and_gguf.md").write_text(
        render_text("merge_and_gguf.md", values), encoding="utf-8", newline="\n"
    )

    manifest = {
        "model": "rihai-479 final adapter (v2inv)",
        "base_model": BASE_MODEL,
        "source_archive": adapter_archive.name,
        "source_archive_sha256": sha256_of(adapter_archive),
        "key_rename": remap,
        "key_example": keys[0],
        "lora_B": after,
        "files": {},
    }
    for p in sorted(out.rglob("*")):
        if p.is_file():
            manifest["files"][p.relative_to(out).as_posix()] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_of(p),
            }
    (out / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def refresh_notebook(path: Path, results_path: Path) -> bool:
    """Rewrite the notebook's one results sentence from the results file (text cell only)."""
    with path.open(encoding="utf-8", newline="") as handle:
        raw = handle.read()
    nb = json.loads(raw)
    if not card_text.update_notebook(nb, card_text.load_results(results_path)):
        return False
    eol = "\r\n" if "\r\n" in raw else "\n"
    text = json.dumps(nb, indent=1, ensure_ascii=False).replace("\n", eol)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--docs-card", default=str(DEFAULT_DOCS_CARD), help='"" to skip')
    ap.add_argument("--notebook", default=str(DEFAULT_NOTEBOOK), help='"" to skip')
    args = ap.parse_args()
    manifest = build(args.adapter, args.out, args.results)
    if args.docs_card:
        shutil.copyfile(args.out / "README.md", args.docs_card)
    if args.notebook and Path(args.notebook).exists():
        refresh_notebook(Path(args.notebook), args.results)
    files = sorted(p for p in args.out.rglob("*") if p.is_file())
    for p in files:
        print(f"{p.stat().st_size:>12,}  {p.relative_to(args.out).as_posix()}")
    total = sum(p.stat().st_size for p in files)
    check = manifest["lora_B"]
    print(f"{len(files)} files, {total / 1e6:.1f} MB")
    print(
        f"lora_B check: {check['modules']} modules, sum|lora_B| = {check['abs_sum']:.4f}, "
        f"all-zero modules = {check['all_zero_modules']}; keys renamed: "
        f"{manifest['key_rename']['renamed']} of {manifest['key_rename']['tensors']}"
    )


if __name__ == "__main__":
    main()
