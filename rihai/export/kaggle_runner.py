"""Remote GPU evaluation on Kaggle: stage inputs, push a kernel, poll it, fetch predictions.

Everything is PRIVATE (dataset and kernel). Uses the official `kaggle` package (2.x), which takes
the new-style KGAT_ token from the KAGGLE_API_TOKEN environment variable; `load_credentials`
fills that from KAGGLE_KEY in .env. Secrets are never printed or written to any output.

Flow
  stage   zip of the rihai package + configs/eval, bench split(s), optional adapter tarballs ->
          private dataset <user>/rihai-eval-inputs (created, or a new version)
  run     private GPU (T4) kernel with internet on, rendered from kaggle_template.KERNEL_TEMPLATE
  status  kernel session status (optionally poll until it finishes)
  fetch   kernel output -> runs/eval/<label>/<arm>/<split>/predictions.jsonl (+ run_meta.json)
  export  private CPU kernel (no GPU) that merges a staged LoRA into the base model, converts it to
          GGUF with llama.cpp, quantizes to Q4_K_M and runs it on a few dev items
          (kaggle_export_template.KERNEL_TEMPLATE); fetch_export downloads only the small outputs
          (run_meta.json, sample_outputs.jsonl, logs) into runs/export/<job>/

Local working files live under runs/kaggle/ (git-ignored): stage/, kernels/, out/, jobs.json.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rihai.eval.prompts import ARMS
from rihai.export.kaggle_export_template import KERNEL_TEMPLATE as EXPORT_TEMPLATE
from rihai.export.kaggle_template import KERNEL_TEMPLATE

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_SLUG = "rihai-eval-inputs"
CODE_ZIP = "rihai_code.zip"
ACCELERATOR = "NvidiaTeslaT4"
LLAMA_CPP_TAG = "b12774"  # llama.cpp release with Qwen3_5 conversion support (2026-11-26)
EXPORT_QUANTS = ("Q4_K_M", "Q8_0")
SMALL_OUTPUT_PATTERN = r"^(?!.*\.(gguf|safetensors)$)"  # everything except the big model files
DEFAULT_BATCH = {"zero_shot": 16, "few_shot": 8, "rule_in_prompt": 4}
ARM_ALIASES = {"five_shot": "few_shot", "5_shot": "few_shot", "5shot": "few_shot"}
TERMINAL = {"complete", "error", "cancel_acknowledged"}
# files an adapter needs at inference time (the tokenizer comes from the base model)
ADAPTER_KEEP = ("adapter_config.json", "adapter_model.safetensors", "chat_template.jinja")


class KaggleRunnerError(RuntimeError):
    pass


# --------------------------------------------------------------------------- credentials / api


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        values[key.strip()] = val.strip().strip("'\"")
    return values


def load_credentials(env_path: Path | None = None) -> str:
    """Set KAGGLE_USERNAME and KAGGLE_API_TOKEN (new KGAT_ token) from the environment or .env.

    Real environment variables win over .env. Returns the username (never the key).
    """
    env = parse_env_file(env_path or REPO_ROOT / ".env")
    user = os.environ.get("KAGGLE_USERNAME") or env.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY") or env.get("KAGGLE_KEY")
    if not user or not key:
        raise KaggleRunnerError("KAGGLE_USERNAME and KAGGLE_KEY must be set (env or .env)")
    os.environ["KAGGLE_USERNAME"] = user
    if key.startswith("KGAT_"):
        os.environ.setdefault("KAGGLE_API_TOKEN", key)
    else:
        os.environ["KAGGLE_KEY"] = key
    return user


def make_api() -> Any:
    """Authenticated official KaggleApi (imported lazily so tests need no kaggle auth)."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


# --------------------------------------------------------------------------- helpers


def slugify(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def model_label(model_id: str) -> str:
    """'Qwen/Qwen3.5-2B' -> 'qwen3.5-2b' (a directory name)."""
    return model_id.split("/")[-1].lower()


def variant_label(model_id: str, variant: str) -> str:
    base = model_label(model_id)
    return base if variant == "base" else f"{base}__{variant}"


def canonical_arm(arm: str) -> str:
    arm = ARM_ALIASES.get(arm, arm)
    if arm not in ARMS:
        raise KaggleRunnerError(f"unknown arm {arm!r}; choose from {ARMS} (five_shot = few_shot)")
    return arm


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- staging


def build_code_zip(dest: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Zip the rihai package (code and its data files, no caches) plus configs/eval."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[Path, str]] = []
    for src in sorted((repo_root / "rihai").rglob("*")):
        if src.is_dir() or "__pycache__" in src.parts or src.suffix == ".pyc":
            continue
        entries.append((src, src.relative_to(repo_root).as_posix()))
    for src in sorted((repo_root / "configs" / "eval").glob("*")):
        if src.is_file():
            entries.append((src, src.relative_to(repo_root).as_posix()))
    if not any(name == "rihai/eval/prompts/__init__.py" for _, name in entries):
        raise KaggleRunnerError(f"rihai package not found under {repo_root}")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, name in entries:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))  # deterministic
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, src.read_bytes())
    return dest


def _find_tar() -> list[str]:
    for exe in (shutil.which("bsdtar"), r"C:\Windows\System32\tar.exe", shutil.which("tar")):
        if exe and Path(exe).exists():
            return [exe]
    raise KaggleRunnerError("no tar executable found to unpack the adapter")


def _extract_archive(src: Path, dest: Path) -> None:
    """Unpack gzip or zstd tarballs (AutoScientist's .tgz may be zstd inside) into dest."""
    with src.open("rb") as handle:
        magic = handle.read(4)
    if magic[:2] == b"\x1f\x8b":
        with tarfile.open(src, "r:gz") as tf:
            tf.extractall(dest, filter="data")
        return
    result = subprocess.run(
        [*_find_tar(), "-xf", str(src), "-C", str(dest)], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise KaggleRunnerError(f"could not unpack {src}: {result.stderr.strip()[-300:]}")


def prepare_adapter(src: Path, dest: Path) -> Path:
    """Repack an adapter archive as a plain gzip tarball with only the inference files."""
    if not src.exists():
        raise KaggleRunnerError(f"adapter archive not found: {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if src.is_dir():
            shutil.copytree(src, tmp_dir / "a")
            root = tmp_dir / "a"
        else:
            (tmp_dir / "a").mkdir()
            _extract_archive(src, tmp_dir / "a")
            root = tmp_dir / "a"
        cfgs = list(root.rglob("adapter_config.json"))
        if not cfgs:
            raise KaggleRunnerError(f"no adapter_config.json inside {src}")
        adapter_dir = cfgs[0].parent
        if not (adapter_dir / "adapter_model.safetensors").exists():
            raise KaggleRunnerError(f"no adapter_model.safetensors inside {src}")
        with dest.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                for name in ADAPTER_KEEP:
                    if (adapter_dir / name).exists():
                        tf.add(adapter_dir / name, arcname=name)
    return dest


def sanitize_adapter_name(name: str) -> str:
    clean = slugify(name)
    if not clean or clean == "base":
        raise KaggleRunnerError(f"bad adapter name {name!r} (use letters/digits, not 'base')")
    return clean


class KaggleRunner:
    """Operations against Kaggle through an injected `api` (the official KaggleApi)."""

    def __init__(
        self,
        api: Any,
        user: str,
        root: Path = REPO_ROOT,
        work_dir: Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api = api
        self.user = user
        self.root = Path(root)
        self.work = Path(work_dir) if work_dir else self.root / "runs" / "kaggle"
        self.sleep = sleep

    # ------------------------------------------------------------------ paths and records
    @property
    def dataset_ref(self) -> str:
        return f"{self.user}/{DATASET_SLUG}"

    @property
    def stage_dir(self) -> Path:
        return self.work / "stage"

    @property
    def jobs_path(self) -> Path:
        return self.work / "jobs.json"

    def jobs(self) -> dict[str, Any]:
        if self.jobs_path.exists():
            return json.loads(self.jobs_path.read_text(encoding="utf-8"))
        return {}

    def _save_job(self, name: str, record: dict[str, Any]) -> None:
        jobs = self.jobs()
        jobs[name] = record
        self.jobs_path.parent.mkdir(parents=True, exist_ok=True)
        self.jobs_path.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ stage
    def stage(
        self,
        splits: list[str],
        adapters: dict[str, Path] | None = None,
        upload: bool = True,
        bench_dir: Path | None = None,
        wait_seconds: float = 600.0,
    ) -> dict[str, Any]:
        """Build the private input dataset folder, then create it or push a new version."""
        stage = self.stage_dir
        stage.mkdir(parents=True, exist_ok=True)
        if bench_dir is None:
            bench_dir = self.root / "bench_frozen"
        elif not Path(bench_dir).is_absolute():
            bench_dir = self.root / bench_dir
        build_code_zip(stage / CODE_ZIP, self.root)
        for split in splits:
            src = bench_dir / f"{split}.jsonl"
            if not src.exists():
                raise KaggleRunnerError(f"bench split not found: {src}")
            shutil.copyfile(src, stage / f"bench_{split}.jsonl")
        for name, path in (adapters or {}).items():
            prepare_adapter(Path(path), stage / f"adapter_{sanitize_adapter_name(name)}.tar.gz")
        files = {
            p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
            for p in sorted(stage.iterdir())
            if p.is_file() and p.name != "dataset-metadata.json"
        }
        (stage / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": "rihai eval inputs",
                    "id": self.dataset_ref,
                    "licenses": [{"name": "other"}],
                    "isPrivate": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        info: dict[str, Any] = {"dataset": self.dataset_ref, "files": files, "action": "none"}
        if not upload:
            return info
        if self._dataset_exists():
            self.api.dataset_create_version(
                str(stage), version_notes=f"stage {time.strftime('%Y-%m-%d %H:%M:%S')}", quiet=True
            )
            info["action"] = "version"
        else:
            self.api.dataset_create_new(str(stage), public=False, quiet=True)
            info["action"] = "create"
        info["status"] = self._wait_dataset_ready(wait_seconds)
        return info

    def _dataset_exists(self) -> bool:
        try:
            self.api.dataset_status(self.dataset_ref)
        except Exception:  # noqa: BLE001 - the official client raises various HTTP errors
            return False
        return True

    def _wait_dataset_ready(self, wait_seconds: float) -> str:
        deadline = time.time() + wait_seconds
        status = "unknown"
        while True:
            try:
                status = str(self.api.dataset_status(self.dataset_ref)).lower()
            except Exception:  # noqa: BLE001
                status = "pending"
            if status == "ready" or time.time() >= deadline:
                return status
            self.sleep(10)

    # ------------------------------------------------------------------ run
    def render_kernel(self, config: dict[str, Any]) -> str:
        return KERNEL_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, ensure_ascii=True))

    def run(
        self,
        model: str,
        split: str,
        arms: list[str],
        variants: list[str] | None = None,
        name: str | None = None,
        limit: int | None = None,
        dtype: str = "float16",
        batch_size: dict[str, int] | None = None,
        push: bool = True,
    ) -> dict[str, Any]:
        """Push a PRIVATE GPU kernel that evaluates `variants` of `model` on `split`."""
        arms = [canonical_arm(a) for a in arms]
        variants = [v if v == "base" else sanitize_adapter_name(v) for v in (variants or ["base"])]
        if dtype not in ("float16", "float32"):
            raise KaggleRunnerError("dtype must be float16 or float32 (T4 has no bf16)")
        staged = {p.name for p in self.stage_dir.glob("*")}
        if f"bench_{split}.jsonl" not in staged or CODE_ZIP not in staged:
            raise KaggleRunnerError(f"split {split!r} is not staged; run `rihai kaggle stage`")
        for v in variants:
            if v != "base" and f"adapter_{v}.tar.gz" not in staged:
                raise KaggleRunnerError(f"adapter {v!r} is not staged; run `rihai kaggle stage`")
        slug = slugify(f"rihai-eval-{name or f'{model_label(model)}-{split}'}")
        config = {
            "model": model,
            "split": split,
            "arms": arms,
            "variants": variants,
            "labels": {v: variant_label(model, v) for v in variants},
            "limit": limit,
            "dtype": dtype,
            "batch_size": {**DEFAULT_BATCH, **(batch_size or {})},
        }
        folder = self.work / "kernels" / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "script.py").write_text(self.render_kernel(config), encoding="utf-8")
        metadata = {
            "id": f"{self.user}/{slug}",
            "title": slug.replace("-", " "),
            "code_file": "script.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [self.dataset_ref],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), "utf-8")
        record = {
            "kernel": metadata["id"],
            "config": config,
            "folder": str(folder),
            "pushed": None,
        }
        if push:
            self.api.kernels_push(str(folder), acc=ACCELERATOR)
            record["pushed"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save_job(slug, record)
        return {"slug": slug, **record}

    # ------------------------------------------------------------------ export (merge + GGUF)
    def render_export(self, config: dict[str, Any]) -> str:
        return EXPORT_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, ensure_ascii=True))

    def export(
        self,
        adapter: str,
        model: str = "Qwen/Qwen3.5-2B",
        split: str = "dev",
        name: str | None = None,
        n_items: int = 3,
        arm: str = "zero_shot",
        dtype: str = "float16",
        llama_tag: str = LLAMA_CPP_TAG,
        hf_check_tokens: int = 48,
        size_budget_gb: float = 8.0,
        push: bool = True,
    ) -> dict[str, Any]:
        """Push a PRIVATE CPU kernel: merge `adapter` into `model`, convert to GGUF, quantize, run.

        Uses the already staged dataset only (never stages or versions it).
        """
        adapter = sanitize_adapter_name(adapter)
        arm = canonical_arm(arm)
        if dtype not in ("float16", "float32"):
            raise KaggleRunnerError("dtype must be float16 or float32")
        staged = {p.name for p in self.stage_dir.glob("*")}
        if f"bench_{split}.jsonl" not in staged or CODE_ZIP not in staged:
            raise KaggleRunnerError(f"split {split!r} is not staged; run `rihai kaggle stage`")
        if f"adapter_{adapter}.tar.gz" not in staged:
            raise KaggleRunnerError(f"adapter {adapter!r} is not staged; run `rihai kaggle stage`")
        slug = slugify(f"rihai-export-{name or f'{model_label(model)}-{adapter}'}")
        config = {
            "model": model,
            "adapter": adapter,
            "split": split,
            "arm": arm,
            "n_items": n_items,
            "dtype": dtype,
            "llama_tag": llama_tag,
            "quants": list(EXPORT_QUANTS),
            "infer_quants": list(EXPORT_QUANTS),
            "hf_check_tokens": hf_check_tokens,
            "size_budget_gb": size_budget_gb,
        }
        folder = self.work / "kernels" / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "script.py").write_text(self.render_export(config), encoding="utf-8")
        metadata = {
            "id": f"{self.user}/{slug}",
            "title": slug.replace("-", " "),
            "code_file": "script.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_internet": True,
            "dataset_sources": [self.dataset_ref],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), "utf-8")
        record = {
            "kernel": metadata["id"],
            "kind": "export",
            "config": config,
            "folder": str(folder),
            "pushed": None,
        }
        if push:
            self.api.kernels_push(str(folder))  # no accelerator: a plain CPU session
            record["pushed"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save_job(slug, record)
        return {"slug": slug, **record}

    def fetch_export(
        self, name: str, out_root: Path | None = None, include_gguf: bool = False
    ) -> list[Path]:
        """Download the small export outputs (meta, sample outputs, logs) into runs/export/<job>/.

        The GGUF files (and any safetensors) are skipped unless include_gguf is set.
        """
        key, job = self._job(name)
        out_root = Path(out_root) if out_root else self.root / "runs" / "export"
        dest = out_root / key
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        pattern = None if include_gguf else SMALL_OUTPUT_PATTERN
        page_token = None
        while True:
            _files, page_token = self._download_page(job["kernel"], dest, page_token, pattern)
            if not page_token:
                break
        placed = sorted(p for p in dest.rglob("*") if p.is_file())
        if not any(p.name == "run_meta.json" for p in placed):
            raise KaggleRunnerError(f"no run_meta.json in the output of {job['kernel']}")
        return placed

    # ------------------------------------------------------------------ status
    def _job(self, name: str) -> tuple[str, dict[str, Any]]:
        jobs = self.jobs()
        key = name if name in jobs else slugify(f"rihai-eval-{name}")
        if key not in jobs:
            key = slugify(f"rihai-export-{name}")
        if key not in jobs:
            raise KaggleRunnerError(f"unknown job {name!r}; known: {sorted(jobs)}")
        return key, jobs[key]

    def status(self, name: str) -> dict[str, str]:
        key, job = self._job(name)
        resp = self.api.kernels_status(job["kernel"])
        raw = getattr(resp, "status", resp)
        status = str(getattr(raw, "name", raw)).lower().split(".")[-1]
        return {
            "job": key,
            "kernel": job["kernel"],
            "status": status,
            "failure": str(getattr(resp, "failure_message", "") or ""),
        }

    def wait(
        self,
        name: str,
        interval: float = 60.0,
        timeout: float = 4 * 3600,
        on_poll: Callable[[dict[str, str]], None] | None = None,
    ) -> dict[str, str]:
        """Poll until the session is complete, errored or cancelled (or the timeout passes)."""
        deadline = time.time() + timeout
        while True:
            st = self.status(name)
            if on_poll:
                on_poll(st)
            if st["status"] in TERMINAL or time.time() >= deadline:
                return st
            self.sleep(interval)

    def log(self, name: str) -> str:
        _key, job = self._job(name)
        return str(self.api.kernels_logs(job["kernel"]) or "")

    # ------------------------------------------------------------------ fetch
    def fetch(self, name: str, out_root: Path | None = None) -> list[Path]:
        """Download kernel output and place predictions under runs/eval/<label>/<arm>/<split>/."""
        key, job = self._job(name)
        out_root = Path(out_root) if out_root else self.root / "runs" / "eval"
        dl = self.work / "out" / key
        if dl.exists():
            shutil.rmtree(dl)
        dl.mkdir(parents=True)
        page_token = None
        while True:
            _files, page_token = self._download_page(job["kernel"], dl, page_token)
            if not page_token:
                break
        placed: list[Path] = []
        base = dl / "out" if (dl / "out").is_dir() else dl
        cfg = job.get("config") or {}
        split = cfg.get("split")
        expected = {
            (cfg.get("labels", {}).get(v, v), arm)
            for v in cfg.get("variants", [])
            for arm in cfg.get("arms", [])
        }
        for label, arm in expected:  # never let an older run's file pass as this run's result
            (out_root / label / arm / str(split) / "predictions.jsonl").unlink(missing_ok=True)
        for pred in sorted(base.glob("*/*/*/predictions.jsonl")):
            label, arm, split = pred.parts[-4], pred.parts[-3], pred.parts[-2]
            target = out_root / label / arm / split / "predictions.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pred, target)
            placed.append(target)
        meta = base / "run_meta.json"
        if meta.exists():
            shutil.copyfile(meta, self.work / "out" / f"{key}_run_meta.json")
        if not placed:
            raise KaggleRunnerError(f"no predictions in the output of {job['kernel']}")
        got = {(p.parts[-4], p.parts[-3]) for p in placed}
        missing = sorted(expected - got)
        error = json.loads(meta.read_text(encoding="utf-8")).get("error") if meta.exists() else None
        if missing or error:
            raise KaggleRunnerError(
                f"{job['kernel']} is incomplete: missing {missing}; kernel error: {error!r}. "
                f"Fetched (usable) files: {[str(p) for p in placed]}"
            )
        return placed

    def _download_page(
        self, kernel: str, dest: Path, token: str | None, file_pattern: str | None = None
    ) -> tuple[list, str | None]:
        kwargs: dict[str, Any] = {"file_pattern": file_pattern} if file_pattern else {}
        result = self.api.kernels_output(
            kernel, path=str(dest), force=True, quiet=True, page_token=token, **kwargs
        )
        files, next_token = result if isinstance(result, tuple) else (result, None)
        return list(files or []), (next_token or None)

    def run_meta(self, name: str) -> dict[str, Any] | None:
        key, _job = self._job(name)
        path = self.work / "out" / f"{key}_run_meta.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
