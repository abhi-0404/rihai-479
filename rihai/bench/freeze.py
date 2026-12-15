"""Freeze RihaiBench-479: write bench_frozen/<slice>.jsonl and bench_frozen/manifest.json.

`freeze()` builds every synthetic slice (build.py, counterfactual.py), runs the dedup guard against
the training texts (zero exact and zero 13-gram overlap, else it raises and writes nothing), writes
one JSONL file per slice and a manifest with SHA-256 per file and per split, row counts, the
generator seeds, a UTC timestamp, the rule-engine config hash and the overlap statistics.

The manifest field `status` is "draft" until the official freeze (Nov 30, after the lawyer review).
A manifest whose status is "final" is never overwritten.

Real-judgment slice hook: the real-judgment items (hand-extracted from public court orders) are
added LATER, as a separate hashed add-on, with `add_slice()`. It writes <name>.jsonl, appends an
entry marked `"addon": true` to the manifest and leaves every existing hash untouched (add-ons are
not part of the split and root hashes). Nothing here builds that slice.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rihai.bench import build as bench_build
from rihai.bench.counterfactual import N_BASE, N_VARIANTS, make_counterfactual
from rihai.bench.verify_hash import (
    DEFAULT_FROZEN_DIR,
    MANIFEST_NAME,
    BenchIntegrityError,
    read_manifest,
    root_hash,
    sha256_file,
    split_hash,
    verify,
)
from rihai.gen.distractors import DEFAULT_DISTRACTOR_RATE
from rihai.rules.config import DEFAULT_CONFIG_PATH, load_config
from rihai.verify.dedup import compare, read_texts

DEFAULT_TRAIN_PATH = Path("data/gen/train.jsonl")
NGRAM = 13
STATUS_DRAFT = "draft"

SLICE_DESCRIPTIONS = {
    "core": "700 closed-book items over en / hi / hi-Latn, training-default class mix",
    "trackb": "200 open-book items on Track B sections, maximum sentence stated in the note",
    "marathi": "200 zero-shot Marathi items (draft templates, needs native review)",
    "dev": "300 development items (en / hi / hi-Latn), different seed; test is touched once",
    "counterfactual": f"{N_BASE} core items x {N_VARIANTS} name-swap variants, linked by group_id",
}
NEEDS_NATIVE_REVIEW = {"marathi"}


class BenchLeakError(Exception):
    """A bench item duplicates or overlaps a training text."""


# --------------------------------------------------------------------------- helpers


def rule_engine_info() -> dict[str, Any]:
    """Config the gold labels were computed with, plus hashes of the sources they depend on."""
    config = load_config().model_dump(mode="json")
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    root = Path(__file__).resolve().parents[1]
    sources = {
        "rules/config_479.yaml": DEFAULT_CONFIG_PATH,
        "rules/bnss479.py": root / "rules" / "bnss479.py",
        "tables/offences_bns.csv": root / "tables" / "offences_bns.csv",
        "tables/offences_ipc.csv": root / "tables" / "offences_ipc.csv",
        "tables/trackb_sections.csv": root / "tables" / "trackb_sections.csv",
        "tables/ipc_bns_map.csv": root / "tables" / "ipc_bns_map.csv",
    }
    return {
        "config": config,
        "config_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "source_sha256": {k: _normalised_sha256(p) for k, p in sources.items()},
    }


def _normalised_sha256(path: Path) -> str:
    """SHA-256 of a text file with line endings normalised, so it is the same on every checkout."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def dedup_guard(
    slices: dict[str, list[dict[str, Any]]], train_path: Path | str = DEFAULT_TRAIN_PATH
) -> dict[str, Any]:
    """Exact and 13-gram overlap of every bench text with every training text.

    Raises BenchLeakError unless both are zero for every slice. Returns the statistics.
    """
    train_path = Path(train_path)
    if not train_path.is_file():
        raise FileNotFoundError(
            f"training texts not found at {train_path}: cannot run the dedup guard"
        )
    train_texts = read_texts(train_path, "text")
    stats: dict[str, Any] = {
        "ngram_size": NGRAM,
        "train_file": train_path.name,
        "n_train_texts": len(train_texts),
        "slices": {},
    }
    total_exact = total_ngram = 0
    for name, rows in slices.items():
        report = compare([r["text"] for r in rows], train_texts, n=NGRAM)
        summary = report.summary()
        summary.pop("flagged_a_indices")
        stats["slices"][name] = summary
        total_exact += summary["exact_duplicates"]
        total_ngram += summary["ngram_overlaps"]
    stats["total_exact_duplicates"] = total_exact
    stats["total_ngram_overlaps"] = total_ngram
    if total_exact or total_ngram:
        per_slice = {
            n: (s["exact_duplicates"], s["ngram_overlaps"]) for n, s in stats["slices"].items()
        }
        raise BenchLeakError(
            f"bench overlaps training: {total_exact} exact, {total_ngram} 13-gram {per_slice}"
        )
    return stats


def dev_test_exact_overlap(slices: dict[str, list[dict[str, Any]]]) -> int:
    """Texts of the dev slice that also occur (exactly, normalised) in a test slice."""
    test_texts = [r["text"] for n, rows in slices.items() if n != "dev" for r in rows]
    return len(compare([r["text"] for r in slices["dev"]], test_texts, n=NGRAM).exact)


def write_slice(path: Path, rows: list[dict[str, Any]]) -> str:
    """Write rows as JSONL (UTF-8, LF) and return the SHA-256 of the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sha256_file(path)


def _write_manifest(frozen_dir: Path, manifest: dict[str, Any]) -> None:
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (frozen_dir / MANIFEST_NAME).write_text(text, encoding="utf-8", newline="\n")


def _file_entry(name: str, rows: list[dict[str, Any]], sha: str, *, addon: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "path": f"{name}.jsonl",
        "sha256": sha,
        "rows": len(rows),
        "split": bench_build.SLICE_SPLIT.get(name, "test"),
        "addon": addon,
        "description": SLICE_DESCRIPTIONS.get(name, ""),
    }
    if name in NEEDS_NATIVE_REVIEW:
        entry["needs_native_review"] = True
    return entry


# --------------------------------------------------------------------------- freeze


def build_slices(
    seed: int = bench_build.DEFAULT_SEED, distractor_rate: float = DEFAULT_DISTRACTOR_RATE
) -> dict[str, list[dict[str, Any]]]:
    """core, trackb, marathi, dev, counterfactual (not written)."""
    slices = bench_build.build_all(seed, distractor_rate=distractor_rate)
    slices["counterfactual"] = make_counterfactual(slices["core"], seed)
    return slices


def freeze(
    frozen_dir: Path | str = DEFAULT_FROZEN_DIR,
    seed: int = bench_build.DEFAULT_SEED,
    train_path: Path | str = DEFAULT_TRAIN_PATH,
    *,
    status: str = STATUS_DRAFT,
    generated_at: str | None = None,
    distractor_rate: float = DEFAULT_DISTRACTOR_RATE,
) -> dict[str, Any]:
    """Build, dedup-check and write the benchmark. Returns the manifest."""
    frozen_dir = Path(frozen_dir)
    existing = frozen_dir / MANIFEST_NAME
    if existing.is_file() and read_manifest(frozen_dir).get("status") == "final":
        raise BenchIntegrityError(f"{existing} is final: refusing to overwrite a frozen benchmark")

    slices = build_slices(seed, distractor_rate)
    overlap = dedup_guard(slices, train_path)
    overlap["dev_vs_test_exact_duplicates"] = dev_test_exact_overlap(slices)
    if overlap["dev_vs_test_exact_duplicates"]:
        raise BenchLeakError("dev slice shares exact texts with a test slice")

    # Remove stale slice files of an earlier draft so the folder matches the manifest exactly.
    frozen_dir.mkdir(parents=True, exist_ok=True)
    for stale in frozen_dir.glob("*.jsonl"):
        stale.unlink()

    files: dict[str, dict[str, Any]] = {}
    for name, rows in slices.items():
        sha = write_slice(frozen_dir / f"{name}.jsonl", rows)
        files[name] = _file_entry(name, rows, sha, addon=False)

    splits: dict[str, Any] = {}
    for split in sorted({f["split"] for f in files.values()}):
        members = sorted(n for n, f in files.items() if f["split"] == split)
        splits[split] = {
            "sha256": split_hash(files, split),
            "rows": sum(files[n]["rows"] for n in members),
            "slices": members,
        }

    manifest: dict[str, Any] = {
        "benchmark": "RihaiBench-479",
        "schema_version": bench_build.SCHEMA_VERSION,
        "status": status,
        "generated_at": generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "generator": {
            "seed": seed,
            "slice_seeds": {n: bench_build.slice_seed(seed, n) for n in bench_build.SLICES},
            "renderer": "rihai.gen.templates_test",
            "name_pool": "test",
            "distractor_rate": distractor_rate,
            "items_with_distractors": sum(
                bool(r["meta"]["distractors"]) for rows in slices.values() for r in rows
            ),
        },
        "rule_engine": rule_engine_info(),
        "files": files,
        "splits": splits,
        "root_sha256": root_hash({s: v["sha256"] for s, v in splits.items()}),
        "overlap": overlap,
        "addons": [],
        "notes": [
            "status is 'draft' until the official freeze after the lawyer review",
            "marathi templates are drafts and need a native-speaker review before the final freeze",
            "the real-judgment slice is added later as a separate hashed add-on (add_slice)",
        ],
    }
    _write_manifest(frozen_dir, manifest)
    verify(frozen_dir)  # the folder we just wrote must pass its own check
    return manifest


def add_slice(
    name: str,
    rows: list[dict[str, Any]],
    *,
    frozen_dir: Path | str = DEFAULT_FROZEN_DIR,
    split: str = "test",
    description: str = "",
) -> dict[str, Any]:
    """Hook for the real-judgment slice: write <name>.jsonl and add a hashed add-on entry.

    The existing benchmark must verify first; its split and root hashes are not changed. Rows
    should follow the item schema of build.py (id, split, slice, lang, style, text, prompt, gold,
    record, verdict, meta). An existing slice name is never replaced.
    """
    frozen_dir = Path(frozen_dir)
    verify(frozen_dir)
    manifest = read_manifest(frozen_dir)
    if name in manifest["files"]:
        raise ValueError(f"slice {name!r} already exists")
    if not rows:
        raise ValueError("an add-on slice needs at least one row")
    sha = write_slice(frozen_dir / f"{name}.jsonl", rows)
    entry = _file_entry(name, rows, sha, addon=True)
    entry["split"] = split
    entry["description"] = description
    manifest["files"][name] = entry
    manifest["addons"].append(
        {"slice": name, "added_at": datetime.now(UTC).isoformat(timespec="seconds")}
    )
    _write_manifest(frozen_dir, manifest)
    verify(frozen_dir)
    return manifest
