"""Integrity check for the frozen benchmark: run at the start of every evaluation.

`verify()` recomputes the SHA-256 of every file listed in bench_frozen/manifest.json, the per-split
hashes and the root hash, checks row counts, and raises BenchIntegrityError listing every problem
(a changed byte, a missing file, an unlisted .jsonl file, a wrong count). The CLI exits non-zero on
any mismatch:

    python -m rihai.bench.verify_hash [bench_frozen]
    rihai bench verify [--frozen-dir bench_frozen]

Hash definitions (so an outside party can recompute them):
  file hash   SHA-256 of the file bytes
  split hash  SHA-256 over the lines "<slice>:<file sha256>\\n" of that split's non-add-on slices,
              sorted by slice name
  root hash   SHA-256 over the lines "<split>:<split sha256>\\n", sorted by split name
Add-on slices (see freeze.add_slice) are hashed on their own and are not part of split or root
hashes, so adding one never changes the hashes of the original benchmark.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_FROZEN_DIR = Path("bench_frozen")
MANIFEST_NAME = "manifest.json"


class BenchIntegrityError(Exception):
    """The frozen benchmark differs from its manifest."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_rows(path: Path) -> int:
    with Path(path).open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def split_hash(files: dict[str, dict[str, Any]], split: str) -> str:
    """Hash of a split from the file entries of its non-add-on slices."""
    names = sorted(n for n, f in files.items() if f["split"] == split and not f.get("addon"))
    text = "".join(f"{n}:{files[n]['sha256']}\n" for n in names)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def root_hash(split_hashes: dict[str, str]) -> str:
    text = "".join(f"{s}:{split_hashes[s]}\n" for s in sorted(split_hashes))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_manifest(frozen_dir: Path | str = DEFAULT_FROZEN_DIR) -> dict[str, Any]:
    path = Path(frozen_dir) / MANIFEST_NAME
    if not path.is_file():
        raise BenchIntegrityError(f"{path} not found: the benchmark is not frozen")
    return json.loads(path.read_text(encoding="utf-8"))


def verify(frozen_dir: Path | str = DEFAULT_FROZEN_DIR) -> dict[str, Any]:
    """Return the manifest if every hash and count matches, else raise BenchIntegrityError."""
    frozen_dir = Path(frozen_dir)
    manifest = read_manifest(frozen_dir)
    problems: list[str] = []
    files: dict[str, dict[str, Any]] = manifest.get("files", {})
    if not files:
        problems.append("manifest lists no files")

    for name, entry in sorted(files.items()):
        path = frozen_dir / entry["path"]
        if not path.is_file():
            problems.append(f"{name}: file {entry['path']} is missing")
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            problems.append(f"{name}: sha256 mismatch (manifest {entry['sha256']}, file {actual})")
        rows = count_rows(path)
        if rows != entry["rows"]:
            problems.append(f"{name}: {rows} rows, manifest says {entry['rows']}")

    listed = {entry["path"] for entry in files.values()}
    for path in sorted(frozen_dir.glob("*.jsonl")):
        if path.name not in listed:
            problems.append(f"{path.name}: file is not listed in the manifest")

    splits = manifest.get("splits", {})
    computed = {s: split_hash(files, s) for s in splits}
    for split, entry in sorted(splits.items()):
        if computed[split] != entry["sha256"]:
            problems.append(f"split {split}: hash does not match the file hashes")
    if root_hash(computed) != manifest.get("root_sha256"):
        problems.append("root_sha256 does not match the split hashes")

    if problems:
        raise BenchIntegrityError("; ".join(problems))
    return manifest


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    frozen_dir = Path(args[0]) if args else DEFAULT_FROZEN_DIR
    try:
        manifest = verify(frozen_dir)
    except BenchIntegrityError as exc:
        print(f"BENCHMARK INTEGRITY FAILED: {exc}", file=sys.stderr)
        return 1
    n_files = len(manifest["files"])
    print(f"OK: {n_files} files match {frozen_dir / MANIFEST_NAME} (status {manifest['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
