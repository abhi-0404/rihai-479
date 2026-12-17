"""Build space_static/py/: the Python files the static (Pyodide) Space loads in the browser.

Copies space/app.py, space/plain_language.py (if present), space/examples.json and space/rihai_rules/
(no __pycache__, no .pyc) into space_static/py/ and writes space_static/py/manifest.json, a sorted
list of every file under py/ (including the hand-written web_bridge.py) so index.html can fetch them.
Also copies space/compare_examples.json and space/compare_fresh.json (data of the "Compare on test notes" tab, built by
scripts/build_space_compare.py) next to index.html: the page fetches it, Python never loads it.

Safe to run again: the copied files are replaced, web_bridge.py is never touched.

Run: uv run --offline python scripts/build_static_space.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "space"
DEST = ROOT / "space_static" / "py"

FILES = ["app.py", "plain_language.py", "examples.json"]
TREES = ["rihai_rules"]
# Plain data files for the page itself (copied next to index.html, not into py/, not in the manifest).
PAGE_FILES = ["compare_examples.json", "compare_fresh.json"]
# Never listed in the manifest (the manifest itself).
SKIP_IN_MANIFEST = {"manifest.json"}


def _ignore(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))}


def build(src: Path = SRC, dest: Path = DEST) -> list[str]:
    """Copy the files and write manifest.json. Returns the manifest (paths relative to dest)."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in PAGE_FILES:
        if (src / name).exists():
            shutil.copyfile(src / name, dest.parent / name)
        else:
            raise FileNotFoundError(src / name)
    for name in FILES:
        source = src / name
        if source.exists():
            shutil.copyfile(source, dest / name)
        elif (dest / name).exists() and name != "plain_language.py":
            raise FileNotFoundError(source)
    for tree in TREES:
        target = dest / tree
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src / tree, target, ignore=_ignore)
    # Drop stale caches from earlier local runs so they never reach the manifest.
    for cache in dest.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    manifest = sorted(
        p.relative_to(dest).as_posix()
        for p in dest.rglob("*")
        if p.is_file() and p.name not in SKIP_IN_MANIFEST and not p.name.endswith((".pyc", ".pyo"))
    )
    (dest / "manifest.json").write_text(
        json.dumps({"files": manifest}, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


if __name__ == "__main__":
    files = build()
    print(f"Wrote {len(files)} files to {DEST} (manifest.json included separately).")
