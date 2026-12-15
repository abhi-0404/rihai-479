"""Run notebooks/kaggle_rihai479_verify.ipynb locally against runs/public_export.

Executes the notebook's code cells in order in one namespace (no Jupyter needed), with the repo
and the dataset taken from local folders instead of GitHub and Kaggle.

Run: uv run --offline python scripts/run_kaggle_verify_local.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_rihai479_verify.ipynb"


def main() -> int:
    os.environ.setdefault("RIHAI_REPO", str(ROOT / "runs" / "public_export"))
    os.environ.setdefault("RIHAI_DATASET", str(ROOT / "runs" / "kaggle_dataset"))
    os.environ.setdefault("RIHAI_WORK", tempfile.mkdtemp(prefix="rihai_verify_"))
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace: dict = {"__name__": "__main__"}
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        print(f"--- code cell {index} ---", flush=True)
        exec(compile(source, f"<cell {index}>", "exec"), namespace)
    print("local run finished: every assert passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
