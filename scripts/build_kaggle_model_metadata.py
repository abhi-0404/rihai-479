"""Refresh runs/kaggle_model/model/model-metadata.json from the model card (nothing is uploaded).

The Kaggle Model description is the card body of runs/hf_model_release/README.md without its YAML
header. Run it after scripts/build_model_release.py.

Upload (by hand, needs the owner's OK; run inside runs/kaggle_model, Windows needs a relative path):
  cd runs/kaggle_model
  uv run --offline kaggle models update -p model
  uv run --offline kaggle models instances update -p instance
  uv run --offline kaggle models instances update -p gguf_instance

Usage: uv run --offline python scripts/build_kaggle_model_metadata.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "runs" / "hf_model_release" / "README.md"
META = ROOT / "runs" / "kaggle_model" / "model" / "model-metadata.json"
SUBTITLE = "Reads undertrial case notes; a rule engine checks Section 479 BNSS bail eligibility."


def main() -> None:
    body = CARD.read_text(encoding="utf-8").split("\n---\n", 1)[1].lstrip("\n")
    for bad in ("{{", "[[", "to be added", "will be added", "```mermaid"):
        if bad in body:
            raise SystemExit(f"the card still has {bad!r}")
    meta = json.loads(META.read_text(encoding="utf-8"))
    meta.pop("subtitle", None)
    out = {}
    for key, value in meta.items():
        out[key] = body if key == "description" else value
        if key == "title":
            out["subtitle"] = SUBTITLE
    META.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{META}: description {len(body):,} characters")


if __name__ == "__main__":
    main()
