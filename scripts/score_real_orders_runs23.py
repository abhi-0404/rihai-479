"""Runs 2 and 3 of the final model on real court orders set 1, same labels and scorer.

Added after the pre-registered results (docs/REAL_ORDERS_TEST.md), to show run-to-run spread.
The pre-registered results file is not touched: this writes runs/eval/real_orders_test_runs23.json.

Run: uv run --offline python scripts/score_real_orders_runs23.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import score_real_orders_test as s  # noqa: E402

OUT = s.EVAL / "real_orders_test_runs23.json"
MODELS = (
    ("qwen3.5-4b", "Untrained Qwen3.5-4B"),
    ("qwen3.5-4b__v2inv", "Final model (run 1)"),
    ("qwen3.5-4b__v2inv-r2", "Final model (run 2)"),
    ("qwen3.5-4b__v2inv-r3", "Final model (run 3)"),
)


def main() -> None:
    labels = s.read_jsonl(s.LABELS)
    results = {}
    for model, name in MODELS:
        path = s.EVAL / model / "zero_shot" / "rot" / "predictions.jsonl"
        if not path.exists():
            print(f"missing {path}")
            continue
        r = s.score(model, labels)
        right = sum(c["right"] for c in r["per_field"].values())
        n = sum(c["n"] for c in r["per_field"].values())
        results[model] = {"name": name, "right": right, "n": n, **r}
        print(f"{name:24s} {right:3d}/{n}  readable {r['readable']}/{r['n_orders']}  "
              + "  ".join(f"{f} {c['right']}/{c['n']}" for f, c in r["per_field"].items()))
    OUT.write_text(json.dumps(results, indent=1, default=list), encoding="utf-8")


if __name__ == "__main__":
    main()
