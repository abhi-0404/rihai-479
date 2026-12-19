"""Score set 2 of the pre-registered real court order test (docs/REAL_ORDERS_TEST.md, "Set 2").

Uses the set-1 scorer unchanged (scripts/score_real_orders_test.py: same parser, same rules). Only
the paths differ: labels from data/real_orders_test_2/labels.jsonl, predictions from
runs/eval/<model>/zero_shot/rot2/predictions.jsonl. Writes runs/eval/real_orders_test_2_results.json
and also prints the total over set 1 and set 2 together.

Run: uv run --offline python scripts/score_real_orders_test_2.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import score_real_orders_test as s1  # noqa: E402

LABELS = ROOT / "data" / "real_orders_test_2" / "labels.jsonl"
OUT = s1.EVAL / "real_orders_test_2_results.json"
SET1 = s1.EVAL / "real_orders_test_results.json"


def main() -> None:
    labels = s1.read_jsonl(LABELS)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for model, _name in s1.MODELS:
            src = s1.EVAL / model / "zero_shot" / "rot2" / "predictions.jsonl"
            if not src.exists():
                print(f"missing {src}")
                continue
            dst = Path(tmp) / model / "zero_shot" / "rot" / "predictions.jsonl"
            dst.parent.mkdir(parents=True)
            shutil.copyfile(src, dst)
        s1.EVAL = Path(tmp)  # the set-1 scorer reads <EVAL>/<model>/zero_shot/rot/
        for model, name in s1.MODELS:
            if (Path(tmp) / model).exists():
                results[model] = {"name": name, **s1.score(model, labels)}
    OUT.write_text(json.dumps(results, indent=1, default=list), encoding="utf-8")
    set1 = json.loads(SET1.read_text(encoding="utf-8")) if SET1.exists() else {}
    for model, r in results.items():
        print(f"\n{r['name']} ({model}): readable {r['readable']}/{r['n_orders']}, "
              f"strict valid {r['strict_valid_json']}/{r['n_orders']}")
        for f, c in r["per_field"].items():
            line = f"  {f:22s} set 2 {c['right']:2d}/{c['n']:2d}"
            if model in set1:
                c1 = set1[model]["per_field"][f]
                line += f"   both sets {c['right'] + c1['right']:2d}/{c['n'] + c1['n']:2d}"
            print(line)


if __name__ == "__main__":
    main()
