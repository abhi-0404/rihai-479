"""Score the pre-registered real court order test (protocol: docs/REAL_ORDERS_TEST.md).

Per fact field, share of orders where the model's reading equals the gold label, over the orders
where that field has a gold label (fields where the two label passes disagreed are not scored).
The bail decision is not scored.

Reads data/real_orders_test/labels.jsonl and runs/eval/<model>/zero_shot/rot/predictions.jsonl.
Writes runs/eval/real_orders_test_results.json and prints a table.

Run: uv run --offline python scripts/score_real_orders_test.py
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from real_orders_test_norm import IGNORED, NOT_STATED, norm_section, section_set  # noqa: E402

from rihai.eval.parse import parse_model_output, parse_model_output_lenient  # noqa: E402

LABELS = ROOT / "data" / "real_orders_test" / "labels.jsonl"
EVAL = ROOT / "runs" / "eval"
OUT = EVAL / "real_orders_test_results.json"
FIELDS = ("ipc_bns_sections", "custody_start", "first_time_offender", "other_pending_cases")
MODELS = (
    ("qwen3.5-4b", "Untrained Qwen3.5-4B"),
    ("qwen3.5-4b__v2inv", "Final model (run 1)"),
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def model_value(out, field: str):
    if field == "ipc_bns_sections":
        return section_set({"code": str(o.code), "section": o.section} for o in out.offences)
    v = getattr(out, field)
    if v is None:
        return NOT_STATED
    return v.isoformat() if isinstance(v, dt.date) else v


def gold_value(row: dict, field: str):
    v = row[field]
    if field == "ipc_bns_sections" and isinstance(v, list):
        return frozenset(norm_section(x["code"], x["section"]) for x in v) - IGNORED
    return v


def score(model: str, labels: list[dict]) -> dict:
    preds = {
        p["id"]: p.get("raw")
        for p in read_jsonl(EVAL / model / "zero_shot" / "rot" / "predictions.jsonl")
    }
    per_field = {f: {"right": 0, "n": 0} for f in FIELDS}
    strict_valid = readable = 0
    other_law_flagged = 0
    items = []
    for row in labels:
        raw = preds[row["id"]]
        strict, _ = parse_model_output(raw)
        strict_valid += strict is not None
        out, _err, aside = parse_model_output_lenient(raw)
        readable += out is not None
        other_law_flagged += bool(aside)
        item = {"id": row["id"], "readable": out is not None}
        for f in FIELDS:
            gold = gold_value(row, f)
            if gold == "disagreement":
                continue
            got = model_value(out, f) if out is not None else None
            ok = out is not None and got == gold
            per_field[f]["n"] += 1
            per_field[f]["right"] += ok
            item[f] = {"gold": sorted(gold) if isinstance(gold, frozenset) else gold,
                       "model": sorted(got) if isinstance(got, frozenset) else got, "right": ok}
        items.append(item)
    return {"n_orders": len(labels), "strict_valid_json": strict_valid, "readable": readable,
            "other_law_charge_set_aside": other_law_flagged, "per_field": per_field, "items": items}


def main() -> None:
    labels = read_jsonl(LABELS)
    results = {}
    for model, name in MODELS:
        path = EVAL / model / "zero_shot" / "rot" / "predictions.jsonl"
        if not path.exists():
            print(f"missing {path}")
            continue
        results[model] = {"name": name, **score(model, labels)}
    OUT.write_text(json.dumps(results, indent=1, default=list), encoding="utf-8")
    for model, r in results.items():
        print(f"\n{r['name']} ({model}): readable {r['readable']}/{r['n_orders']}, "
              f"strict valid {r['strict_valid_json']}/{r['n_orders']}")
        for f, c in r["per_field"].items():
            print(f"  {f:22s} {c['right']:2d}/{c['n']:2d}")


if __name__ == "__main__":
    main()
