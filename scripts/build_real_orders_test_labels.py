"""Gold labels for the pre-registered real court order test (docs/REAL_ORDERS_TEST.md).

Two independent label passes (data/real_orders_test/passes/labels_A.jsonl and labels_B.jsonl,
written from the same guide, passes/LABEL_GUIDE.md, by two separate readers that did not see each
other's file) are compared field by field. A field is gold only where both passes agree; otherwise
it is "disagreement" and is not scored. Writes labels.jsonl and passes/disagreements.jsonl.

Run: uv run --offline python scripts/build_real_orders_test_labels.py [real_orders_test_2]
(the optional argument picks the folder under data/; default is set 1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from real_orders_test_norm import NOT_STATED, section_set  # noqa: E402

DIR = ROOT / "data" / (sys.argv[1] if len(sys.argv) > 1 else "real_orders_test")
FIELDS = ("ipc_bns_sections", "custody_start", "first_time_offender", "other_pending_cases")
DISAGREE = "disagreement"


def read(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["id"]: r for r in rows}


def comparable(field: str, value):
    if field == "ipc_bns_sections" and value != NOT_STATED:
        return sorted(section_set(value))
    return value


def main() -> None:
    a = read(DIR / "passes" / "labels_A.jsonl")
    b = read(DIR / "passes" / "labels_B.jsonl")
    inputs = (DIR / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
    ids = [json.loads(x)["id"] for x in inputs if x]
    assert set(ids) == set(a) == set(b), "label passes and inputs must cover the same ids"
    labels, disagreements = [], []
    for i in ids:
        row = {"id": i}
        for f in FIELDS:
            va, vb = comparable(f, a[i][f]), comparable(f, b[i][f])
            if va == vb:
                row[f] = [{"code": c, "section": s} for c, s in va] if isinstance(va, list) else va
            else:
                row[f] = DISAGREE
                disagreements.append({"id": i, "field": f, "pass_a": va, "pass_b": vb})
        row["other_act_sections_pass_a"] = a[i]["other_act_sections"]  # reported, never scored
        labels.append(row)
    with open(DIR / "labels.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in labels:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DIR / "passes" / "disagreements.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in disagreements:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(labels)} orders, {len(labels) * len(FIELDS) - len(disagreements)} agreed fields, "
          f"{len(disagreements)} disagreements")


if __name__ == "__main__":
    main()
