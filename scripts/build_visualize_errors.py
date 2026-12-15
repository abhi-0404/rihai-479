"""One CSV per hard test set for the Visualize session: every note, whether the final model got it
right in each of its three runs, and what went wrong.

    uv run --offline python scripts/build_visualize_errors.py

Writes runs/visualize/final_model_mistakes.csv (messy3 and messy2 together, one row per note).
Load it into Adaption Visualize and ask the questions in docs/VISUALIZE_SESSION.md, part B.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import final_results as fr  # noqa: E402

SPLITS = ["messy3", "messy2"]
OUT = fr.ROOT / "runs" / "visualize" / "final_model_mistakes.csv"
FIELDS = [
    "id", "test_set", "language", "style", "correct_decision", "run1_decision", "runs_wrong",
    "result", "main_mistake", "all_mistakes", "note",
]


def rows_for(split: str) -> list[dict[str, str]]:
    scored = {}
    for run in fr.RUNS:
        cell, reason = fr.score_cell(run, split)
        if cell is None:
            raise SystemExit(f"{run}/{split}: {reason}")
        scored[run] = cell
    bench = {r["id"]: r for r in fr.load_bench(split)}
    per_run = {
        run: {it["id"]: (it, f) for it, f in zip(c.items, c.facts, strict=True)}
        for run, c in scored.items()
    }
    out = []
    for nid, row in bench.items():
        kinds_by_run = [per_run[run][nid][1]["kinds"] for run in fr.RUNS]
        n_wrong = sum(1 for k in kinds_by_run if k)
        primaries = Counter(fr.primary_kind(k) for k in kinds_by_run if k)
        main = ""
        if primaries:
            best = max(primaries.values())
            main = next(k for k in fr.KIND_ORDER if primaries.get(k) == best)
        every = sorted({k for kinds in kinds_by_run for k in kinds}, key=fr.KIND_ORDER.index)
        item1 = per_run[fr.RUNS[0]][nid][0]
        labels = {0: "right in all 3 runs", 3: "wrong in all 3 runs"}
        result = labels.get(n_wrong, "sometimes wrong")
        out.append({
            "id": nid,
            "test_set": split,
            "language": row.get("lang", ""),
            "style": row.get("style", ""),
            "correct_decision": item1["gold_status"],
            "run1_decision": item1["p_status"] or "no usable decision",
            "runs_wrong": str(n_wrong),
            "result": result,
            "main_mistake": fr.KIND_WORDS.get(main, ""),
            "all_mistakes": "; ".join(fr.KIND_WORDS[k] for k in every),
            "note": row["text"],
        })
    return out


def main() -> int:
    rows = [r for split in SPLITS for r in rows_for(split)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} notes)")
    print(Counter((r["test_set"], r["result"]) for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
