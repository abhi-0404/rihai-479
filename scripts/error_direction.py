"""Which way the mistakes go: error-direction split of the bail decision.

Reads the per-note score files of the untrained 4B and of the three final training runs
(runs/eval/<model>/zero_shot/<set>/.../per_item.jsonl, fields gold_status, p_status, p_correct) and
writes docs/assets/error_direction.md. Standard library only.

    uv run --offline python scripts/error_direction.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "runs" / "eval"
OUT = ROOT / "docs" / "assets" / "error_direction.md"

MODELS = [
    ("Untrained 4B", "qwen3.5-4b"),
    ("Rihai-479 run 1", "qwen3.5-4b__v2inv"),
    ("Rihai-479 run 2", "qwen3.5-4b__v2inv-r2"),
    ("Rihai-479 run 3", "qwen3.5-4b__v2inv-r3"),
]
SETS = ["core", "messy3", "trackb", "marathi"]
SUBDIRS = ["predictions_scores", "scores"]  # older runs used "scores"

NOW = "ELIGIBLE_NOW"
ELIGIBLE = {"ELIGIBLE_NOW", "ELIGIBLE_ON_DATE"}


def per_item_path(model: str, split: str) -> Path | None:
    for sub in SUBDIRS:
        path = EVAL / model / "zero_shot" / split / sub / "per_item.jsonl"
        if path.exists():
            return path
    return None


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def direction_counts(rows: list[dict]) -> dict[str, int]:
    """Counts of each kind of mistake. A wrong note is one whose p_correct is false."""
    wrong = wrong_now = missed_now = excl_eligible = missed_insuff = 0
    for r in rows:
        gold, pred = r.get("gold_status"), r.get("p_status")
        if not r.get("p_correct"):
            wrong += 1
        if pred == NOW and gold != NOW:
            wrong_now += 1
        if gold == NOW and pred != NOW:
            missed_now += 1
            if pred == "INSUFFICIENT_INFO":
                missed_insuff += 1
        if str(gold).startswith("EXCLUDED") and pred in ELIGIBLE:
            excl_eligible += 1
    return {
        "notes": len(rows),
        "wrong": wrong,
        "wrongly_eligible_now": wrong_now,
        "missed_eligible_now": missed_now,
        "excluded_shown_eligible": excl_eligible,
        "missed_by_insufficient_info": missed_insuff,
    }


def counts_for(model: str, split: str) -> dict[str, int] | None:
    path = per_item_path(model, split)
    return direction_counts(load_rows(path)) if path else None


EXPLAIN = (
    "Columns: **Wrong** is the number of notes where the decision differs from the gold "
    "status (right decision, as in the rest of the project). **Wrongly says eligible now** "
    "is a note where the model's status is ELIGIBLE_NOW but the gold status is something "
    "else (a false alarm: a person would be sent for a check who should not be). **Misses "
    "an eligible-now person** is a note where the gold status is ELIGIBLE_NOW and the model"
    " says anything else (a person the law already says can be considered for bail is not "
    "flagged); the last number in brackets is how many of those the model answered with "
    "INSUFFICIENT_INFO. **Excluded person shown as eligible** is a note whose gold status "
    "is an EXCLUDED status and the model says ELIGIBLE_NOW or ELIGIBLE_ON_DATE. All columns"
    " are counts of notes, not percentages."
)


def render() -> str:
    lines = [
        "# Which way the mistakes go",
        "",
        EXPLAIN,
        "",
        "Source: `runs/eval/<model>/zero_shot/<set>/.../per_item.jsonl`, built by "
        "`scripts/error_direction.py`. Frozen test sets and the hardest set (messy3).",
        "",
        "| Set | Model | Notes | Wrong | Wrongly says eligible now | Misses an eligible-now person "
        "(of which INSUFFICIENT_INFO) | Excluded person shown as eligible |",
        "|---|---|---|---|---|---|---|",
    ]
    for split in SETS:
        for label, model in MODELS:
            c = counts_for(model, split)
            if c is None:
                lines.append(f"| {split} | {label} | not run | | | | |")
                continue
            lines.append(
                f"| {split} | {label} | {c['notes']} | {c['wrong']} | "
                f"{c['wrongly_eligible_now']} | "
                f"{c['missed_eligible_now']} ({c['missed_by_insufficient_info']}) | "
                f"{c['excluded_shown_eligible']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render()
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
