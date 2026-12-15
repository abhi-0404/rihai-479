"""Score the base model and the three final-model runs on the 8 real court orders, two ways.

strict        the benchmark reading: an output that is not valid JSON facts counts as unusable.
product path  what the demo does: a charge under a law outside BNS and IPC (for example the state
              law "UP") is set aside and flagged, the rest goes to the rule engine, and the rule in
              rihai.rules.bnss479.apply_other_law_charges adjusts the decision.

Reads runs/tmp_bench/real.jsonl and runs/eval/<model>/zero_shot/real/predictions.jsonl. Prints the
table and writes docs/assets/real_orders.md.

Run: uv run --offline python scripts/score_real_orders.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rihai.eval.parse import parse_model_output, parse_model_output_lenient  # noqa: E402
from rihai.eval.pipeline import default_engine, run_pipeline  # noqa: E402
from rihai.eval.score import gold_from_row, read_jsonl  # noqa: E402
from rihai.rules import bnss479 as rules  # noqa: E402

BENCH = ROOT / "runs" / "tmp_bench" / "real.jsonl"
EVAL = ROOT / "runs" / "eval"
OUT = ROOT / "docs" / "assets" / "real_orders.md"
MODELS = (
    ("qwen3.5-4b", "Base model, no training"),
    ("qwen3.5-4b__v2inv", "Final model, run 1"),
    ("qwen3.5-4b__v2inv-r2", "Final model, run 2"),
    ("qwen3.5-4b__v2inv-r3", "Final model, run 3"),
)
UNUSABLE = "unusable output"

SHORT_REASON = {
    rules.R0B_LOOKUP: "maximum taken from the offence table",
    rules.R0_OUT_OF_SCOPE: "pre-July-2024 case, not decided",
    rules.R2_LIFE: "a life or death offence",
    rules.R2B_LIFE_ALTERNATIVE: "life term has a fixed-term option, lawyer should review",
    rules.R3_MULTIPLE_CASES: "other cases pending",
    rules.R3B_MULTIPLE_OFFENCES: "more than one offence",
    rules.R1_MISSING: "facts missing",
    rules.R_OTHER_LAW: "a charge under a law outside BNS and IPC, lawyer should check it",
    rules.R4_GOVERNING_MAX: "longest maximum governs",
    rules.R4_GOVERNING_MIN: "shortest maximum governs",
    rules.R5_ONE_HALF: "one half rule",
    rules.R6_ONE_THIRD: "one third rule (first-time offender)",
    rules.R6B_ASSUME_NOT_FIRST: "prior conviction assumed",
    rules.R6C_ASSUME_FIRST: "first-time offender assumed",
    rules.R7_ELIGIBLE_NOW: "time in custody reached",
    rules.R8_ELIGIBLE_ON_DATE: "time in custody reached on a date",
}


def decide_strict(raw: str | None) -> str:
    out, _error = parse_model_output(raw)
    pipe = run_pipeline(out)
    return str(pipe.verdict.status) if pipe.verdict is not None else UNUSABLE


def decide_product(raw: str | None) -> tuple[str, list[str]]:
    """(decision, rule ids) on the product path: lenient parse, engine, other-law rule."""
    out, _error, set_aside = parse_model_output_lenient(raw)
    pipe = run_pipeline(out, default_engine())
    if pipe.verdict is None:
        return UNUSABLE, []
    verdict = rules.apply_other_law_charges(pipe.verdict, set_aside)
    return str(verdict.status), list(verdict.reasons)


def score_model(model: str, bench: list[dict]) -> list[dict]:
    preds = {
        p["id"]: p.get("raw")
        for p in read_jsonl(EVAL / model / "zero_shot" / "real" / "predictions.jsonl")
    }
    rows = []
    for row in bench:
        raw = preds.get(row["id"])
        gold = str(gold_from_row(row).status)
        strict = decide_strict(raw)
        product, reasons = decide_product(raw)
        rows.append(
            {
                "id": row["id"],
                "gold": gold,
                "strict": strict,
                "product": product,
                "reasons": reasons,
                "strict_ok": strict == gold,
                "product_ok": product == gold,
            }
        )
    return rows


def short_id(item_id: str) -> str:
    return item_id.removeprefix("real-")


def render(results: dict[str, list[dict]]) -> str:
    lines = [
        "# The 8 real court orders: strict reading against the product path",
        "",
        "Eight real High Court bail orders, read once by each model. The right answer is the "
        "rule engine applied to facts checked by hand from the order (see docs/REAL_SLICE.md); "
        "it is not the court's decision, and the court granted bail in 6 of the 8. Same model "
        "outputs both times, only the reading differs:",
        "",
        "- **Strict**: if the model writes even one charge under a law that is not BNS or IPC "
        "(for example a state law written as `UP`), the whole answer counts as unusable. This is "
        "the reading used for every published benchmark score.",
        "- **Product path**: that one charge is set aside and flagged for a lawyer, and the rest "
        "goes to the rule engine. A life or death charge still excludes the person. When nothing "
        "else decides the case, the answer becomes not enough information, because the set aside "
        "charge could carry a longer term.",
        "",
        "**Read this with care.** The product path was designed after we saw these 8 orders "
        "fail, so 8 of 8 is not a test result: it only shows the fix works on the cases that "
        "prompted it. With 8 orders from 2 courts, 4 of them sharing one pattern, this is an "
        "audit, not a score.",
        "",
        "Regenerate with `uv run --offline python scripts/score_real_orders.py`.",
        "",
    ]
    for model, label in MODELS:
        rows = results[model]
        strict_n = sum(r["strict_ok"] for r in rows)
        product_n = sum(r["product_ok"] for r in rows)
        lines += [
            f"## {label} (`{model}`)",
            "",
            f"Right answers: strict {strict_n}/{len(rows)}, product path {product_n}/{len(rows)}.",
            "",
            "| Order | Right answer | Strict | Product path | Why (product path) |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            why = ", ".join(SHORT_REASON.get(x, x) for x in r["reasons"]) or "-"
            lines.append(
                f"| {short_id(r['id'])} | {r['gold']} | {r['strict']} | {r['product']} | {why} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    bench = read_jsonl(BENCH)
    results = {model: score_model(model, bench) for model, _label in MODELS}
    for model, label in MODELS:
        rows = results[model]
        print(f"\n== {label} ({model})")
        for r in rows:
            print(
                f"{short_id(r['id'])}\tgold={r['gold']}\tstrict={r['strict']}"
                f"\tproduct={r['product']}\t{','.join(r['reasons'])}"
            )
        print(
            f"right: strict {sum(r['strict_ok'] for r in rows)}/{len(rows)}, "
            f"product path {sum(r['product_ok'] for r in rows)}/{len(rows)}"
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(results), encoding="utf-8", newline="\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
