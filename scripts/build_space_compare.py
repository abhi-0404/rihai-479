"""Build space/compare_examples.json: the data of the "Compare on test notes" tab of the Space.

For a hand-picked, reproducible set of frozen benchmark notes it stores, side by side:
  * the untrained Qwen3.5-4B (runs/eval/qwen3.5-4b/zero_shot/<set>/predictions.jsonl) and
  * the final model, run 1 (runs/eval/qwen3.5-4b__v2inv/zero_shot/<set>/predictions.jsonl),
each with the facts it extracted and the decision the rule engine makes from those facts. The
decision is computed with rihai.eval.score.score_item, the same code final_results.py uses
(protocol P: facts to rule engine, offence table wins, default grounding), so a "right" badge here
is exactly one of the right decisions counted in runs/eval/final_results.json.

Notes come from the same staged benchmark files final_results.py reads (runs/tmp_bench/<set>.jsonl).
They are synthetic benchmark notes: no real person appears in them.

Selection (deterministic, no random numbers):
  * every note where the final model is wrong (so its mistakes are not hidden),
  * a capped, language-balanced sample of notes where the untrained model is wrong and the final
    model is right (the usual case), and
  * a small language-balanced sample where both are right.
"Disagree" means the two models end with a different decision (status or date).

Run: uv run --offline python scripts/build_space_compare.py
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from rihai.demo.logic import STATUS_TITLE
from rihai.eval.parse import parse_model_output
from rihai.eval.pipeline import default_engine
from rihai.eval.score import gold_from_row, read_jsonl, score_item
from rihai.schema import Status

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "runs" / "tmp_bench"
EVAL_DIR = ROOT / "runs" / "eval"
RESULTS = EVAL_DIR / "final_results.json"
OUT = ROOT / "space" / "compare_examples.json"

UNTRAINED = ("qwen3.5-4b", "zero_shot", "untrained")
FINAL = ("qwen3.5-4b__v2inv", "zero_shot", "v2inv_run1")

SETS = ["core", "messy3", "marathi"]
SET_INFO = {
    "core": "Core: 700 clean test notes (English, Hindi, Roman Hindi).",
    "messy3": "Messy 3: the 114 hardest test notes (long, messy, everyday styles).",
    "marathi": "Marathi: 200 test notes written in Marathi.",
}
LANG_NAMES = {"en": "English", "hi": "Hindi", "hi-Latn": "Roman Hindi", "mr": "Marathi"}
LANG_ORDER = ["hi", "hi-Latn", "en", "mr"]

# Caps per set: (final model wrong is always kept), fixes (untrained wrong, final right), both right.
CAP_FIXES = {"core": 10, "messy3": 8, "marathi": 4}
CAP_BOTH_RIGHT = {"core": 4, "messy3": 6, "marathi": 3}


def _date(value: str | None) -> str | None:
    return None if not value else f"{dt.date.fromisoformat(value):%d %b %Y}"


def facts_of(raw: str | None) -> dict[str, Any] | None:
    """The facts a model read, as plain JSON values (None when the output was unusable)."""
    out, _error = parse_model_output(raw)
    if out is None:
        return None
    offences = []
    for o in out.offences:
        offences.append(
            {
                "code": str(o.code),
                "section": o.section,
                "max_years": o.max_years,
                "life_or_death": o.life_or_death,
            }
        )
    return {
        "offences": offences,
        "custody_start": None if out.custody_start is None else str(out.custody_start),
        "reference_date": None if out.reference_date is None else str(out.reference_date),
        "first_time_offender": out.first_time_offender,
        "other_pending_cases": out.other_pending_cases,
        "missing_facts": [str(m) for m in out.missing_facts],
    }


def gold_facts(row: dict[str, Any]) -> dict[str, Any]:
    gold = gold_from_row(row)
    return facts_of(gold.model_dump_json())  # type: ignore[arg-type]


def model_entry(row: dict[str, Any], raw: str | None, engine) -> dict[str, Any]:
    item = score_item(row, raw, engine)
    status = item["p_status"]
    return {
        "valid": item["valid"],
        "facts": facts_of(raw),
        "status": status,
        "status_title": STATUS_TITLE[Status(status)] if status else "No usable answer",
        "eligible_from": item["p_eligible_from"],
        "eligible_from_text": _date(item["p_eligible_from"]),
        "right": bool(item["p_correct"]),
        "date_ok": bool(item["p_date_ok"]),
    }


def _round_robin(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Up to `cap` rows, taking turns across languages (rows keep their id order inside a language)."""
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        by_lang.setdefault(r["lang"], []).append(r)
    order = [lang for lang in LANG_ORDER if lang in by_lang]
    picked: list[dict[str, Any]] = []
    index = 0
    while len(picked) < cap and any(by_lang[lang] for lang in order):
        lang = order[index % len(order)]
        index += 1
        if by_lang[lang]:
            picked.append(by_lang[lang].pop(0))
    return picked


def disagree(u: dict[str, Any], f: dict[str, Any]) -> bool:
    return (u["status"], u["eligible_from"]) != (f["status"], f["eligible_from"])


def build_set(split: str, engine, bench_dir: Path = BENCH_DIR, eval_dir: Path = EVAL_DIR):
    bench = read_jsonl(bench_dir / f"{split}.jsonl")
    raw = {}
    for key, (folder, decoding, _name) in (("u", UNTRAINED), ("f", FINAL)):
        path = eval_dir / folder / decoding / split / "predictions.jsonl"
        raw[key] = {p["id"]: p.get("raw") for p in read_jsonl(path)}
    entries = []
    for row in bench:
        u = model_entry(row, raw["u"].get(row["id"]), engine)
        f = model_entry(row, raw["f"].get(row["id"]), engine)
        entries.append((row, u, f))

    wrong_final = [e for e in entries if not e[2]["right"]]
    fixes = [e for e in entries if e[2]["right"] and not e[1]["right"]]
    both = [e for e in entries if e[2]["right"] and e[1]["right"]]

    def by_id(group, cap):
        keyed = {e[0]["id"]: e for e in group}
        chosen = _round_robin([e[0] for e in group], cap)
        return [keyed[r["id"]] for r in chosen]

    chosen = (
        wrong_final + by_id(fixes, CAP_FIXES.get(split, 6)) + by_id(both, CAP_BOTH_RIGHT.get(split, 3))
    )
    chosen.sort(key=lambda e: e[0]["id"])
    notes = []
    for row, u, f in chosen:
        notes.append(
            {
                "id": row["id"],
                "set": split,
                "lang": LANG_NAMES[row["lang"]],
                "style": row.get("style"),
                "note": row["text"],
                "key": {
                    "status": row["verdict"]["status"],
                    "status_title": STATUS_TITLE[Status(row["verdict"]["status"])],
                    "eligible_from": row["verdict"]["eligible_from"],
                    "eligible_from_text": _date(row["verdict"]["eligible_from"]),
                    "facts": gold_facts(row),
                },
                "untrained": u,
                "final": f,
                "disagree": disagree(u, f),
            }
        )
    return notes


def totals(results_path: Path = RESULTS) -> dict[str, Any]:
    """Honest totals for each set, straight from runs/eval/final_results.json."""
    cells = json.loads(results_path.read_text(encoding="utf-8"))["cells"]
    out = {}
    for split in SETS:
        u = cells[UNTRAINED[2]][split]
        f = cells[FINAL[2]][split]
        out[split] = {
            "description": SET_INFO[split],
            "n": f["n"],
            "untrained_right": u["right_decision_count"],
            "untrained_pct": round(100 * u["right_decision"], 1),
            "final_right": f["right_decision_count"],
            "final_pct": round(100 * f["right_decision"], 1),
        }
        assert u["n"] == f["n"]
    return out


def build() -> dict[str, Any]:
    engine = default_engine()
    notes: list[dict[str, Any]] = []
    for split in SETS:
        notes.extend(build_set(split, engine))
    return {
        "about": (
            "Synthetic benchmark notes written for this project: no real person appears in "
            "them. Both models read the same note; the same rule engine turns each model's facts "
            "into a decision, which is compared with the answer key."
        ),
        "models": {
            "untrained": "Untrained Qwen3.5-4B",
            "final": "Rihai-479 (final model, run 1)",
        },
        "totals": totals(),
        "sets": SETS,
        "notes": notes,
    }


def main() -> None:
    data = build()
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    n = len(data["notes"])
    d = sum(1 for x in data["notes"] if x["disagree"])
    print(f"wrote {OUT}: {n} notes ({d} where the models disagree), {len(text.encode('utf-8'))} bytes")
    for split in SETS:
        sub = [x for x in data["notes"] if x["set"] == split]
        print(f"  {split}: {len(sub)} notes, {sum(1 for x in sub if x['disagree'])} disagree")


if __name__ == "__main__":
    main()
