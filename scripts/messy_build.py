"""Step 3 of the messy realistic eval set: check the written notes and build the bench file.

Inputs (data/bench_messy/):
  cases.jsonl            gold cases from scripts/messy_prepare.py
  notes/batch_NN.jsonl   {id, text} from the writer agents
  blind/batch_NN.jsonl   {id, offences:[{code, section}], custody_start, reference_date,
                         first_time_offender, other_pending_cases} from blind extractor agents that
                         saw only the notes (never the gold)

A note is KEPT only if
  1. mechanical: every gold section of the accused appears in the note (digits normalised, spaces
     ignored) and the note does not mention Section 479 / 436A;
  2. blind agreement: the blind extraction equals the gold record on offences (code + section),
     custody_start, reference_date, first_time_offender and other_pending_cases (None = not stated);
  3. no exact or 13-gram overlap with any training note.
Everything dropped is logged in drop_log.jsonl with the reason. Gold always comes from the sampler
and the rule engine, never from an agent.

Output: data/bench_messy/messy.jsonl (bench schema, split "messy") and messy_manifest.json.

Run: uv run --offline python scripts/messy_build.py         (v1: data/bench_messy, split messy)
     uv run --offline python scripts/messy_build.py v2      (data/bench_messy2, split messy2)
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from rihai.gen.prompt import build_prompt, gold_completion
from rihai.schema import CaseRecord, Verdict
from rihai.verify.dedup import compare

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "bench_messy"
NGRAM = 13
TRAIN_FILES = [
    "data/gen/train.jsonl",
    "data/main/train_final_v2.jsonl",
    "data/night/train_v2_mr.jsonl",
    "data/night/train_v4.jsonl",
]
PROMPT_MARK = "\n\nCase note:\n"
DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
FORBIDDEN = re.compile(r"(?<!\d)479(?!\d)|(?<!\d)436\s*-?\s*A", re.IGNORECASE)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text.translate(DEVA_DIGITS)).lower()


def _section_present(section: str, text_norm: str) -> bool:
    """The section with its sub-clauses appears, and is not part of a longer number."""
    sec = _norm(section)
    for m in re.finditer(re.escape(sec), text_norm):
        before = text_norm[m.start() - 1] if m.start() else ""
        after = text_norm[m.end()] if m.end() < len(text_norm) else ""
        subclause = re.match(r"\((\d{1,2}|[a-z])\)", text_norm[m.end():])  # "(2)", "(a)"
        if not before.isdigit() and not after.isdigit() and not subclause:
            return True
    return False


def mechanical_problems(case: dict, text: str) -> list[str]:
    problems = []
    tn = _norm(text)
    for o in case["record"]["offences"]:
        if not _section_present(o["section"], tn):
            problems.append(f"section {o['code']} {o['section']} not in note")
    if FORBIDDEN.search(text.translate(DEVA_DIGITS)):
        problems.append("mentions 479/436A")
    return problems


def _sec_key(code: str, section: str) -> tuple[str, str]:
    return (str(code).upper().strip(), _norm(str(section)))


def blind_problems(case: dict, blind: dict | None) -> list[str]:
    if blind is None:
        return ["no blind extraction"]
    rec = case["record"]
    problems = []
    gold_secs = {_sec_key(o["code"], o["section"]) for o in rec["offences"]}
    got_secs = {
        _sec_key(o.get("code", ""), o.get("section", "")) for o in blind.get("offences") or []
    }
    if gold_secs != got_secs:
        problems.append(f"offences gold {sorted(gold_secs)} blind {sorted(got_secs)}")
    for field in ("custody_start", "reference_date", "first_time_offender", "other_pending_cases"):
        if rec.get(field) != blind.get(field):
            problems.append(f"{field} gold {rec.get(field)!r} blind {blind.get(field)!r}")
    return problems


def _train_notes() -> list[str]:
    out = []
    for rel in TRAIN_FILES:
        for row in read_jsonl(ROOT / rel):
            if row.get("text"):
                out.append(row["text"])
            elif PROMPT_MARK in row.get("prompt", ""):
                out.append(row["prompt"].split(PROMPT_MARK, 1)[1].rsplit("\n\nJSON:", 1)[0])
    return out


def main() -> int:
    global DIR
    variant = (sys.argv[1:] or ["v1"])[0]
    split = {"v1": "messy", "v2": "messy2", "v3": "messy3"}[variant]
    DIR = ROOT / "data" / {"v1": "bench_messy", "v2": "bench_messy2", "v3": "bench_messy3"}[variant]
    cases = {c["id"]: c for c in read_jsonl(DIR / "cases.jsonl")}
    notes = {n["id"]: n["text"] for p in sorted((DIR / "notes").glob("batch_*.jsonl"))
             for n in read_jsonl(p)}
    blinds = {b["id"]: b for p in sorted((DIR / "blind").glob("batch_*.jsonl"))
              for b in read_jsonl(p)}

    kept, drops = [], []
    for cid, case in cases.items():
        text = notes.get(cid)
        if not text:
            drops.append({"id": cid, "stage": "missing", "reasons": ["no note written"]})
            continue
        mech = mechanical_problems(case, text)
        if mech:
            drops.append({"id": cid, "stage": "mechanical", "reasons": mech})
            continue
        blind = blind_problems(case, blinds.get(cid))
        if blind:
            drops.append({"id": cid, "stage": "blind", "reasons": blind})
            continue
        kept.append((case, text))

    report = compare([t for _, t in kept], _train_notes(), n=NGRAM).summary()
    flagged = set(report.pop("flagged_a_indices"))
    rows = []
    for i, (case, text) in enumerate(kept):
        if i in flagged:
            drops.append({"id": case["id"], "stage": "train_overlap", "reasons": ["13-gram"]})
            continue
        record = CaseRecord.model_validate(case["record"])
        verdict = Verdict.model_validate(case["verdict"])
        rows.append({
            "id": case["id"],
            "split": split,
            "slice": split,
            "lang": case["lang"],
            "style": case["persona"].split(":", 1)[0],
            "text": text,
            "prompt": build_prompt(text),
            "gold": gold_completion(record, verdict),
            "record": case["record"],
            "verdict": case["verdict"],
            "meta": {
                "category": case["category"],
                "persona": case["persona"],
                "mess": case["mess"],
                "identity": case["identity"],
                "distractors": case["distractors"],
                "source": "LLM-written note from a sampled gold case, blind-checked",
            },
        })

    out = DIR / f"{split}.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (DIR / "drop_log.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for d in drops:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    manifest = {
        "rows": len(rows),
        "cases": len(cases),
        "dropped": dict(Counter(d["stage"] for d in drops)),
        "lang": dict(Counter(r["lang"] for r in rows)),
        "category": dict(Counter(r["meta"]["category"] for r in rows)),
        "status": dict(Counter(r["verdict"]["status"] for r in rows)),
        "style": dict(Counter(r["style"] for r in rows)),
        "train_overlap": report,
    }
    (DIR / f"{split}_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
