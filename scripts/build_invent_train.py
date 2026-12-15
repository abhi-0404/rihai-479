"""Turn audited invented notes (data/week2/inv_main_kept.jsonl, scripts/audit_invent.py) into
training rows: facts from the generator's JSON, max_years / life_or_death from our offence tables,
missing_facts / status / eligible_from from our rule engine. Drops exact duplicates and any note
sharing a 13-word run with an eval bench. Output: data/week2/train_inv.jsonl (+ summary json)."""
from __future__ import annotations

import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rihai.gen.prompt import build_prompt, gold_completion  # noqa: E402
from rihai.rules.bnss479 import Section479Engine  # noqa: E402
from rihai.schema import CaseRecord, Offence  # noqa: E402
from rihai.tables.load import lookup  # noqa: E402
from rihai.verify.dedup import compare  # noqa: E402

DIR = ROOT / "data" / "week2"
BENCHES = ["data/bench_build/dev.jsonl", "data/bench_messy/messy.jsonl",
           "data/bench_messy2/messy2.jsonl", "data/bench_messy3/messy3.jsonl",
           "data/bench_dev/dev_mr.jsonl", "data/bench_dev4/dev4.jsonl"]
BENCHES += [str(p.relative_to(ROOT)) for p in (ROOT / "bench_frozen").glob("*.jsonl")]


def main() -> None:
    rows = [json.loads(l) for l in (DIR / "inv_main_kept.jsonl").read_text(encoding="utf-8").splitlines()]
    engine, out, drop, status = Section479Engine(), [], Counter(), Counter()
    seen = set()
    for r in rows:
        note, f = r["note"], r["facts"]
        if note in seen:
            drop["duplicate"] += 1
            continue
        seen.add(note)
        try:
            offences = []
            for o in f["offences"]:
                off = Offence(code=o["code"].upper(), section=str(o["section"]))
                years, life = lookup(off)
                offences.append(Offence(code=off.code, section=off.section, max_years=years,
                                        life_or_death=life))
            rec = CaseRecord(offences=offences,
                             custody_start=f.get("custody_start"),
                             reference_date=dt.date.fromisoformat(f["reference_date"]),
                             first_time_offender=f.get("first_time_offender"),
                             other_pending_cases=f.get("other_pending_cases"))
            verdict = engine.evaluate(rec)
        except Exception as e:  # invalid record (e.g. custody after the note's date)
            drop[f"invalid:{type(e).__name__}"] += 1
            continue
        status[str(verdict.status)] += 1
        out.append({"id": f"inv-{len(out):05d}", "text": note, "flag_disputed": r["flag_disputed"],
                    "record": rec.model_dump(mode="json"),
                    "prompt": build_prompt(note), "completion": gold_completion(rec, verdict)})
    bench_texts = []
    for b in BENCHES:
        p = ROOT / b
        if p.exists():
            bench_texts += [json.loads(l)["text"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    flagged = compare([r["text"] for r in out], bench_texts).flagged_a
    out = [r for i, r in enumerate(out) if i not in flagged]
    drop["bench_overlap"] = len(flagged)
    (DIR / "train_inv.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    summary = {"rows_in": len(rows), "kept": len(out), "drop": dict(drop), "status": dict(status),
               "flag_disputed": sum(r["flag_disputed"] for r in out)}
    (DIR / "inv_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
