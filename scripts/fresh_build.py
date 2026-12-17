"""Build the fresh bench from runs/fresh/inv_fresh.jsonl (Adaption invent, Dec 17, after training).
Steps: audit (scripts/audit_invent.py logic) -> labels from OUR rule engine only -> 13-gram overlap
against every other jsonl in the repo (benches, all training files, earlier invented files) ->
runs/tmp_bench/fresh.jsonl (same row format as messy3.jsonl) + runs/fresh/build_summary.json.
Run: uv run --offline python scripts/fresh_build.py
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from audit_invent import judge, parse  # noqa: E402
from rihai.gen.prompt import build_prompt, gold_completion  # noqa: E402
from rihai.rules.bnss479 import Section479Engine  # noqa: E402
from rihai.schema import CaseRecord, Offence  # noqa: E402
from rihai.tables.load import lookup  # noqa: E402
from rihai.verify.dedup import shingles, words  # noqa: E402
from rihai.verify.extract import extract  # noqa: E402
from rihai.verify.roundtrip import dominant_script  # noqa: E402

SRC = ROOT / "runs" / "fresh" / "inv_fresh.jsonl"
OUT = ROOT / "runs" / "tmp_bench" / "fresh.jsonl"
FORBIDDEN = re.compile(r"(?<!\d)479(?!\d)|(?<!\d)436\s*-?\s*A", re.IGNORECASE)
HI_ROMAN = set("hai hain ko ka ki ke ne mein me se par pe nahi nahin tha thi the hua hui gaya gayi "
               "aur bhi toh wo woh uska uski unka abhi baad tak ghar kiya kiye hue rahi raha "
               "wala wali chal chala mila mili lagi lagaya sath saath diya liye".split())
FLAG = {"yes": True, "no": False}
SKIP_DIRS = {".venv", ".git", "node_modules", "__pycache__", "fresh"}


def roman_lang(note: str) -> str:
    toks = re.findall(r"[a-z]+", note.lower())
    share = sum(t in HI_ROMAN for t in toks) / max(1, len(toks))
    return "hi-Latn" if share >= 0.10 else "en"


def lang_of(note: str) -> str:
    return "hi" if dominant_script(note) == "Devanagari" else roman_lang(note)


def overlap_check(notes: list[str]) -> tuple[set[int], Counter]:
    """Stream every jsonl in the repo; flag a fresh note sharing any 13-word run with any string."""
    index: dict[tuple, set[int]] = {}
    sh = [shingles(words(n)) for n in notes]
    for i, s in enumerate(sh):
        for g in s:
            index.setdefault(g, set()).add(i)
    flagged: set[int] = set()
    scanned: Counter = Counter()
    files = [p for p in ROOT.rglob("*.jsonl")
             if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and p.resolve() != OUT.resolve()]
    for p in files:
        scanned["files"] += 1
        with p.open(encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                for v in row.values():
                    if isinstance(v, str) and len(v) > 150:
                        scanned["texts"] += 1
                        for g in shingles(words(v)):
                            hit = index.get(g)
                            if hit:
                                flagged |= hit
    return flagged, scanned


def main() -> None:
    raw = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    engine, drop, rows_in = Section479Engine(), Counter(), []
    seen: set[str] = set()
    for r in raw:
        note = (r.get("enhanced_prompt") or "").strip()
        js = parse(r.get("enhanced_completion"))
        if not note:
            drop["empty_note"] += 1
            continue
        why = judge(note, js)
        disputed = False
        if why and why.startswith("disputed_"):
            disputed, why = True, None
        if why:
            drop[f"audit:{why}"] += 1
            continue
        if note in seen:
            drop["duplicate"] += 1
            continue
        if FORBIDDEN.search(note):
            drop["mentions_479_436A"] += 1
            continue
        ex = extract(note)
        for k, e in (("first_time_offender", ex.first_offence), ("other_pending_cases", ex.other_cases)):
            if js.get(k) is None and e in FLAG:  # generator says "not stated", extractor reads a value
                disputed = True
        seen.add(note)
        rows_in.append((note, js, disputed))
    print("after audit:", len(rows_in), dict(drop))
    built = []
    for note, js, disputed in rows_in:
        try:
            offences = []
            for o in js["offences"]:
                off = Offence(code=o["code"].upper(), section=str(o["section"]))
                years, life = lookup(off)
                offences.append(Offence(code=off.code, section=off.section, max_years=years,
                                        life_or_death=life))
            rec = CaseRecord(offences=offences, custody_start=js.get("custody_start"),
                             reference_date=dt.date.fromisoformat(js["reference_date"]),
                             first_time_offender=js.get("first_time_offender"),
                             other_pending_cases=js.get("other_pending_cases"))
            verdict = engine.evaluate(rec)
        except Exception as e:  # noqa: BLE001
            drop[f"invalid:{type(e).__name__}"] += 1
            continue
        built.append((note, js, disputed, rec, verdict))
    print("after rule engine:", len(built), dict(drop))
    flagged, scanned = overlap_check([b[0] for b in built])
    drop["overlap_13gram"] = len(flagged)
    rows = []
    for i, (note, js, disputed, rec, verdict) in enumerate(built):
        if i in flagged:
            continue
        rows.append({
            "id": f"fresh-{len(rows):04d}", "split": "fresh", "slice": "fresh",
            "lang": lang_of(note), "style": str(js.get("style") or "unknown"),
            "text": note, "prompt": build_prompt(note), "gold": gold_completion(rec, verdict),
            "record": rec.model_dump(mode="json"), "verdict": verdict.model_dump(mode="json"),
            "meta": {"category": str(verdict.status), "flag_disputed": disputed,
                     "generator_lang": js.get("lang"),
                     "source": "Adaption Invent a Dataset, 2026-12-17 (after training); facts from "
                               "the generator JSON, labels from the rule engine"}})
    primary = [r for r in rows if not r["meta"]["flag_disputed"]]
    for path, rs in ((OUT, primary), (ROOT / "runs" / "fresh" / "fresh_with_disputed.jsonl", rows)):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
    summary = {
        "generated": len(raw), "after_audit": len(rows_in), "after_rule_engine": len(built),
        "after_overlap": len(rows), "disputed_flag_excluded": len(rows) - len(primary),
        "bench_rows": len(primary), "drop": dict(drop), "overlap_scanned": dict(scanned),
        "lang": dict(Counter(r["lang"] for r in primary)),
        "style": dict(Counter(r["style"] for r in primary)),
        "status": dict(Counter(r["verdict"]["status"] for r in primary)),
        "generator_lang_vs_ours": dict(Counter(
            f"{r['meta']['generator_lang']}->{r['lang']}" for r in primary)),
        "has_shorthand": sum(bool(re.search(r"u/s|\bDOA\b|\bJC\b|\bPS\b", r["text"])) for r in primary),
    }
    (ROOT / "runs" / "fresh" / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
