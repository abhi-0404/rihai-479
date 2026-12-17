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

STAGE1 = ROOT / "runs" / "fresh" / "stage1.jsonl"
BLIND_IN = ROOT / "runs" / "fresh" / "blind_in"
BLIND_OUT = ROOT / "runs" / "fresh" / "blind_out"
SRC = ROOT / "runs" / "fresh" / "inv_fresh.jsonl"
OUT = ROOT / "runs" / "tmp_bench" / "fresh.jsonl"
FORBIDDEN = re.compile(r"(?<!\d)479(?!\d)|(?<!\d)436\s*-?\s*A", re.IGNORECASE)
HI_ROMAN = set("hai hain ko ka ki ke ne mein me se par pe nahi nahin tha thi the hua hui gaya gayi "
               "aur bhi toh wo woh uska uski unka abhi baad tak ghar kiya kiye hue rahi raha "
               "wala wali chal chala mila mili lagi lagaya sath saath diya liye".split())
FLAG = {"yes": True, "no": False}
SCAN_ROOTS = ["bench_frozen", "runs/tmp_bench", "data", "runs/kaggle_dataset", "private_notes"]
SKIP_DIRS = {".venv", ".git", "node_modules", "__pycache__", "fresh"}


LABEL_PREFIX = re.compile(r"^([^:\n\d]{3,60}):\s+")
LABEL_WORDS = re.compile(r"diary|snippet|entry|message|application|cause list|remand order|devanagari|"
                         r"hinglish|roman|whatsapp|inmate", re.IGNORECASE)


def strip_label(note: str) -> tuple[str, bool]:
    """The generator sometimes starts a note with its own format label ('Legal aid lawyer diary: ')."""
    m = LABEL_PREFIX.match(note)
    if m and LABEL_WORDS.search(m.group(1)) and len(m.group(1).split()) <= 7:
        return note[m.end():].strip(), True
    return note, False


def roman_lang(note: str) -> str:
    toks = re.findall(r"[a-z]+", note.lower())
    share = sum(t in HI_ROMAN for t in toks) / max(1, len(toks))
    return "hi-Latn" if share >= 0.10 else "en"


def lang_of(note: str) -> str:
    return "hi" if dominant_script(note) == "devanagari" else roman_lang(note)


def overlap_check(notes: list[str]) -> tuple[set[int], Counter]:
    """Stream every jsonl in the repo; flag a fresh note sharing any 13-word run with any string."""
    index: dict[tuple, set[int]] = {}
    sh = [shingles(words(n)) for n in notes]
    for i, s in enumerate(sh):
        for g in s:
            index.setdefault(g, set()).add(i)
    flagged: set[int] = set()
    scanned: Counter = Counter()
    files = sorted(p for root in SCAN_ROOTS if (ROOT / root).exists() for p in (ROOT / root).rglob("*.jsonl")
                   if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and p.resolve() != OUT.resolve())
    for p in files:
        scanned["files"] += 1
        print("scan", p.relative_to(ROOT), flush=True)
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


def prep() -> None:
    raw = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    engine, drop, rows_in = Section479Engine(), Counter(), []
    seen: set[str] = set()
    for r in raw:
        note, stripped = strip_label((r.get("enhanced_prompt") or "").strip())
        drop["label_prefix_stripped"] += stripped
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
    STAGE1.write_text("".join(json.dumps({"i": i, "note": b[0], "facts": b[1], "disputed": b[2]},
                                         ensure_ascii=False) + "\n" for i, b in enumerate(built)), encoding="utf-8")
    BLIND_IN.mkdir(parents=True, exist_ok=True)
    flagged, scanned = overlap_check([b[0] for b in built])
    print("overlap flagged:", len(flagged), dict(scanned))
    (ROOT / "runs" / "fresh" / "prep_summary.json").write_text(json.dumps({
        "generated": len(raw), "after_audit": len(rows_in), "after_rule_engine": len(built),
        "drop": dict(drop), "overlap_flagged": sorted(flagged), "overlap_scanned": dict(scanned)},
        indent=2), encoding="utf-8")


def final() -> None:
    prep_sum = json.loads((ROOT / "runs" / "fresh" / "prep_summary.json").read_text(encoding="utf-8"))
    flagged = set(prep_sum["overlap_flagged"])
    engine = Section479Engine()
    cands = [json.loads(l) for l in STAGE1.read_text(encoding="utf-8").splitlines()]
    blind = {}
    for p in sorted(BLIND_OUT.glob("batch_*.jsonl")):
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                b = json.loads(l)
                blind[b["id"]] = b
    drop = Counter(prep_sum["drop"])
    rows = []
    for c in cands:
        if c["i"] in flagged:
            continue
        note, js = c["note"], c["facts"]
        bid = f"c{c['i']:04d}"
        problems = blind_problems(js, blind.get(bid))
        repaired: list[str] = []
        if problems and bid in blind:
            js, repaired = repair(note, js, blind[bid])
            problems = blind_problems(js, blind[bid])
        if problems:
            drop["blind_disagree"] += 1
            drop["blind_disagree:" + problems[0].split(" ")[0]] += 1
            continue
        offences = []
        for o in js["offences"]:
            off = Offence(code=o["code"].upper(), section=str(o["section"]))
            years, life = lookup(off)
            offences.append(Offence(code=off.code, section=off.section, max_years=years, life_or_death=life))
        rec = CaseRecord(offences=offences, custody_start=js.get("custody_start"),
                         reference_date=dt.date.fromisoformat(js["reference_date"]),
                         first_time_offender=js.get("first_time_offender"),
                         other_pending_cases=js.get("other_pending_cases"))
        verdict = engine.evaluate(rec)
        rows.append({
            "id": f"fresh-{len(rows):04d}", "split": "fresh", "slice": "fresh",
            "lang": lang_of(note), "style": str(js.get("style") or "unknown"),
            "text": note, "prompt": build_prompt(note), "gold": gold_completion(rec, verdict),
            "record": rec.model_dump(mode="json"), "verdict": verdict.model_dump(mode="json"),
            "meta": {"category": str(verdict.status), "flag_disputed": c["disputed"],
                     "generator_lang": js.get("lang"), "blind_checked": True, "repaired": repaired,
                     "source": "Adaption Invent a Dataset, 2026-12-17 (after training); facts from "
                               "the generator JSON, confirmed by a blind extractor, labels from the rule engine"}})
    primary = [r for r in rows if not r["meta"]["flag_disputed"]]
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in primary), encoding="utf-8")
    (ROOT / "runs" / "fresh" / "fresh_with_disputed.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {
        **{k: prep_sum[k] for k in ("generated", "after_audit", "after_rule_engine")},
        "overlap_13gram_dropped": len(flagged), "blind_files": len(blind),
        "after_overlap_and_blind": len(rows), "disputed_flag_excluded": len(rows) - len(primary),
        "bench_rows": len(primary), "drop": dict(drop), "overlap_scanned": prep_sum["overlap_scanned"],
        "lang": dict(Counter(r["lang"] for r in primary)),
        "style": dict(Counter(r["style"] for r in primary)),
        "status": dict(Counter(r["verdict"]["status"] for r in primary)),
        "generator_lang_vs_ours": dict(Counter(f"{r['meta']['generator_lang']}->{r['lang']}" for r in primary)),
        "has_shorthand": sum(bool(re.search(r"u/s|\bDOA\b|\bJC\b|\bPS\b", r["text"])) for r in primary),
    }
    (ROOT / "runs" / "fresh" / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _sec_key(code, section) -> tuple[str, str]:
    return (str(code).upper().strip(), re.sub(r"\s+", "", str(section)).lower())


def blind_problems(js: dict, blind: dict | None) -> list[str]:
    if blind is None:
        return ["no blind extraction"]
    gold = {_sec_key(o["code"], o["section"]) for o in js["offences"]}
    got = {_sec_key(o.get("code", ""), o.get("section", "")) for o in blind.get("offences") or []}
    out = [f"offences gold {sorted(gold)} blind {sorted(got)}"] if gold != got else []
    for f in ("custody_start", "reference_date", "first_time_offender", "other_pending_cases"):
        if js.get(f) != blind.get(f):
            out.append(f"{f} gold {js.get(f)!r} blind {blind.get(f)!r}")
    return out


COACC = re.compile(r"co-?\s?accused|accomplice|other accused|सह-?\s?आरोपी|सहआरोपी|साथी|साथ में|usi fir|"
                   r"husband|wife|brother|friend|saathi|sah-?aropi|dusre|दूसरे|पति|पत्नी|भाई|दोस्त", re.IGNORECASE)


def repair(note: str, js: dict, bl: dict) -> tuple[dict, list[str]]:
    """Generator facts are kept unless a blind reader shows a systematic generator slip that our own
    definitions settle: (1) custody_start taken from the JC/remand date when the note also has the
    earlier arrest date (arrest starts custody); (2) a co-accused's section listed as the accused's."""
    js, fixed = dict(js), []
    g, b = js.get("custody_start"), bl.get("custody_start")
    if g and b and b < g:
        gap = (dt.date.fromisoformat(g) - dt.date.fromisoformat(b)).days
        if gap <= 14 and re.search(r"DOA|arrest|गिरफ्त|pakda|giraftar|uthaya", note, re.IGNORECASE):
            js["custody_start"], fixed = b, fixed + ["custody_start"]
    gs = {_sec_key(o["code"], o["section"]) for o in js["offences"]}
    bs = {_sec_key(o.get("code", ""), o.get("section", "")) for o in bl.get("offences") or []}
    if bs and bs < gs:
        ok = True
        for o in js["offences"]:
            if _sec_key(o["code"], o["section"]) in bs:
                continue
            sec = str(o["section"])
            idx = [m.start() for m in re.finditer(re.escape(sec), note)]
            if not idx or not any(COACC.search(note[max(0, i - 120):i + len(sec) + 20]) for i in idx):
                ok = False
        if ok:
            js["offences"] = [o for o in js["offences"] if _sec_key(o["code"], o["section"]) in bs]
            fixed.append("offences")
    return js, fixed


def blind_in() -> None:
    cands = [json.loads(l) for l in STAGE1.read_text(encoding="utf-8").splitlines()]
    flagged = set(json.loads((ROOT / "runs" / "fresh" / "prep_summary.json").read_text())["overlap_flagged"]) \
        if (ROOT / "runs" / "fresh" / "prep_summary.json").exists() else set()
    cands = [c for c in cands if c["i"] not in flagged]
    BLIND_IN.mkdir(parents=True, exist_ok=True)
    BLIND_OUT.mkdir(parents=True, exist_ok=True)
    per = -(-len(cands) // 4)
    for b in range(4):
        part = cands[b * per:(b + 1) * per]
        (BLIND_IN / f"batch_{b + 1:02d}.jsonl").write_text(
            "".join(json.dumps({"id": f"c{c['i']:04d}", "text": c["note"]}, ensure_ascii=False) + "\n"
                    for c in part), encoding="utf-8")
    print("blind inputs:", len(cands), "in 4 batches")


def main() -> None:
    {"prep": prep, "blind_in": blind_in, "final": final}[sys.argv[1]]()


if __name__ == "__main__":
    main()
