"""Rihai-479 v1.1: turn invented jail-register notes (runs/jail/inv_<tag>.jsonl) into training rows.

Steps (`uv run --offline python scripts/jail_build.py <step> [tags...]`):
  prep TAG...   free: audit + label-prefix strip + forbidden words + duplicates + rule engine +
                leakage guards -> runs/jail/stage1.jsonl, runs/jail/prep_summary.json
  blind_in      free: write blind-reader batches runs/jail/blind_in/batch_NN.jsonl ({id, text})
  final         free: compare with runs/jail/blind_out/batch_*.jsonl, repair, balance ->
                data/week2/train_jail.jsonl, data/week2/train_v11.jsonl (= train_v2inv + jail rows),
                runs/jail/build_summary.json

Leakage guards (all on word n-grams, see rihai/verify/dedup.py):
  13-gram vs every jsonl text in the repo scan roots (benches, all training files, fresh, ...);
   8-gram vs messy, messy2, messy3;
  10-gram vs the fresh set;
  duplicate or 13-gram overlap inside the new set itself.
Labels come from our rule engine on the audited facts, never from the generator's own verdict.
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
from fresh_build import (FORBIDDEN, SKIP_DIRS, blind_problems, lang_of, repair,  # noqa: E402
                         strip_label)
from rihai.gen.prompt import build_prompt, gold_completion  # noqa: E402
from rihai.rules.bnss479 import Section479Engine  # noqa: E402
from rihai.schema import CaseRecord, Offence  # noqa: E402
from rihai.tables.load import lookup  # noqa: E402
from rihai.verify.dedup import shingles, words  # noqa: E402
from rihai.verify.extract import extract  # noqa: E402

JAIL = ROOT / "runs" / "jail"
STAGE1 = JAIL / "stage1.jsonl"
BLIND_IN, BLIND_OUT = JAIL / "blind_in", JAIL / "blind_out"
SCAN_ROOTS = ["bench_frozen", "runs/tmp_bench", "data", "runs/kaggle_dataset", "private_notes",
              "runs/hf_release"]
HARD = ["data/bench_messy/messy.jsonl", "data/bench_messy2/messy2.jsonl",
        "data/bench_messy3/messy3.jsonl"]
FRESH = "runs/tmp_bench/fresh.jsonl"
FLAG = {"yes": True, "no": False}
MAX_PER_LANG_SHARE = 0.55  # English share cap in the final set
MAX_STATUS_SHARE = 0.55


def _texts(path: Path) -> list[str]:
    out = []
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                out += [v for v in row.values() if isinstance(v, str) and len(v) > 150]
    return out


def _index(notes: list[str], n: int) -> dict:
    idx: dict[tuple, set[int]] = {}
    for i, t in enumerate(notes):
        for g in shingles(words(t), n):
            idx.setdefault(g, set()).add(i)
    return idx


def _scan(idx: dict, n: int, files: list[Path], flagged: set[int]) -> None:
    for p in files:
        for v in _texts(p):
            for g in shingles(words(v), n):
                hit = idx.get(g)
                if hit:
                    flagged |= hit


def guards(notes: list[str]) -> dict[str, set[int]]:
    """Index sets of notes dropped by each guard."""
    res = {"overlap13_repo": set(), "overlap8_hard": set(), "overlap10_fresh": set(), "internal": set()}
    idx13 = _index(notes, 13)
    files = sorted(p for r in SCAN_ROOTS if (ROOT / r).exists() for p in (ROOT / r).rglob("*.jsonl")
                   if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and "runs/jail" not in p.as_posix()
                   and p.name not in ("train_jail.jsonl", "train_v11.jsonl"))
    print("scanning", len(files), "files", flush=True)
    _scan(idx13, 13, files, res["overlap13_repo"])
    _scan(_index(notes, 8), 8, [ROOT / h for h in HARD if (ROOT / h).exists()], res["overlap8_hard"])
    _scan(_index(notes, 10), 10, [ROOT / FRESH], res["overlap10_fresh"])
    seen: dict[tuple, int] = {}
    for i, t in enumerate(notes):  # internal: keep the first of any 13-gram sharing pair
        sh = shingles(words(t), 13)
        if any(g in seen for g in sh):
            res["internal"].add(i)
            continue
        for g in sh:
            seen[g] = i
    return res


def prep(tags: list[str]) -> None:
    raw = []
    for tag in tags:
        raw += [json.loads(l) for l in (JAIL / f"inv_{tag}.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()]
    engine, drop, kept, seen = Section479Engine(), Counter(), [], set()
    for r in raw:
        note, stripped = strip_label((r.get("enhanced_prompt") or "").strip())
        drop["label_prefix_stripped"] += stripped
        js = parse(r.get("enhanced_completion"))
        if not note:
            drop["empty_note"] += 1
            continue
        why = judge(note, js)
        if why:
            drop[f"audit:{why}"] += 1  # includes disputed_*: excluded from training here
            continue
        if note in seen:
            drop["duplicate"] += 1
            continue
        if FORBIDDEN.search(note):
            drop["mentions_479_436A"] += 1
            continue
        ex = extract(note)
        if any(js.get(k) is None and e in FLAG for k, e in
               (("first_time_offender", ex.first_offence), ("other_pending_cases", ex.other_cases))):
            drop["disputed_null_vs_extractor"] += 1
            continue
        try:
            offences = []
            for o in js["offences"]:
                off = Offence(code=o["code"].upper(), section=str(o["section"]))
                years, life = lookup(off)
                offences.append(Offence(code=off.code, section=off.section, max_years=years, life_or_death=life))
            rec = CaseRecord(offences=offences, custody_start=js.get("custody_start"),
                             reference_date=dt.date.fromisoformat(js["reference_date"]),
                             first_time_offender=js.get("first_time_offender"),
                             other_pending_cases=js.get("other_pending_cases"))
            engine.evaluate(rec)
        except Exception as e:  # noqa: BLE001
            drop[f"invalid:{type(e).__name__}"] += 1
            continue
        seen.add(note)
        kept.append((note, js))
    print("after audit + rule engine:", len(kept), dict(drop))
    g = guards([k[0] for k in kept])
    flagged = set().union(*g.values())
    out = [{"i": i, "note": n, "facts": js, "lang": lang_of(n)} for i, (n, js) in enumerate(kept)
           if i not in flagged]
    STAGE1.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    summ = {"generated": len(raw), "after_audit_engine": len(kept), "drop": dict(drop),
            "guards": {k: len(v) for k, v in g.items()}, "guards_union": len(flagged),
            "stage1": len(out), "lang": dict(Counter(o["lang"] for o in out)),
            "style": dict(Counter(str(o["facts"].get("style")) for o in out)),
            "has_shorthand": sum(bool(re.search(r"u/s|\bDOA\b|\bJC\b|\bPS\b", o["note"], re.I)) for o in out)}
    (JAIL / "prep_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=2, ensure_ascii=False))


def blind_in() -> None:
    cands = [json.loads(l) for l in STAGE1.read_text(encoding="utf-8").splitlines()]
    BLIND_IN.mkdir(parents=True, exist_ok=True)
    BLIND_OUT.mkdir(parents=True, exist_ok=True)
    per = 150
    nb = -(-len(cands) // per)
    for b in range(nb):
        (BLIND_IN / f"batch_{b + 1:02d}.jsonl").write_text(
            "".join(json.dumps({"id": f"c{c['i']:04d}", "text": c["note"]}, ensure_ascii=False) + "\n"
                    for c in cands[b * per:(b + 1) * per]), encoding="utf-8")
    print("blind inputs:", len(cands), "in", nb, "batches")


def final() -> None:
    engine = Section479Engine()
    cands = [json.loads(l) for l in STAGE1.read_text(encoding="utf-8").splitlines()]
    blind = {}
    for p in sorted(BLIND_OUT.glob("batch_*.jsonl")):
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                b = json.loads(l)
                blind[b["id"]] = b
    drop, rows = Counter(), []
    for c in cands:
        js, bid = c["facts"], f"c{c['i']:04d}"
        problems = blind_problems(js, blind.get(bid))
        if problems and bid in blind:
            js, _ = repair(c["note"], js, blind[bid])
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
        rows.append({"note": c["note"], "lang": c["lang"], "style": str(js.get("style")),
                     "rec": rec, "verdict": verdict})
    after_blind = len(rows)
    # Balance: cap the English share and any single status share (drop the surplus from the tail).
    def cap(rows, key, share):
        total = len(rows)
        counts = Counter(key(r) for r in rows)
        # cap relative to the rows that are NOT in the capped group so the share is met after dropping
        for k, n in counts.items():
            others = total - n
            limit = int(share / (1 - share) * others) if others else n
            if n > limit:
                keep, seen_k = [], 0
                for r in rows:
                    if key(r) == k:
                        seen_k += 1
                        if seen_k > limit:
                            drop[f"balance:{k}"] += 1
                            continue
                    keep.append(r)
                rows, total = keep, len(keep)
        return rows
    rows = cap(rows, lambda r: r["lang"], MAX_PER_LANG_SHARE)
    rows = cap(rows, lambda r: str(r["verdict"].status), MAX_STATUS_SHARE)
    out = [{"id": f"jail-{i:05d}", "text": r["note"], "flag_disputed": False,
            "record": r["rec"].model_dump(mode="json"), "prompt": build_prompt(r["note"]),
            "completion": gold_completion(r["rec"], r["verdict"])} for i, r in enumerate(rows)]
    dest = ROOT / "data" / "week2"
    (dest / "train_jail.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out),
                                           encoding="utf-8")
    base = (dest / "train_v2inv.jsonl").read_text(encoding="utf-8")
    if not base.endswith("\n"):
        base += "\n"
    (dest / "train_v11.jsonl").write_text(
        base + "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    prep_sum = json.loads((JAIL / "prep_summary.json").read_text(encoding="utf-8"))
    summary = {"generated": prep_sum["generated"], "stage1": len(cands), "after_blind": after_blind,
               "kept": len(out), "drop": {**prep_sum["drop"], **drop}, "guards": prep_sum["guards"],
               "lang": dict(Counter(r["lang"] for r in rows)),
               "style": dict(Counter(r["style"] for r in rows)),
               "status": dict(Counter(str(r["verdict"].status) for r in rows)),
               "has_shorthand": sum(bool(re.search(r"u/s|\bDOA\b|\bJC\b|\bPS\b", r["note"], re.I)) for r in rows),
               "train_v11_rows": len(base.splitlines()) + len(out)}
    (JAIL / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    step, *rest = sys.argv[1:] or [""]
    if step == "prep" and rest:
        prep(rest)
    elif step == "blind_in":
        blind_in()
    elif step == "final":
        final()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
