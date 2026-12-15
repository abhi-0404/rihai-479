"""Analyse the 500-row probe: run the round-trip check on every rewritten note, dump the drops.

Usage:
  uv run --offline python scripts/analyse_probe.py [adapted.jsonl] [--out data/probe/drops.jsonl]

Adaption wrote the rewritten case note into `enhanced_completion` (enhanced_prompt is None), so
the note is taken from there. A row is "rewritten" when that column is a string, is not the
original note copied back unchanged, and is not a JSON object. Source rows (record, lang) come
from data/gen/train.jsonl, joined by id. Makes no API call.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rihai.schema import CaseRecord
from rihai.verify.roundtrip import check

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "gen" / "train.jsonl"
ADAPTED = ROOT / "data" / "probe" / "probe500_adapted.jsonl"
DROPS = ROOT / "data" / "probe" / "drops.jsonl"


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rewritten_note(row: dict, source_note: str | None = None) -> tuple[str | None, str]:
    """(note text or None, kind) where kind is rewritten / unchanged / json / empty.

    `source_note` is the original note; in the V2 layout the prompt carries a style line, so
    "unchanged" must be judged against the note itself, not the prompt."""
    for col in ("enhanced_completion", "enhanced_prompt"):
        value = row.get(col)
        if isinstance(value, str) and value.strip():
            text = value
            break
    else:
        return None, "empty"
    originals = {str(row.get("prompt", "")).strip(), str(row.get("completion", "")).strip()}
    if source_note:
        originals.add(source_note.strip())
    if text.strip() in originals - {""} and not text.lstrip().startswith("{"):
        return text, "unchanged"
    if text.lstrip().startswith("{") and '"offences"' in text[:200]:
        return text, "json"  # the gold JSON came back (alone, or pasted in front of a note)
    return text, "rewritten"


def flags_of(record: dict) -> dict:
    return {
        "first_time_offender": record.get("first_time_offender"),
        "other_pending_cases": record.get("other_pending_cases"),
    }


def analyse(adapted: Path = ADAPTED, out: Path = DROPS, source: Path = TRAIN) -> dict:
    src = {r["id"]: r for r in _load(source)}
    kinds: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    per_lang: dict[str, Counter[str]] = {}
    drops: list[dict] = []
    n_ok = 0
    for row in _load(adapted):
        source_row = src.get(row.get("id"))
        text, kind = rewritten_note(row, source_row.get("text") if source_row else None)
        kinds[kind] += 1
        if kind not in ("rewritten", "json") or text is None or row.get("id") not in src:
            continue
        s = src[row["id"]]
        if kind == "json":
            reasons["json_leak"] += 1
            drops.append(
                {
                    "id": row["id"],
                    "lang": s.get("lang"),
                    "reason": "json_leak: the gold JSON is in the output",
                    "categories": ["json_leak"],
                    "record_flags": flags_of(s["record"]),
                    "note": text,
                }
            )
            continue
        res = check(
            CaseRecord.model_validate(s["record"]),
            text,
            lang=s.get("lang"),
            distractors=(s.get("meta") or {}).get("distractors"),
        )
        stats = per_lang.setdefault(s.get("lang", "?"), Counter())
        stats["n"] += 1
        if res.ok:
            n_ok += 1
            stats["ok"] += 1
            continue
        stats["dropped"] += 1
        for cat in res.categories():
            reasons[cat] += 1
        drops.append(
            {
                "id": row["id"],
                "lang": s.get("lang"),
                "reason": res.reason,
                "categories": res.categories(),
                "record_flags": flags_of(s["record"]),
                "note": text,
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for d in drops:
            handle.write(json.dumps(d, ensure_ascii=False) + "\n")
    n_rewritten = kinds["rewritten"]
    return {
        "rows": dict(kinds),  # json rows are not checked, they are dropped as json_leak
        "rewritten": n_rewritten,
        "ok": n_ok,
        "dropped": len(drops),  # includes json_leak rows
        "dropped_by_check": len(drops) - reasons["json_leak"],
        "pass_rate": round(n_ok / n_rewritten, 4) if n_rewritten else None,
        "drop_reasons": dict(reasons),
        "per_lang": {k: dict(v) for k, v in sorted(per_lang.items())},
        "drops_file": str(out),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("adapted", nargs="?", default=str(ADAPTED))
    ap.add_argument("--out", default=str(DROPS))
    args = ap.parse_args()
    print(json.dumps(analyse(Path(args.adapted), Path(args.out)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
