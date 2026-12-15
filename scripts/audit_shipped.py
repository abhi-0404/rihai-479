"""Audit the shipped improved training rows with the later, stricter detectors from build_v5.py.

Counts kept Adaption rewrites in data/main/train_final_v2.jsonl that the round-trip check passed
but that a later audit flags: a date given the wrong role (date_role_bad), "not mentioned" style
absence wording (meta_bad), or a null fact talked about in a negated sentence (leak_neg).

Usage: uv run --offline python scripts/audit_shipped.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v5 as b  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
base = [json.loads(x) for x in open(ROOT / "data/main/train.jsonl", encoding="utf-8")]
impr = [json.loads(x) for x in open(ROOT / "data/main/train_final_v2.jsonl", encoding="utf-8")]
c, n, anyflag = Counter(), 0, 0
for s, r in zip(base, impr):
    if r["prompt"] == s["prompt"]:
        continue
    n += 1
    note = b.note_of(r["prompt"])
    role = b.date_role_bad(note, s["record"])
    meta = b.meta_bad(note, s["text"])
    neg = b.leak_neg(note, s["record"])
    if role:
        c["date_role_" + role] += 1
    c["absence_wording"] += meta
    c["negated_null_fact"] += neg
    anyflag += bool(role or meta or neg)
print(f"kept rewrites: {n}")
for k, v in sorted(c.items()):
    print(f"{k}: {v}")
print(f"any flag: {anyflag} ({100 * anyflag / n:.1f}%)")
