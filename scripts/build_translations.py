"""Filter the week 2 translations (data/week2/tr_out.jsonl: bn, ta, te, gu) into training rows.

Our round-trip checker reads en / hi / mr only, so these rows get a lighter, language-neutral
check: native digits are mapped to ASCII, then the translation must (1) differ from the source,
(2) be mostly in the target script, (3) keep every section number of the source and name the same codes (BNS / IPC, in
Latin or target script) and (4) keep the same multiset of 4-digit years and of all numbers. Rows that pass get
prompt = build_prompt(translation), completion = the source row's gold JSON.
Output: data/week2/train_tr.jsonl and data/week2/tr_build_summary.json.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rihai.gen.prompt import build_prompt  # noqa: E402

DIR = ROOT / "data" / "week2"
SCRIPT = {"bn": ("ঀ", "৿"), "ta": ("஀", "௿"), "te": ("ఀ", "౿"),
          "gu": ("઀", "૿")}
DIGITS = {}
for lo in ("०", "০", "௦", "౦", "૦"):  # Devanagari, bn, ta, te, gu zeros
    for i in range(10):
        DIGITS[chr(ord(lo) + i)] = str(i)
TABLE = str.maketrans(DIGITS)
NUM = re.compile(r"\d+")
# BNS / IPC written in the target script (counted as the Latin code)
CODE_WORDS = {
    "BNS": re.compile(r"বিএনএস|বি\.এন\.এস|பி\.?\s?என்\.?\s?எஸ்|బీ\.?ఎన్\.?ఎస్|బిఎన్ఎస్|બી\.?એન\.?એસ"),
    "IPC": re.compile(r"আইপিসি|আই\.পি\.সি|ஐ\.?\s?பி\.?\s?சி|ஐபிசி|ఐ\.?పీ\.?సీ|ఐపిసి|આઈ\.?પી\.?સી|આઇપીસી"),
}


def code_count(text: str, code: str) -> int:
    return text.count(code) + len(CODE_WORDS[code].findall(text))


def share(text: str, lang: str) -> float:
    lo, hi = SCRIPT[lang]
    letters = [c for c in text if c.isalpha()]
    return sum(lo <= c <= hi for c in letters) / max(1, len(letters))


def numbers(text: str) -> Counter:
    return Counter(NUM.findall(text.translate(TABLE)))


def main() -> None:
    src = {json.loads(l)["text"].strip(): json.loads(l)
           for l in (ROOT / "data" / "main" / "train.jsonl").read_text(encoding="utf-8").splitlines()}
    out = [json.loads(l) for l in (DIR / "tr_out.jsonl").read_text(encoding="utf-8").splitlines()]
    origin = {r["translation_join_id"]: src.get((r.get("original_completion") or "").strip())
              for r in out if r.get("target_language_code") == "original"}
    kept, reasons, per = [], Counter(), Counter()
    for r in out:
        lang = r.get("target_language_code")
        if lang not in SCRIPT:
            continue
        s = origin.get(r.get("translation_join_id"))
        text = (r.get("enhanced_completion") if r.get("enhanced_completion") not in (None, "None")
                else r.get("original_completion")) or ""
        why = None
        if s is None:
            why = "unjoined"
        elif text.strip() == s["text"].strip():
            why = "source_copy"
        elif share(text, lang) < 0.5:
            why = "wrong_script"
        elif numbers(text) != numbers(s["text"]):
            why = "numbers_changed"
        elif any((code_count(text, c) > 0) != (c in s["text"]) for c in ("BNS", "IPC")):
            why = "code_changed"
        if why:
            reasons[f"{lang}:{why}"] += 1
            continue
        per[lang] += 1
        kept.append({"id": f'{s["id"]}-{lang}', "lang": lang, "prompt": build_prompt(text.strip()),
                     "completion": s["completion"]})
    (DIR / "train_tr.jsonl").write_text(
        "".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept), encoding="utf-8")
    summary = {"kept": len(kept), "kept_per_lang": dict(per), "drop": dict(sorted(reasons.items()))}
    (DIR / "tr_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
