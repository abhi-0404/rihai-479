"""Build data/bench_dev4/dev4.jsonl: the 300 dev notes translated by Adaption into bn, ta, te, gu
(data/week2/dev_tr_out.jsonl), filtered with the same language-neutral check as the training
translations (scripts/build_translations.py). Gold, record and verdict come from the source dev row.
Not part of the frozen bench; a development set for the four new languages."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_translations import SCRIPT, code_count, numbers, share  # noqa: E402
from rihai.gen.prompt import build_prompt  # noqa: E402

OUT = ROOT / "data" / "bench_dev4" / "dev4.jsonl"


def main() -> None:
    dev = [json.loads(l) for l in (ROOT / "data/bench_build/dev.jsonl").read_text(encoding="utf-8").splitlines()]
    by_text = {r["text"].strip(): r for r in dev}
    out = [json.loads(l) for l in (ROOT / "data/week2/dev_tr_out.jsonl").read_text(encoding="utf-8").splitlines()]
    origin = {r["translation_join_id"]: by_text.get((r.get("original_completion") or "").strip())
              for r in out if r.get("target_language_code") == "original"}
    rows, drop = [], Counter()
    for r in out:
        lang = r.get("target_language_code")
        if lang not in SCRIPT:
            continue
        s = origin.get(r.get("translation_join_id"))
        text = (r.get("original_completion") or "").strip()
        if s is None or text == s["text"].strip() or share(text, lang) < 0.5 \
                or numbers(text) != numbers(s["text"]) \
                or any((code_count(text, c) > 0) != (c in s["text"]) for c in ("BNS", "IPC")):
            drop[lang] += 1
            continue
        row = dict(s)
        row.update(id=f'{s["id"]}-{lang}', lang=lang, slice="dev4", text=text,
                   prompt=build_prompt(text))
        rows.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print({"rows": len(rows), "per_lang": dict(Counter(r["lang"] for r in rows)), "dropped": dict(drop)})


if __name__ == "__main__":
    main()
