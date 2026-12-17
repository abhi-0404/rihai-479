"""Build a noisy copy of a frozen bench: typos, bad scans and stray spacing in the case notes.

Input:  runs/tmp_bench/core.jsonl (700 frozen notes)
Output: runs/tmp_bench/core_noisy.jsonl (same row format, id + "-noisy", same gold labels)

Rules (so the gold labels stay valid):
  - noise touches only whitespace-separated tokens that contain no digit (Latin or Devanagari);
  - never touched: offence code names (BNS, IPC, BNSS, CrPC), month names (English, Hindi,
    Roman Hindi), the abbreviations u/s, DOA, JC, PS, and yes/no style words (no, not, none,
    never, nahi, koi, ... ) because a typo there could flip a fact and make the gold wrong;
  - tokens shorter than 4 characters only get case changes or extra spaces (no letter edits);
  - every digit sequence, every digit-bearing token, every offence section and every code name
    of the original must survive byte for byte; a note that fails this check is dropped.
Noise types: adjacent-key typos, dropped letters, doubled letters, random case changes, removed
punctuation, removed line breaks, OCR confusions (rn/m, cl/d, vv/w, l/I), extra spaces and a
stray space inside a word. About 8-10 percent of the eligible word tokens of each note change.

Deterministic: every note has its own random stream seeded with 479 and the note id.
Usage: uv run --offline python scripts/make_noisy_bench.py [--src ...] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SEED = 479
RATE_LOW, RATE_HIGH = 0.08, 0.10
ID_SUFFIX = "-noisy"
ROOT = Path(__file__).resolve().parents[1]

_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
KEY_NEIGHBOURS: dict[str, str] = {}
for _r, _row in enumerate(_ROWS):
    for _i, _ch in enumerate(_row):
        _n = []
        if _i > 0:
            _n.append(_row[_i - 1])
        if _i < len(_row) - 1:
            _n.append(_row[_i + 1])
        for _dr in (-1, 1):
            _rr = _r + _dr
            if 0 <= _rr < len(_ROWS):
                for _j in (_i, _i + 1 if _dr == 1 else _i - 1):
                    if 0 <= _j < len(_ROWS[_rr]):
                        _n.append(_ROWS[_rr][_j])
        KEY_NEIGHBOURS[_ch] = "".join(dict.fromkeys(_n))

# Near-confusions between Devanagari letters and matras (small and common in typing and scans).
DEVA_SWAPS = {
    "ि": "ी", "ी": "ि", "ु": "ू", "ू": "ु", "ं": "ँ", "ँ": "ं", "न": "ण", "ण": "न",
    "श": "ष", "ष": "श", "ब": "व", "व": "ब", "त": "ट", "ट": "त", "द": "ड", "ड": "द",
    "ा": "ो", "े": "ै", "ै": "े", "ो": "ौ", "ौ": "ो", "क": "ख", "ख": "क", "ग": "घ",
}

OCR_PAIRS = [("rn", "m"), ("m", "rn"), ("cl", "d"), ("d", "cl"), ("vv", "w"), ("w", "vv"),
             ("li", "h"), ("h", "li"), ("l", "I"), ("I", "l")]

CODE_NAMES = {"bns", "ipc", "bnss", "crpc", "cr.p.c", "cr.p.c."}
ABBREVIATIONS = {"u/s", "doa", "jc", "ps"}
POLARITY = {
    "no", "not", "none", "never", "nil", "nor", "yes", "nahi", "nahin", "nahee", "nhi", "koi",
    "kabhi", "haan", "han", "नहीं", "नही", "कोई", "कभी", "हाँ", "हां", "न", "ना",
}
MONTHS = {
    # English
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec",
    # Hindi
    "जनवरी", "फरवरी", "फ़रवरी", "मार्च", "अप्रैल", "अप्रेल", "मई", "जून", "जुलाई", "अगस्त",
    "सितंबर", "सितम्बर", "अक्टूबर", "अक्तूबर", "नवंबर", "नवम्बर", "दिसंबर", "दिसम्बर",
    # Roman Hindi
    "janvari", "janwari", "farvari", "farwari", "febravari", "mai", "joon", "julai", "agast",
    "agst", "sitambar", "sitamber", "aktoobar", "aktubar", "navambar", "navamber", "nowambar",
    "disambar", "disamber", "maarch", "aprail",
}
PROTECTED = CODE_NAMES | ABBREVIATIONS | POLARITY | MONTHS

PUNCT = "".join(chr(c) for c in range(33, 127) if not chr(c).isalnum()) + "।॥“”‘’…\u2014\u2013"
_DIGIT = re.compile(r"\d")  # Unicode digits: covers 0-9 and Devanagari digits
_WS = re.compile(r"(\s+)")
_DIGIT_RUN = re.compile(r"\d+")
_CODE_RE = re.compile(r"(?<![A-Za-z])(?:BNSS|BNS|IPC|CrPC)(?![A-Za-z])")


def core_of(chunk: str) -> str:
    return chunk.strip(PUNCT)


def is_eligible(chunk: str) -> bool:
    """A chunk may be edited only if it has no digit and no protected word inside."""
    if not chunk or _DIGIT.search(chunk):
        return False
    core = core_of(chunk)
    if not core or not any(c.isalpha() for c in core):
        return False
    if chunk.lower().strip(PUNCT.replace("/", "")) in ABBREVIATIONS:
        return False
    parts = [p for p in re.split(r"[/\-.()\[\]:]", core) if p]
    for token in [core, *parts]:
        if token.lower() in PROTECTED:
            return False
    return True


def _is_latin(s: str) -> bool:
    return any("a" <= c.lower() <= "z" for c in s)


def _letter_positions(chunk: str) -> list[int]:
    """Indexes of the core letters (not leading or trailing punctuation)."""
    start = len(chunk) - len(chunk.lstrip(PUNCT))
    end = len(chunk.rstrip(PUNCT))
    return [i for i in range(start, end) if chunk[i].isalpha() or chunk[i] in DEVA_SWAPS]


def op_typo(chunk: str, rng: random.Random) -> str:
    pos = _letter_positions(chunk)
    if len(chunk) < 4 or not pos:
        return chunk
    rng.shuffle(pos)
    for i in pos:
        ch = chunk[i]
        if ch.lower() in KEY_NEIGHBOURS:
            new = rng.choice(KEY_NEIGHBOURS[ch.lower()])
            new = new.upper() if ch.isupper() else new
        elif ch in DEVA_SWAPS:
            new = DEVA_SWAPS[ch]
        else:
            continue
        return chunk[:i] + new + chunk[i + 1:]
    return chunk


def op_drop(chunk: str, rng: random.Random) -> str:
    pos = _letter_positions(chunk)
    if len(chunk) < 4 or len(pos) < 3:
        return chunk
    i = rng.choice(pos)
    return chunk[:i] + chunk[i + 1:]


def op_double(chunk: str, rng: random.Random) -> str:
    pos = [i for i in _letter_positions(chunk) if chunk[i].isalpha()]
    if len(chunk) < 4 or not pos:
        return chunk
    i = rng.choice(pos)
    return chunk[: i + 1] + chunk[i] + chunk[i + 1:]


def op_case(chunk: str, rng: random.Random) -> str:
    if not _is_latin(chunk):
        return chunk
    mode = rng.choice(["upper", "lower", "swap_one", "title", "swap_all"])
    if mode == "upper":
        return chunk.upper()
    if mode == "lower":
        return chunk.lower()
    if mode == "title":
        return chunk[:1].upper() + chunk[1:].lower()
    if mode == "swap_all":
        return chunk.swapcase()
    pos = [i for i, c in enumerate(chunk) if c.isalpha()]
    i = rng.choice(pos)
    return chunk[:i] + chunk[i].swapcase() + chunk[i + 1:]


def op_ocr(chunk: str, rng: random.Random) -> str:
    if not _is_latin(chunk) or len(chunk) < 4:
        return chunk
    pairs = OCR_PAIRS[:]
    rng.shuffle(pairs)
    for a, b in pairs:
        hits = [m.start() for m in re.finditer(re.escape(a), chunk)]
        if hits:
            i = rng.choice(hits)
            return chunk[:i] + b + chunk[i + len(a):]
    return chunk


def op_punct(chunk: str, rng: random.Random) -> str:
    stripped = chunk.rstrip(PUNCT)
    if stripped != chunk:
        return stripped
    lead = chunk.lstrip(PUNCT)
    return lead if lead != chunk else chunk


def op_extra_space(chunk: str, rng: random.Random) -> str:
    return chunk + " " * rng.choice([1, 1, 2])


def op_split(chunk: str, rng: random.Random) -> str:
    pos = _letter_positions(chunk)
    if len(chunk) < 6 or len(pos) < 5:
        return chunk
    i = rng.choice(pos[2:-2])
    return chunk[:i] + " " + chunk[i:]


OPS = [
    (op_typo, 22), (op_drop, 15), (op_double, 14), (op_case, 12), (op_ocr, 12),
    (op_punct, 9), (op_extra_space, 9), (op_split, 7),
]
SHORT_OPS = [(op_case, 3), (op_extra_space, 2), (op_punct, 1)]


def _pick_ops(chunk: str, rng: random.Random):
    table = OPS if len(core_of(chunk)) >= 4 else SHORT_OPS
    funcs = [f for f, _w in table]
    weights = [w for _f, w in table]
    order = []
    pool = list(zip(funcs, weights, strict=True))
    while pool:
        total = sum(w for _f, w in pool)
        x = rng.uniform(0, total)
        acc = 0.0
        for k, (f, w) in enumerate(pool):
            acc += w
            if x <= acc:
                order.append(f)
                pool.pop(k)
                break
    return order


def _makes_protected_word(chunk: str) -> bool:
    """True if an edit produced a month, code name or yes/no word (it would change the meaning)."""
    return any(core_of(piece).lower() in PROTECTED for piece in chunk.split())


def make_noisy(text: str, note_id: str) -> tuple[str, dict]:
    """Return (noisy text, stats). Deterministic per (SEED, note_id)."""
    rng = random.Random(f"{SEED}:{note_id}")
    parts = _WS.split(text)  # even index: token chunk, odd index: whitespace
    eligible = [i for i in range(0, len(parts), 2) if is_eligible(parts[i])]
    rate = rng.uniform(RATE_LOW, RATE_HIGH)
    target = min(len(eligible), round(rate * len(eligible)))
    chosen = rng.sample(eligible, target)
    kinds: dict[str, int] = {}
    changed = 0
    for i in sorted(chosen):
        old = parts[i]
        for fn in _pick_ops(old, rng):
            new = fn(old, rng)
            if new != old and not _DIGIT.search(new) and not _makes_protected_word(new):
                parts[i] = new
                kinds[fn.__name__[3:]] = kinds.get(fn.__name__[3:], 0) + 1
                changed += 1
                break
    breaks_removed = 0
    for i in range(1, len(parts), 2):
        if "\n" in parts[i] and rng.random() < 0.5:
            parts[i] = " "
            breaks_removed += 1
    stats = {
        "eligible_tokens": len(eligible),
        "changed_tokens": changed,
        "rate": round(changed / len(eligible), 4) if eligible else 0.0,
        "line_breaks_removed": breaks_removed,
        "kinds": kinds,
    }
    return "".join(parts), stats


def check_preserved(orig: str, noisy: str, gold_offences: list[dict]) -> str | None:
    """None if all protected content survived, else a short reason."""
    if _DIGIT_RUN.findall(orig) != _DIGIT_RUN.findall(noisy):
        return "digit sequences differ"
    orig_digit_chunks = [c for c in orig.split() if _DIGIT.search(c)]
    noisy_digit_chunks = [c for c in noisy.split() if _DIGIT.search(c)]
    if orig_digit_chunks != noisy_digit_chunks:
        return "digit-bearing tokens differ"
    if _CODE_RE.findall(orig) != _CODE_RE.findall(noisy):
        return "code names differ"
    for off in gold_offences:
        if str(off["section"]) not in noisy:
            return f"section {off['section']} missing"
    words_o = {w.lower().strip(PUNCT) for w in orig.split()} & MONTHS
    words_n = {w.lower().strip(PUNCT) for w in noisy.split()} & MONTHS
    if words_o != words_n:
        return "month names differ"
    return None


def build(src: Path, out: Path) -> dict:
    lines = src.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    kept, dropped = [], []
    totals = {"eligible": 0, "changed": 0, "breaks": 0, "kinds": {}}
    for row in rows:
        noisy, stats = make_noisy(row["text"], row["id"])
        gold = json.loads(row["gold"]) if isinstance(row["gold"], str) else row["gold"]
        reason = check_preserved(row["text"], noisy, gold["offences"])
        if reason is None and row["text"] not in row["prompt"]:
            reason = "note not found in prompt"
        if reason is not None:
            dropped.append((row["id"], reason))
            continue
        new = dict(row)
        new["id"] = row["id"] + ID_SUFFIX
        new["text"] = noisy
        new["prompt"] = row["prompt"].replace(row["text"], noisy)
        meta = dict(row.get("meta") or {})
        meta["noise"] = {"seed": SEED, "base_id": row["id"], **stats}
        new["meta"] = meta
        kept.append(new)
        totals["eligible"] += stats["eligible_tokens"]
        totals["changed"] += stats["changed_tokens"]
        totals["breaks"] += stats["line_breaks_removed"]
        for k, v in stats["kinds"].items():
            totals["kinds"][k] = totals["kinds"].get(k, 0) + v
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "src_rows": len(rows),
        "kept": len(kept),
        "dropped": dropped,
        "eligible_tokens": totals["eligible"],
        "changed_tokens": totals["changed"],
        "overall_rate": round(totals["changed"] / max(1, totals["eligible"]), 4),
        "line_breaks_removed": totals["breaks"],
        "kinds": dict(sorted(totals["kinds"].items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=ROOT / "runs/tmp_bench/core.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/tmp_bench/core_noisy.jsonl")
    args = ap.parse_args()
    print(json.dumps(build(args.src, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
