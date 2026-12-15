# ruff: noqa: E501
"""Rule-based spelling and number-format noise for Roman Hindi (and date formats for every language).

Two jobs:
1. `noisify`: replace words of a small Roman Hindi lexicon (giraftaari, dhara, tareekh, mukadma ...)
   by common misspellings. It is applied to TEMPLATE text before facts are inserted, and it only
   touches lexicon words, so a section number, a date or a name can never be altered by it.
2. `format_date` / `date_variants`: the date formats seen in real notes (14-03-2024, 14/3/24,
   14 March 2024, "chaudah march 2024", Devanagari digits ...). `date_variants` lists every format
   a language can produce, so a verifier can find the date in the text again.

Everything is seeded: the caller passes a random.Random.
"""

from __future__ import annotations

import datetime as dt
import random
import re

# canonical spelling (used in the templates) -> accepted variants. The canonical form is included
# so a word can also stay unchanged.
LEXICON: dict[str, tuple[str, ...]] = {
    "giraftaari": ("giraftaari", "giraftari", "griftari", "girftari", "giraftaree"),
    "dhara": ("dhara", "dhaara", "dhra", "dhaaraa"),
    "tareekh": ("tareekh", "tarikh", "tarik", "taarikh", "tarikh"),
    "mukadma": ("mukadma", "mukaddama", "muqadma", "mukdma"),
    "pehla": ("pehla", "pahla", "pehela"),
    "pehle": ("pehle", "pahle", "pehele"),
    "pehli": ("pehli", "pahli", "pehlee"),
    "saza": ("saza", "sazaa", "sajaa", "saja"),
    "nahi": ("nahi", "nahin", "nhi", "nai"),
    "koi": ("koi", "koee", "koyi"),
    "aur": ("aur", "aor", "our"),
    "hai": ("hai", "he", "hain"),
    "aaj": ("aaj", "aj"),
    "mein": ("mein", "me", "main", "mai"),
    "hirasat": ("hirasat", "hiraasat", "hirasaat"),
    "zila": ("zila", "jila", "jilla"),
    "jail": ("jail", "jel"),
    "case": ("case", "kes", "kaes"),
    "saar": ("saar", "sar"),
    "naam": ("naam", "nam"),
    "pita": ("pita", "pitaji", "peeta"),
    "haan": ("haan", "han", "ha"),
    "unhe": ("unhe", "unhen", "unko"),
    "darj": ("darj", "darz"),
    "mulakat": ("mulakat", "mulaqat", "mulakaat"),
    "bandi": ("bandi", "bandee"),
    "chal": ("chal", "chaal"),
    "kabhi": ("kabhi", "kabi"),
    "baat": ("baat", "bat"),
    "likhi": ("likhi", "likhee"),
    "pakad": ("pakad", "pakar"),
    "jurm": ("jurm", "jurm"),
    "thana": ("thana", "thaana"),
    "sahab": ("sahab", "saab", "sahib"),
}

_WORD = re.compile(r"[A-Za-z]+")
_SLOT = re.compile(r"\{[^{}]*\}")


def noisify(template_text: str, rng: random.Random, p: float = 0.5, p_lower: float = 0.0) -> str:
    """Spelling-vary lexicon words of Roman Hindi template text; {slots} are left alone.

    Each lexicon word is replaced with probability `p` by a random variant (the capital letter of a
    sentence start is kept). With probability `p_lower` the whole text is lower-cased first (only the
    template wording, since slots are untouched they keep their capitals after filling).
    """
    lower = rng.random() < p_lower
    pieces: list[str] = []
    pos = 0
    for slot in _SLOT.finditer(template_text):
        pieces.append(_noisify_chunk(template_text[pos : slot.start()], rng, p, lower))
        pieces.append(slot.group(0))
        pos = slot.end()
    pieces.append(_noisify_chunk(template_text[pos:], rng, p, lower))
    return "".join(pieces)


def _noisify_chunk(chunk: str, rng: random.Random, p: float, lower: bool) -> str:
    def repl(match: re.Match[str]) -> str:
        word = match.group(0)
        variants = LEXICON.get(word.lower())
        if variants is not None and rng.random() < p:
            new = rng.choice(variants)
            if word[0].isupper():
                new = new[0].upper() + new[1:]
            return new
        return word.lower() if lower else word

    return _WORD.sub(repl, chunk)


# --------------------------------------------------------------------------- dates

MONTHS_EN = (
    "January February March April May June July August September October November December"
).split()
MONTHS_EN_ABBR = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
MONTHS_HI = "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()
MONTHS_MR = "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर".split()
MONTHS_HI_LATN = (
    "janvari farvari march april mai joon julai agast sitambar aktoobar navambar disambar".split()
)

DAY_WORDS_HI_LATN = (
    "ek do teen char paanch chhah saat aath nau das gyarah barah terah chaudah pandrah solah "
    "satrah atharah unnis bees ikkis baais teis chaubis pachchis chhabbis sattais atthais "
    "untis tees iktis"
).split()

_DEVA_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


def _to_deva_digits(text: str) -> str:
    return text.translate(_DEVA_DIGITS)


def _numeric(d: dt.date) -> list[str]:
    return [
        f"{d.day:02d}-{d.month:02d}-{d.year}",
        f"{d.day:02d}/{d.month:02d}/{d.year}",
        f"{d.day:02d}.{d.month:02d}.{d.year}",
        f"{d.day}/{d.month}/{d.year % 100:02d}",
        f"{d.day}-{d.month}-{d.year}",
    ]


def date_variants(d: dt.date, lang: str) -> list[str]:
    """Every date format `format_date` can produce for `d` in `lang` (en, hi, hi-Latn, mr)."""
    m = d.month - 1
    out = _numeric(d)
    if lang == "en":
        out += [
            f"{d.day} {MONTHS_EN[m]} {d.year}",
            f"{d.day} {MONTHS_EN_ABBR[m]} {d.year}",
            f"{_ordinal(d.day)} {MONTHS_EN[m]} {d.year}",
            f"{MONTHS_EN[m]} {d.day}, {d.year}",
        ]
    elif lang == "hi":
        out += [
            f"{d.day} {MONTHS_HI[m]} {d.year}",
            f"{d.day} {MONTHS_HI[m]}, {d.year}",
            _to_deva_digits(f"{d.day:02d}-{d.month:02d}-{d.year}"),
            _to_deva_digits(f"{d.day:02d}/{d.month:02d}/{d.year}"),
            _to_deva_digits(f"{d.day} {MONTHS_HI[m]} {d.year}"),
        ]
    elif lang == "hi-Latn":
        out += [
            f"{d.day} {MONTHS_EN[m]} {d.year}",
            f"{d.day} {MONTHS_EN[m].lower()} {d.year}",
            f"{d.day} {MONTHS_EN_ABBR[m]} {d.year}",
            f"{d.day} {MONTHS_HI_LATN[m]} {d.year}",
            f"{DAY_WORDS_HI_LATN[d.day - 1]} {MONTHS_HI_LATN[m]} {d.year}",
            f"{DAY_WORDS_HI_LATN[d.day - 1]} {MONTHS_EN[m].lower()} {d.year}",
        ]
    elif lang == "mr":
        out += [
            f"{d.day} {MONTHS_MR[m]} {d.year}",
            _to_deva_digits(f"{d.day:02d}/{d.month:02d}/{d.year}"),
            _to_deva_digits(f"{d.day} {MONTHS_MR[m]} {d.year}"),
        ]
    else:
        raise ValueError(f"unknown language {lang!r}")
    seen: set[str] = set()
    unique = []
    for item in out:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def all_date_variants(d: dt.date) -> list[str]:
    """Union of the formats of every language, longest first (for stripping dates from text)."""
    merged: dict[str, None] = {}
    for lang in ("en", "hi", "hi-Latn", "mr"):
        for item in date_variants(d, lang):
            merged[item] = None
    return sorted(merged, key=len, reverse=True)


def format_date(d: dt.date, lang: str, rng: random.Random) -> str:
    """One date string in a random format typical for `lang`. The numeric ISO-like dd-mm-yyyy
    forms are the most common; word forms and two-digit years are rarer."""
    variants = date_variants(d, lang)
    weights = [3.0 if i < 2 else 1.0 for i in range(len(variants))]
    return rng.choices(variants, weights=weights)[0]


def _ordinal(day: int) -> str:
    if 10 <= day % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"
