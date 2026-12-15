# ruff: noqa: E501
"""Deterministic fact extractor for case notes (English, Hindi Devanagari, Roman Hindi).

`extract(text)` reads a note and returns what it states:

    sections     set of (code, section), e.g. ("BNS", "303(2)"); section is lower-case, no spaces
    dates        set of datetime.date (every date written anywhere in the note)
    first_offence  "yes" (never convicted before) | "no" (convicted before) | "unknown"
    other_cases    "yes" (another case is pending) | "no" | "unknown"
    conflicts    names of signals whose clauses contradicted each other (reported as "unknown")

It is a rule extractor, not a model: it has to recover 100% of the facts the training templates
write (tests/test_verify_extract.py) and as much as possible of natural rewrites. It is built to
be strict: when the text is ambiguous the answer is "unknown" or a missing fact, never a guess, so
the round-trip check (rihai.verify.roundtrip) errs on the side of dropping a rewritten row.

What it understands:
  * dates: 14-03-2024, 14/03/2024, 14.03.2024, 14/3/24, 2024-03-14, 14 March 2024, 14th March 2024,
    14th of March, 2024, March 14, 2024, 14 Mar 2024, Devanagari digits and month names
    (14 मार्च 2024, १४/०३/२०२४), Roman Hindi months (14 janvari 2024) and spelled-out days
    ("chaudah march 2024", "चौदह मार्च 2024", "fourteenth March 2024")
  * sections: a list after a section keyword (section, sections, sec., u/s, धारा, dhara, कलम ...)
    or next to a code name (BNS 303(2), 379 IPC); the code comes from the adjacent code name
    (BNS, IPC, Bharatiya Nyaya Sanhita, Indian Penal Code, Bharatiya Dand Sanhita, the Devanagari
    names); sections of BNSS / CrPC / other Acts are ignored
  * the two yes/no signals, with keyword rules for the three scripts (see the _first_* and
    _pending_* functions)
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- normalisation

_NUKTA = "़"
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def normalise(text: str) -> str:
    """Lower-case, every script's digits to ASCII, nukta removed, chandrabindu to anusvara."""
    out = []
    for ch in text:
        if ch.isdigit() and not ch.isascii():
            try:
                ch = str(unicodedata.digit(ch))
            except ValueError:
                pass
        out.append(ch)
    s = "".join(out).translate(_APOSTROPHES)
    s = unicodedata.normalize("NFD", s)
    s = s.replace(_NUKTA, "").replace("ँ", "ं")
    s = unicodedata.normalize("NFC", s)
    return s.lower()


def _n(items: str | list[str] | tuple[str, ...]) -> list[str]:
    seq = items.split() if isinstance(items, str) else list(items)
    return [normalise(i) for i in seq]


# --------------------------------------------------------------------------- dates

_MONTHS: dict[int, list[str]] = {
    1: _n("january jan janvari janwari janavari जनवरी जानेवारी"),
    2: _n("february feb farvari farwari faravari fervari फरवरी फेब्रुवारी"),
    3: _n("march mar मार्च"),
    4: _n("april apr aprail अप्रैल अप्रेल एप्रिल"),
    5: _n("may mai mei मई मे"),
    6: _n("june jun joon जून"),
    7: _n("july jul julai julaai जुलाई जुलै"),
    8: _n("august aug agast agust अगस्त ऑगस्ट"),
    9: _n("september sept sep sitambar sitamber सितंबर सितम्बर सप्टेंबर"),
    10: _n("october oct aktoobar aktubar अक्टूबर अक्तूबर ऑक्टोबर"),
    11: _n("november nov navambar navamber nawambar नवंबर नवम्बर नोव्हेंबर"),
    12: _n("december dec disambar disamber दिसंबर दिसम्बर डिसेंबर"),
}
_MONTH_NUM = {name: num for num, names in _MONTHS.items() for name in names}

_DAY_WORDS: dict[int, list[str]] = {
    1: _n("ek pehli pahli first एक पहली पहला"),
    2: _n("do doosri dusri second दो दूसरी"),
    3: _n("teen teesri third तीन तीसरी"),
    4: _n("char chaar chauth fourth चार चौथी"),
    5: _n("paanch panch fifth पाँच पांच पाचवीं"),
    6: _n("chhah chhe chhey chhah che sixth छह छः छ: छे"),
    7: _n("saat sat seventh सात"),
    8: _n("aath eight eighth आठ"),
    9: _n("nau nao ninth नौ"),
    10: _n("das tenth दस"),
    11: _n("gyarah gyaarah eleventh ग्यारह"),
    12: _n("barah baarah twelfth बारह"),
    13: _n("terah tera thirteenth तेरह"),
    14: _n("chaudah chaudaha fourteenth चौदह"),
    15: _n("pandrah pandraah fifteenth पंद्रह पन्द्रह"),
    16: _n("solah solaah sixteenth सोलह"),
    17: _n("satrah sattrah seventeenth सत्रह"),
    18: _n("atharah athaarah eighteenth अठारह"),
    19: _n("unnis unnees nineteenth उन्नीस"),
    20: _n("bees twentieth बीस"),
    21: _n("ikkis ikkees twenty-first इक्कीस"),
    22: _n("baais bayis twenty-second बाईस"),
    23: _n("teis teyis twenty-third तेईस"),
    24: _n("chaubis chaubees twenty-fourth चौबीस"),
    25: _n("pachchis pachis pachchees twenty-fifth पच्चीस"),
    26: _n("chhabbis chhabis twenty-sixth छब्बीस"),
    27: _n("sattais sattaees twenty-seventh सत्ताईस"),
    28: _n("atthais athais atthaees twenty-eighth अट्ठाईस अठाईस"),
    29: _n("untis unatis twenty-ninth उनतीस"),
    30: _n("tees thirtieth तीस"),
    31: _n("iktis ikatis thirty-first इकतीस"),
}
_DAY_WORD_NUM = {w: d for d, ws in _DAY_WORDS.items() for w in ws}


def _alt(words: list[str]) -> str:
    return "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))


_AMBIGUOUS_MONTHS = {"mai", "mei", "मे"}
_MON = rf"(?<![a-z])({_alt(list(_MONTH_NUM))})(?![a-z])\.?"
_ISO_RE = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_NUM_RE = re.compile(r"(?<!\d)(\d{1,2})([-/.])(\d{1,2})\2(\d{4}|\d{2})(?!\d)")
_DMY_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?[\s-]*(?:day\s+)?(?:of\s+)?{_MON}[,\s-]*(\d{{4}})(?!\d)"
)
# "14 March 24", "14-Mar-24": a two-digit year. Months that double as everyday words in Roman
# Hindi or Marathi ("mai" = in, "मे") are left out so "3 mai 12 log" is not read as a date.
_MON_NO_AMBIG = _alt([m for m in _MONTH_NUM if m not in _AMBIGUOUS_MONTHS])
_DMY2_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?[\s-]*(?:day\s+)?(?:of\s+)?"
    rf"(?<![a-z])({_MON_NO_AMBIG})(?![a-z])\.?[,\s-]*(\d{{2}})(?!\d)"
)
_MDY_RE = re.compile(rf"{_MON}\s*(\d{{1,2}})(?:st|nd|rd|th)?,?\s*(\d{{4}})(?!\d)")
_SPELLED_RE = re.compile(
    rf"(?<![a-z-])({_alt(list(_DAY_WORD_NUM))})\s+(?:of\s+)?{_MON},?\s*(\d{{4}})(?!\d)"
)


def _mk(year: int, month: int, day: int) -> dt.date | None:
    if not 1900 <= year <= 2100:
        return None
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


_TAG_LETTERS = "bcdfghjklmnpqrstvwxz"  # no vowels, so a tag never reads as a month or day word


def date_tag(index: int) -> str:
    """Placeholder word for the index-th date found (letters only: never a section or a date)."""
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, len(_TAG_LETTERS))
        letters = _TAG_LETTERS[rest] + letters
    return f"qqx{letters}qq"


def _collect(
    pattern: re.Pattern[str],
    text: str,
    build,
    found: set[dt.date],
    tags: dict[str, dt.date] | None = None,
) -> str:
    def repl(m: re.Match[str]) -> str:
        d = build(m)
        if d is None:
            return m.group(0)
        found.add(d)
        if tags is not None:
            key = date_tag(len(tags))
            tags[key] = d
            return f" {key} "
        return " " * len(m.group(0))

    return pattern.sub(repl, text)


def _find_dates(
    text: str, tags: dict[str, dt.date] | None = None
) -> tuple[set[dt.date], str]:
    """(dates, text with every recognised date blanked out). `text` must be normalised.

    With `tags` (an empty dict), each date is replaced by a placeholder word (date_tag) instead of
    blanks and the dict maps placeholder to date, so a caller can tell where each date was written.
    """
    found: set[dt.date] = set()
    text = _collect(_ISO_RE, text, lambda m: _mk(int(m[1]), int(m[2]), int(m[3])), found, tags)

    def num(m: re.Match[str]) -> dt.date | None:
        year = int(m[4])
        if len(m[4]) == 2:
            year += 2000
        return _mk(year, int(m[3]), int(m[1]))

    text = _collect(_NUM_RE, text, num, found, tags)
    text = _collect(
        _DMY_RE, text, lambda m: _mk(int(m[3]), _MONTH_NUM[m[2]], int(m[1])), found, tags
    )
    text = _collect(
        _MDY_RE, text, lambda m: _mk(int(m[3]), _MONTH_NUM[m[1]], int(m[2])), found, tags
    )
    text = _collect(
        _SPELLED_RE,
        text,
        lambda m: _mk(int(m[3]), _MONTH_NUM[m[2]], _DAY_WORD_NUM[m[1]]),
        found,
        tags,
    )
    text = _collect(
        _DMY2_RE, text, lambda m: _mk(2000 + int(m[3]), _MONTH_NUM[m[2]], int(m[1])), found, tags
    )
    return found, text


# --------------------------------------------------------------------------- sections and codes

_CODE_PATTERNS: tuple[tuple[str, str], ...] = (
    # procedural / other statutes first, so that they win over the substring "sanhita"
    (
        "OTHER",
        r"(?<![a-z])bnss(?![a-z])|nagarik\s+suraksha|(?<![a-z])crpc(?![a-z])|cr\.\s?p\.\s?c"
        r"|criminal\s+procedure|नागरिक\s+सुरक्षा|दंड\s+प्रक्रिया|(?<![a-z])ndps(?![a-z])"
        r"|(?<![a-z])pocso(?![a-z])|(?<![a-z])arms\s+act|(?<![a-z])uapa(?![a-z])",
    ),
    (
        "BNS",
        r"(?<![a-z])bns(?![a-z])|(?<![a-z])b\.n\.s|nyaya?\s+(?:sanhita|samhita)"
        # संहित also matches the Marathi inflected "न्याय संहितेच्या"
        r"|nyay\s+(?:sanhita|samhita)|न्याय\s+संहित|बी\.?\s?एन\.?\s?एस",
    ),
    (
        "IPC",
        r"(?<![a-z])ipc(?![a-z])|(?<![a-z])i\.p\.c|indian\s+penal\s+code|dand\s+(?:sanhita|samhita)"
        # Marathi: "दंड संहितेच्या", "आयपीसी"
        r"|दंड\s+संहित|आई\.?\s?पी\.?\s?सी|आय\.?\s?पी\.?\s?सी",
    ),
)
_CODE_RES = tuple((label, re.compile(p)) for label, p in _CODE_PATTERNS)

_KW = r"(?:sections?|secs?\.?|ss?\.|u/s|धारा(?:ओं|एं)?|dhara|dhaara|dhra|dhaaraa|kalam|कलम(?:े|ां)?)"
# A section token: 1-3 digits, optional single letter, optional (sub)clauses. Not a year, not a
# duration, not part of a longer number or word.
_DEVA_LETTER = r"(?:[कखगघ]|ए|बी|सी|डी)"
_DEVA_TO_LATIN = {"क": "a", "ख": "b", "ग": "c", "घ": "d", "ए": "a", "बी": "b", "सी": "c", "डी": "d"}
_SUB = rf"(?:\s?\(\s?(?:\d{{1,2}}|[a-z]|[ivx]{{2,4}}|{_DEVA_LETTER})\s?\))"
_TOK = (
    rf"\d{{1,3}}[a-z]?{_SUB}*(?![a-z0-9])"
    r"(?!\s*(?:years?|yrs?|months?|days?|saal|sal|varsh|वर्ष|साल|महीने|दिन|din|mahine)(?![a-z]))"
)
_TOK_STRICT = rf"(?:\d{{2,3}}[a-z]?{_SUB}*|\d{{1,3}}[a-z]?{_SUB}+)(?![a-z0-9])"
_JOINWORD = r"(?:and|aur|aor|our|और|तथा|एवं|आणि|व)"
_JOIN = rf"\s*(?:[,;/&]\s*(?:(?<!\S){_JOINWORD}(?!\S)\s*)?|(?<!\S){_JOINWORD}(?!\S)|(?<!\S)r/w(?!\S))\s*"
_LIST = rf"{_TOK}(?:{_JOIN}(?:{_KW}\s*[:\-]?\s*)?{_TOK})*"
_LIST_STRICT = rf"{_TOK_STRICT}(?:{_JOIN}{_TOK_STRICT})*"
_KW_LIST_RE = re.compile(rf"(?<![a-z]){_KW}\s*[:\-]?\s*(?:nos?\.?\s*)?({_LIST})")
_CODE_FIRST_RE = re.compile(
    rf"(?<![a-z])(bns|ipc)(?![a-z])[\s:,\-]{{1,3}}(?:{_KW}\s*[:\-]?\s*)?({_LIST_STRICT})"
)
_TOKEN_FIRST_RE = re.compile(rf"(?<![\d/.\-])({_LIST_STRICT})[\s(]{{0,2}}(bns|ipc)(?![a-z])")
_TOKEN_CORE_RE = re.compile(rf"\d{{1,3}}[a-z]?{_SUB}*")
_GAP_RE = re.compile(
    r"(?:\s|[,:;()\-.]|of|the|under|in|ke|ki|ka|ko|mein|me|के|की|का|को|में|अंतर्गत|antargat|tahat|तहत|lagi|लगी)*"
)
_MAX_GAP = 30


def _canon_token(tok: str) -> str:
    """'125 (क)' -> '125(a)': spaces removed, a Devanagari sub-clause letter written in Latin."""
    tok = re.sub(r"\s+", "", tok)
    return re.sub(
        r"\(([^()]+)\)", lambda m: f"({_DEVA_TO_LATIN.get(m[1], m[1])})", tok
    )


def normalise_section(section: str) -> str:
    """'303 (2)' and '303(2)' and '304B' -> '303(2)', '304b' (lower-case, no spaces)."""
    return re.sub(r"\s+", "", normalise(section))


def _code_mentions(text: str) -> list[tuple[int, int, str]]:
    found: list[tuple[int, int, str]] = []
    for label, rx in _CODE_RES:
        for m in rx.finditer(text):
            if m.end() > m.start():
                found.append((m.start(), m.end(), label))
    found.sort()
    return found


def _adjacent_code(
    text: str, mentions: list[tuple[int, int, str]], start: int, end: int
) -> str | None:
    """Code named just after the section list (OTHER wins), else just before it."""
    for ms, _me, label in mentions:
        if ms >= end and ms - end <= _MAX_GAP and _GAP_RE.fullmatch(text[end:ms]):
            if label == "OTHER":
                return "OTHER"
            break
    for _ms, me, label in reversed(mentions):
        if me <= start and start - me <= _MAX_GAP and _GAP_RE.fullmatch(text[me:start]):
            return label
    for ms, _me, label in mentions:
        if ms >= end and ms - end <= _MAX_GAP and _GAP_RE.fullmatch(text[end:ms]):
            return label
    return None


def _find_sections(text: str) -> set[tuple[str, str]]:
    mentions = _code_mentions(text)
    codes_in_text = {label for _, _, label in mentions if label in ("BNS", "IPC")}
    has_other = any(label == "OTHER" for _, _, label in mentions)
    pairs: set[tuple[str, str]] = set()

    def tokens(list_text: str) -> list[str]:
        return [_canon_token(t) for t in _TOKEN_CORE_RE.findall(list_text)]

    def add(code: str | None, toks: list[str], start: int, end: int) -> None:
        if code is None:
            if len(codes_in_text) == 1:
                code = next(iter(codes_in_text))
            else:
                near = [
                    (min(abs(ms - end), abs(start - me)), label)
                    for ms, me, label in mentions
                    if label in ("BNS", "IPC")
                ]
                code = min(near)[1] if near else "?"
        if code == "OTHER":
            return
        for t in toks:
            if (
                t == "479"
                and has_other
                and code in ("?", "BNS", "IPC")
                and not _near_bnsipc(mentions, start, end)
            ):
                continue  # "Section 479" of the BNSS mentioned in prose
            pairs.add((code, t))

    for m in _KW_LIST_RE.finditer(text):
        start, end = m.start(), m.end(1)
        add(_adjacent_code(text, mentions, start, end), tokens(m.group(1)), start, end)
    for m in _CODE_FIRST_RE.finditer(text):
        add(m.group(1).upper(), tokens(m.group(2)), m.start(), m.end())
    for m in _TOKEN_FIRST_RE.finditer(text):
        add(m.group(2).upper(), tokens(m.group(1)), m.start(), m.end())
    return pairs


def _near_bnsipc(mentions: list[tuple[int, int, str]], start: int, end: int) -> bool:
    return any(
        label in ("BNS", "IPC") and (0 <= ms - end <= _MAX_GAP or 0 <= start - me <= _MAX_GAP)
        for ms, me, label in mentions
    )


# --------------------------------------------------------------------------- yes/no signals

_CLAUSE_SPLIT = re.compile(
    r"[.।;!\n,()\[\]]+|(?<!\S)(?:and|but|while|whereas|however|lekin|magar|jabki|parantu|लेकिन|मगर|परंतु|जबकि)(?!\S)"
)
_TOKEN_RE = re.compile(r"[^\s:;/\"\-]+")

# "न ही" / "na hi" ("and not even ...") is one negation that reaches further than a plain "nahi".
_NA_HI_RE = re.compile(r"(?<!\S)(?:न|na)\s+(?:ही|hi)(?!\S)")
_NA_HI = "nahi_hi"
# "(pending)", "(First Offence)": a short English gloss inside brackets belongs to its clause.
_GLOSS_RE = re.compile(r"\(\s*([a-z][a-z'\-]*(?: [a-z][a-z'\-]*){0,2})\s*\)")

_NEG = set(
    _n(
        "no not never nil none neither nor without nahi nahin nhi nai nahee na न नहीं नही नहि ना "
        "nothing nobody शून्य shunya "
        # Marathi (also the "नस-" forms: "प्रलंबित नसल्याचे", "शिक्षा झालेली नसलेला")
        "नाही नाहीत नव्हता नव्हती नव्हते नसल्याचे नसल्याने नसल्याची नसल्याचा नसून नसलेला नसलेली "
        "नसलेले नसते नसतो"
    )
    + [_NA_HI]
)
_YES_WORDS = set(_n("yes haan han ha हाँ हां हा हाँ y होय"))
_AUX = set(_n("hai है he h is was tha था hain हैं hua हुआ आहे आहेत होता होती होते"))
# A statement that something is "not mentioned" says nothing about the fact itself.
_MENTION_STEMS = tuple(_n("उल्लेख उल्लिखित ullekh mention specified नमूद माहिती माहीत"))


def _says_not_mentioned(toks: list[str]) -> bool:
    return any(
        t.startswith(_MENTION_STEMS) and any(_is_neg(u) for u in toks[max(0, i - 2) : i + 3])
        for i, t in enumerate(toks)
    )


def _is_neg(tok: str) -> bool:
    return tok in _NEG or tok.endswith("n't")


def _reach(tok: str, base: int) -> int:
    return base + 3 if tok == _NA_HI else base


def _tok_spans(s: str) -> list[tuple[str, int, int]]:
    out = []
    for m in _TOKEN_RE.finditer(s):
        t = m.group(0).strip("'.")
        if t:
            out.append((t, m.start(), m.end()))
    return out


def _toks(s: str) -> list[str]:
    return [t for t, _a, _b in _tok_spans(s)]


_CONV_STEMS = tuple(
    _n(
        "convict sentenc punished saza sazaa sajaa saja doshi doshsiddh dosh सजा दोष दोषी दोषसिद्ध "
        "दंडित सजायाफ्ता शिक्षा"
    )
)
_NOT_CONV_STEMS = tuple(_n("दोषमुक्त doshmukt acquit"))
_TEMPORAL = set(
    _n(
        "previous previously prior earlier before once ever never past pehle pahle pehele pahele "
        "kabhi kabi purv poorv pichhle pichhli pichli pichle पहले पूर्व कभी पिछले पिछली बार चुकी चुका "
        "चुके baar bar chuki "
        "chuka chuke "
        # Marathi. Not bare आधी / पूर्वी: in Hindi they mean "half" (आधी सजा, the core wording of
        # Section 479) and "eastern" (पूर्वी दिल्ली).
        "पूर्वीचा पूर्वीची पूर्वीचे यापूर्वी याआधी कधी कधीही एकदा"
    )
)
_RECORD_WORDS = set(
    _n("record history antecedents antecedent रिकॉर्ड रिकार्ड इतिहास पूर्ववृत्त पूर्ववृत्ति")
)
_RECORD_MODS = set(_n("criminal previous prior past आपराधिक पुराना पूर्व पिछला"))

# "first case" / "pehla case" / "पहला मामला" is NOT read as "never convicted": Section 479 asks
# about earlier convictions, and "first case" is about cases (it can sit next to "another case is
# pending"). A rewrite that only says "first case" leaves the signal unknown and is dropped.
_FIRST_PHRASE = re.compile(
    r"first[- ]?time|first[- ]offen[cs]e|first[- ]offender|first[- ]timer"
    r"|p[ae]he?l(?:a|i|ee)\s+(?:apra?a?dh|apara?a?dh|jurm|offen[cs]e|baar|bar|dafa)"
    r"|पहला\s+अपराध|पहली\s+(?:बार|दफा)"
    r"|प्रथम\s+(?:अपराध|बार|दफा)"
    # Marathi
    r"|पहिल्यांदाच|प्रथमच|(?:पहिला|प्रथम)\s+गुन्हा"
)
# words that may sit between a first-offence phrase and its negation: "pehli baar ka aparadhi nahi"
_PARTICLES = set(_n("का की के ka ki ke the a an of"))
_OFFENDER_WORDS = set(
    _n("अपराधी aparadhi apradhi offender mujrim मुजरिम आरोपी accused गुन्हेगार")
)


def _is_conv(tok: str) -> bool:
    if tok in ("punishment", "punishments") or tok.startswith(_NOT_CONV_STEMS):
        return False
    return tok.startswith(_CONV_STEMS)


def _first_votes(s: str, pending: set[str]) -> set[str]:
    """Votes on "never convicted before" (yes) / "convicted before" (no) from one clause."""
    votes: set[str] = set()
    spans = _tok_spans(s)
    toks = [t for t, _a, _b in spans]
    consumed: set[int] = set()  # tokens already explained by a first-offence phrase
    for m in _FIRST_PHRASE.finditer(s):
        consumed.update(i for i, (_t, a, b) in enumerate(spans) if a < m.end() and b > m.start())
        head = [i for i, (_t, _a, b) in enumerate(spans) if b <= m.start()]
        rest = [i for i, (t, a, _b) in enumerate(spans) if a >= m.end() and t not in _AUX]
        k = 0
        while k < len(rest) and toks[rest[k]] in _PARTICLES:
            k += 1
        if k < len(rest) and toks[rest[k]] in _OFFENDER_WORDS:
            k += 1
        rest = rest[k:]
        if rest and _is_conv(toks[rest[0]]):
            # "first time sentenced (no earlier sentence)": the phrase is ambiguous, say nothing
            consumed.add(rest[0])
            if len(rest) > 1 and _is_neg(toks[rest[1]]):
                consumed.add(rest[1])
            continue
        if rest and _is_neg(toks[rest[0]]):
            votes.add("no")
            consumed.add(rest[0])
        elif rest and toks[rest[0]] in _YES_WORDS:
            votes.add("yes")
        elif any(_is_neg(toks[i]) for i in head[-3:]):
            votes.add("no")
            consumed.update(i for i in head[-3:] if _is_neg(toks[i]))
        else:
            votes.add("yes")
    live = [(i, t) for i, t in enumerate(toks) if i not in consumed]
    conv_idx = [i for i, t in live if _is_conv(t)]
    if conv_idx and any(t in _TEMPORAL for _i, t in live):
        negated = any(
            _is_neg(t) and any(abs(i - j) <= _reach(t, 6) for j in conv_idx) for i, t in live
        )
        votes.add("yes" if negated else "no")
    if re.search(r"clean\s+(?:record|history|antecedents|slate)", s):
        votes.add("yes")
    if re.search(r"repeat\s+offender|habitual\s+offender|history[- ]?sheet", s):
        votes.add("no")
    # Weakest evidence last: a bare "criminal record" label next to a no / nil. It never overrules an
    # explicit statement in the same clause, a heading ("Criminal record:" alone), or a clause that
    # is really about pending cases ("Criminal antecedents: no other cases pending").
    if not votes and not consumed and not pending and not s.rstrip().endswith(":"):
        rec_idx = [i for i, t in live if t in _RECORD_WORDS]
        if rec_idx:
            has_mod = any(t in _RECORD_MODS for _i, t in live)
            antecedents = any("antecedent" in toks[i] for i in rec_idx)
            negated = any(_is_neg(t) and any(abs(i - j) <= 3 for j in rec_idx) for i, t in live)
            if negated and (has_mod or antecedents):
                votes.add("yes")
            elif not negated and has_mod:
                votes.add("no")
    return votes


_OTHER_WORDS = set(
    _n(
        "other another second additional further more doosra dusra doosri dusri doosre dusre "
        "दूसरा दूसरी दूसरे दुसरा anya अन्य अतिरिक्त द्वितीय "
        # Marathi
        "इतर दुसरी दुसरे"
    )
)
_OTHER_AMBIG = set(_n("aur aor our और"))
_CASE_WORDS = set(
    _n(
        "case cases kes kaes mukadma mukadme mukaddama muqadma mukdma mamla mamle fir firs "
        "proceedings केस मामला मामले मामलों मुकदमा मुकदमे मुकदमों मुकद्दमा मुकद्दमे प्रकरण खटला "
        # Marathi
        "खटले खटल्या खटल्यांमध्ये प्रकरणे गुन्हा गुन्हे"
    )
)
_PENDING_WORDS = set(
    _n(
        "pending lambit लंबित प्रलंबित पेंडिंग going running ongoing chalu चालू "
        "vicharadhin vichaardhin विचाराधीन"
    )
)
_CHAL = set(_n("chal chaal चल"))
_RAHA = set(_n("raha rahi rahe rha रहा रही रहे"))


def _pending_votes(toks: list[str]) -> set[str]:
    case_idx = [i for i, t in enumerate(toks) if t in _CASE_WORDS]
    if not case_idx:
        return set()
    has_other = any(t in _OTHER_WORDS for t in toks) or any(
        t in _OTHER_AMBIG and any(0 < j - i <= 2 for j in case_idx) for i, t in enumerate(toks)
    )
    if not has_other:
        # "Pending cases: koi nahi", "no pending cases": only a negated pending case counts
        for i, t in enumerate(toks):
            if t in _PENDING_WORDS and any(abs(i - j) <= 1 for j in case_idx):
                if any(_is_neg(u) for u in toks[max(0, i - 3) : i + 4]):
                    return {"no"}
        return set()
    pending = any(t in _PENDING_WORDS for t in toks) or any(
        t in _CHAL and i + 1 < len(toks) and toks[i + 1] in _RAHA for i, t in enumerate(toks)
    )
    negated = any(
        _is_neg(t) and any(abs(i - j) <= _reach(t, 4) for j in case_idx)
        for i, t in enumerate(toks)
    )
    if negated:
        return {"no"}
    if pending:
        return {"yes"}
    last = max(case_idx)
    after = [t for t in toks[last + 1 :] if t not in _AUX]
    if after and after[0] in _YES_WORDS:
        return {"yes"}
    return set()


_QMARK = "qmark"
_FLIP = {"yes": "no", "no": "yes"}


def _merge_gloss(m: re.Match[str]) -> str:
    gloss = m[1]
    # "nil (first offence)" and "(not a first offence)" keep their brackets: the bracket is the
    # boundary between a value and its reading
    if _FIRST_PHRASE.search(gloss) or any(_is_neg(t) for t in _toks(gloss)):
        return m[0]
    return f" {gloss} "


def _prepare_signal_text(masked: str) -> str:
    s = _GLOSS_RE.sub(_merge_gloss, masked)
    s = _NA_HI_RE.sub(_NA_HI, s)
    return s.replace("?", f" {_QMARK}.")


def _signals(masked: str) -> tuple[str, str, list[str]]:
    first: set[str] = set()
    pending: set[str] = set()
    clauses = [c for c in _CLAUSE_SPLIT.split(_prepare_signal_text(masked)) if c and c.strip()]
    for n, clause in enumerate(clauses):
        toks = _toks(clause)
        question = bool(toks) and toks[-1] == _QMARK
        if question:
            toks = toks[:-1]
            clause = clause.rsplit(_QMARK, 1)[0]
        if _says_not_mentioned(toks):
            continue
        pend = _pending_votes(toks)
        found_first = _first_votes(clause, pend)
        if question:
            # "Is this a first offence? No (...)": the answer in the next clause settles the sign
            answer = _toks(clauses[n + 1]) if n + 1 < len(clauses) else []
            head = answer[0] if answer else ""
            if _is_neg(head):
                found_first = {_FLIP[v] for v in found_first}
                pend = {_FLIP[v] for v in pend}
            elif head not in _YES_WORDS:
                continue
        first |= found_first
        pending |= pend
    conflicts = []

    def resolve(votes: set[str], name: str) -> str:
        if votes == {"yes"}:
            return "yes"
        if votes == {"no"}:
            return "no"
        if votes:
            conflicts.append(name)
        return "unknown"

    return resolve(first, "first_offence"), resolve(pending, "other_cases"), conflicts


# --------------------------------------------------------------------------- public API


@dataclass(frozen=True)
class Extracted:
    sections: frozenset[tuple[str, str]] = frozenset()
    dates: frozenset[dt.date] = frozenset()
    first_offence: str = "unknown"  # yes = never convicted before, no = convicted before
    other_cases: str = "unknown"  # yes = another case is pending
    conflicts: tuple[str, ...] = field(default_factory=tuple)


_MARKUP_RE = re.compile(r"[*`#]+")
_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*\d{1,2}[.)][ \t]+")
_MAX_PAREN_RE = re.compile(r"\([^()]*(?:अधिकतम|maximum|max\b|adhiktam)[^()]*\)")


def _strip_layout(norm: str) -> str:
    """Remove layout that is not content: markdown bold/bullets, "1." list numbers (they look like
    section numbers) and "(maximum punishment: 2 years)" notes that break a list of sections."""
    norm = _MARKUP_RE.sub("", norm)
    norm = _LIST_MARKER_RE.sub("", norm)
    return _MAX_PAREN_RE.sub(" ", norm)


def extract(text: str) -> Extracted:
    """Facts stated in a case note (any of en / hi / hi-Latn, or a mix)."""
    norm = _strip_layout(normalise(text))
    dates, masked = _find_dates(norm)
    sections = _find_sections(masked)
    first, pending, conflicts = _signals(masked)
    return Extracted(
        sections=frozenset(sections),
        dates=frozenset(dates),
        first_offence=first,
        other_cases=pending,
        conflicts=tuple(conflicts),
    )


_NOTE_RE = re.compile(r"case\s+note\s*:\s*", re.IGNORECASE)
_JSON_TAIL_RE = re.compile(r"\n*\s*json\s*:\s*$", re.IGNORECASE)


def note_text(prompt: str) -> str:
    """The case note inside a full model prompt (rihai.gen.prompt.build_prompt layout).

    The instruction block of the prompt talks about convictions, pending cases and "Section 479"
    itself, so extraction must run on the note only. If the "Case note:" marker is missing (the
    platform rewrote the wrapper) the whole text is returned.
    """
    matches = list(_NOTE_RE.finditer(prompt))
    if not matches:
        return prompt
    body = prompt[matches[-1].end() :]
    return _JSON_TAIL_RE.sub("", body).strip()
