"""Build the v5 SFT training file (data/night/train_v5.jsonl).

Recipe (from the dry run research/overcaution/a7_v5_dryrun.py, copied here so the build does not
depend on research/):

  * every template row (data/main/train.jsonl note), 10,500 rows;
  * one rewrite per record, chosen in the order R4, R2, P4, P2:
      R4  note of data/night/train_v4.jsonl (kept by the v4 build)
      R2  note of data/main/train_final_v2.jsonl (kept by the v2 build)
      P4 / P2  repaired v4 / v2 rewrite: the offending line or sentence is cut out and the full
               round-trip check is re-run (see repair())
    Every rewrite candidate must pass EXT_META / ABSENCE_META (no absence meta) and LEAK_NEG (a
    null flag that the note talks about in negated words), the round-trip check and the date-role
    check (a unit about custody / arrest carries no date when custody_start is null, else only
    custody_start; a unit about the reference date / today carries reference_date, see
    date_role_bad());
  * the Marathi rows of data/night/train_v2_mr.jsonl (row index 10,500 onward) minus the rows
    whose note shares a word 13-gram with an eval note (same check as scripts/dpo_build.py,
    eval list extended with messy2 and messy3).

Schema of every row is the one used by the earlier uploads: {"prompt": build_prompt(note),
"completion": <gold completion string>}. Rows are shuffled with random.Random("rihai-v5:479")
after being assembled in this order: per record template row then its rewrite row, then the
Marathi rows.

Every assert below fails the build; nothing is adjusted to make a count fit.

Outputs: data/night/train_v5.jsonl, data/night/build_summary_v5.json

Run: uv run --offline python scripts/build_v5.py
"""

# ruff: noqa: E501
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from rihai.gen.prompt import build_prompt
from rihai.schema import CaseRecord
from rihai.verify.dedup import compare
from rihai.verify.extract import _find_dates, _strip_layout, extract, normalise
from rihai.verify.roundtrip import check

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "night"
OUT_FILE = OUT_DIR / "train_v5.jsonl"
SUMMARY_FILE = OUT_DIR / "build_summary_v5.json"
SHUFFLE_SEED = "rihai-v5:479"

PROMPT_MARK = "Case note:\n"
PROMPT_END = "\n\nJSON:"

# Counts of the build without the date-role check (the dry run, research/overcaution/v5_counts.json).
EXPECT_BEFORE = {"T": 10500, "R4": 9075, "R2": 561, "P4": 378, "P2": 68}
EXPECT_BEFORE_REWRITES = 10082
EXPECT_BEFORE_TOTAL = 22820
# Expected counts of this build (with the date-role check).
EXPECT = {"T": 10500, "R4": 8781, "R2": 600, "P4": 569, "P2": 105}
EXPECT_REWRITES = 10055
EXPECT_MR_KEPT = 2241
EXPECT_MR_LEAKS = 3
EXPECT_MR_FINAL = 2238
EXPECT_TOTAL = 22793
INSUFF_TARGET = 0.20
INSUFF_TOL = 0.02

# Eval files for the 13-gram leak check. The first seven are the scripts/dpo_build.py list.
EVAL_FILES = [
    "data/bench_messy/messy.jsonl",
    "data/bench_dev/dev_mr.jsonl",
    "bench_frozen/dev.jsonl",
    "bench_frozen/core.jsonl",
    "bench_frozen/marathi.jsonl",
    "bench_frozen/trackb.jsonl",
    "bench_frozen/counterfactual.jsonl",
    "data/bench_messy2/messy2.jsonl",
    "data/bench_messy3/messy3.jsonl",
]

# ---------- filters (copied from the dry run and scripts/main_run.py) ----------

# Absence meta of the v2 build (scripts/main_run.py ABSENCE_META).
ABSENCE_META = re.compile(
    r"not (?:been )?(?:mentioned|stated|specified|recorded|known|given|provided|available|clear)"
    r"|no (?:mention|information|info|details?|record)"
    r"|does(?:n't| not) (?:mention|say|state|specify)|\bunknown\b|\bunclear\b|\bN/A\b"
    r"|उल्लेख नही|ज़?जिक्र नही|ज़िक्र नही|जानकारी नही|नहीं दी गई|नहीं दिया गया|नहीं लिखा"
    r"|स्पष्ट नही|अज्ञात|ज्ञात नही|पता नही|अनुपलब्ध"
    r"|ullekh nahi|z?jikr nahi|zikr nahi|jaa?nkari nahi|nahi?n? (?:likha|diya|di gayi|bataya gaya)"
    r"|spasht nahi|pata nahi|maa?lo?o?m nahi|gyaat nahi|agyaat",
    re.I,
)

# Absence meta that ABSENCE_META misses (all seen in v2/v4 output).
EXT_META = re.compile(
    r"उल्लेखित\s+नही|उल्लिखित\s+नही|उल्लेख\s+नहीं|(?:नोट|रिपोर्ट)\s+में\s+(?:दर्ज\s+)?नही|"
    r"(?:कोई\s+)?जानकारी\s+(?:उपलब्ध|दर्ज)\s+नही|कोई\s+जानकारी\s+नही|कुछ\s+नहीं\s+(?:कहा|लिखा)|"
    r"(?:note|report)\s+(?:mein|me|main)\s+(?:darj\s+)?nahi|(?:koi\s+)?jaa?nkaa?ri\s+(?:upa?labdh|darj)\s+nahi|"
    r"zikr|jikr|kuch\s+nahi\s+kaha|ullikhit|ullekhit|"
    r"not\s+(?:verified|confirmed|on\s+(?:record|file))|no\s+(?:data|details)\b|"
    r"नमूद\s+नाही|उल्लेख\s+नाही|माहिती\s+(?:उपलब्ध\s+)?नाही|"
    r":\s*(?:दर्ज\s+नहीं|darj\s+nahi|N/?A|\u2014)\s*[।.]?\s*$",
    re.I | re.M,
)
NEG = re.compile(r"\b(?:no|not|never|nil|none|nahi|nahin|nhi)\b|नहीं|नही|कभी|नाही", re.I)
UNIT = re.compile(r"[^\n.।!?]+[.।!?]?")
SIG = {"first_time_offender": "first_offence", "other_pending_cases": "other_cases"}

# Broad topic lexicons for the two flag facts (research/overcaution/a1_null_rows.py).
FIRST_TOPIC = re.compile(
    r"convict|sentenc|punish|antecedent|record|history|histor|jail gaya|jail ja chuk|acquit|"
    r"saza|sazaa|saja|sajaa|doshi|aaropmukt|bari\b|purana|puraana|pichhl|pichl|pehle.{0,20}(case|kes|mamla|mukadma|muqadma)|"
    r"सज़ा|सजा|दोष|दंडित|बरी|आरोपमुक्त|दोषमुक्त|रिकॉर्ड|रिकार्ड|इतिहास|पुरान|पिछल|पूर्व\s*(अभिलेख|रिकॉर्ड|इतिहास|आपराधिक)|आपराधिक|first[- ]?(time|offen)|pehl[ai] (baar|bar|apradh)|पहली बार|पहला अपराध",
    re.I,
)
OTHER_TOPIC = re.compile(
    r"pending|other case|another case|second case|more case|other matter|other fir|"
    r"doosr|dusr|aur koi|koi aur|aur ek|ek aur|lambit|chal raha|chal rahe|chal rahi|"
    r"दूसर|दुसर|अन्य|और कोई|कोई और|एक और|लंबित|चल रह|विचाराधीन|पेंडिंग",
    re.I,
)
TOPIC = {"first_time_offender": FIRST_TOPIC, "other_pending_cases": OTHER_TOPIC}
MAXPUN = re.compile(r"max|adhiktam|अधिकतम|punishment\s*:|saal|varsh|वर्ष|years?", re.I)
ACQ = re.compile(r"acquit|discharg|बरी|आरोपमुक्त|\bbari\b|aaropmukt", re.I)

# Note shape (research/overcaution/a6_style_null.py).
FIELD_LINE = re.compile(r"(?m)^[^:\n]{2,40}:\s*\S")


def meta_bad(text: str, tpl: str) -> bool:
    return bool(
        (ABSENCE_META.search(text) and not ABSENCE_META.search(tpl)) or EXT_META.search(text)
    )


def leak_neg(text: str, rec: dict) -> bool:
    """A null flag whose topic is talked about in a negated sentence (old-case acquittal
    distractor sentences and max-punishment clauses excluded)."""
    for f, rx in TOPIC.items():
        if rec[f] is not None:
            continue
        for u in UNIT.findall(text):
            if rx.search(u) and NEG.search(u) and not MAXPUN.search(u) and not ACQ.search(u):
                return True
    return False


# ---------- date roles (review of 2026-11, research/overcaution/review/r4_dates.py, r6_ref.py) ----------

# Units: lines, sentences, and the pieces of a line split on '|' and ';'.
DUNIT = re.compile(r"[^\n.।!?;|]+[.।!?;|]?")
CUST_W = re.compile(
    r"custod|arrest|giraft|hirasat|hiraasat|गिरफ्त|हिरासत|अटक|pakad|पकड|detain|"
    r"jail (?:me|mein|main) band|जेल में बंद|se jail|से जेल|kaid|qaid|कैद|lock.?up",
    re.I,
)
# Words of another dated event (or of the note / reference date); a unit with one of these is not
# a plain custody unit.
OTHER_CORE = (
    r"bail|jamanat|zamanat|जमानत|ज़मानत|जामीन|remand|रिमांड|hearing|sunwai|सुनवाई|"
    r"chargesheet|charge sheet|आरोप ?पत्र|\bFIR\b|एफआईआर|एफ़आईआर|report|रिपोर्ट|"
    r"visit|mulakat|mulaqat|मुलाकात|मुलाक़ात"
)
REF_CORE = r"today|aaj|आज|आजची|reference"
OTHER_W = re.compile(OTHER_CORE + "|" + REF_CORE, re.I)

# Reference-date unit: the review's r6_ref.py rule (a superset of "reference / today word and no
# other-date word"): only a FIR or custody word takes a unit out, so a remand / bail / hearing date
# written as the reference date is caught as well.
REF_W = re.compile(
    r"today|\baaj\b|आज|reference|as on|note written|संदर्भ|sandarbh|note date",
    re.I,
)
REF_SKIP = re.compile(r"FIR|हिरासत|custody")


def unit_dates(u: str) -> set[dt.date]:
    return set(_find_dates(_strip_layout(normalise(u)), {})[0])


def date_role_bad(text: str, rec: dict) -> str | None:
    """'cust' / 'ref' when a unit of the note gives a date the wrong role, else None.

    cust: a custody / arrest unit (no other-date word) carries a date although custody_start is
    null, or a date other than custody_start.  ref: a reference-date / today unit carries a date but
    not reference_date."""
    cs = dt.date.fromisoformat(rec["custody_start"]) if rec["custody_start"] else None
    ref = dt.date.fromisoformat(rec["reference_date"])
    for u in DUNIT.findall(text):
        if CUST_W.search(u) and not OTHER_W.search(u):
            ds = unit_dates(u)
            if ds and (cs is None or any(d != cs for d in ds)):
                return "cust"
        if REF_W.search(u) and not REF_SKIP.search(u):
            ds = unit_dates(u)
            if ds and ref not in ds:
                return "ref"
    return None


def ok(text: str, s: dict, roles: bool = True) -> bool:
    if meta_bad(text, s["text"]) or leak_neg(text, s["record"]):
        return False
    if roles and date_role_bad(text, s["record"]):
        return False
    return check(
        CaseRecord.model_validate(s["record"]),
        text,
        lang=s["lang"],
        distractors=(s.get("meta") or {}).get("distractors"),
    ).ok


def repair(text: str, s: dict, roles: bool = True) -> str | None:
    """Cut every line / sentence that carries absence meta, a value for a null flag, or (roles) a
    date in the wrong role."""
    rec = s["record"]
    out_lines = []
    for line in text.split("\n"):
        units = UNIT.findall(line) or [line]
        keep = []
        for u in units:
            bad = bool(EXT_META.search(u) or ABSENCE_META.search(u) or leak_neg(u, rec))
            if not bad and roles:
                bad = date_role_bad(u, rec) is not None
            if not bad:
                ex = extract(u)
                bad = any(rec[f] is None and getattr(ex, SIG[f]) != "unknown" for f in SIG)
            if not bad:
                keep.append(u)
        if len(keep) == len(units):
            out_lines.append(line)
        elif keep and not re.match(r"^[^:]{2,40}:", line):
            out_lines.append("".join(keep).strip())
        # a 'Label: value' line with a bad unit is removed whole
    new = "\n".join(out_lines).strip()
    return new if new and new != text.strip() else None


# The review's detectors (research/overcaution/review/r4_dates.py and r6_ref.py), kept verbatim so
# the build can re-run them on its own output.
REV_CUST = re.compile(r"custod|arrest|giraft|hirasat|hiraasat|गिरफ्त|हिरासत|अटक|pakad|पकड|detain|jail (?:me|mein|main) band|जेल में बंद|se jail|से जेल|kaid|qaid|कैद|lock.?up", re.I)
REV_NOTCUST = re.compile(r"bail|jamanat|zamanat|जमानत|ज़मानत|जामीन|remand|रिमांड|hearing|sunwai|सुनवाई|chargesheet|charge sheet|आरोप ?पत्र|\bFIR\b|एफआईआर|एफ़आईआर|report|रिपोर्ट|visit|mulakat|mulaqat|मुलाकात|मुलाक़ात|today|aaj|आज|reference|as on|registered|darj|दर्ज", re.I)
REV_UNIT = re.compile(r"[^\n.।!?;|]+[.।!?;|]?")
REV_REF = re.compile(r"today|\baaj\b|आज|reference|as on|note written|संदर्भ|sandarbh", re.I)


def rev_cust_dates(note: str) -> set[dt.date]:
    out: set[dt.date] = set()
    for u in REV_UNIT.findall(note):
        if REV_CUST.search(u) and not REV_NOTCUST.search(u):
            out |= unit_dates(u)
    return out


def rev_ref_wrong(note: str, rec: dict) -> bool:
    want = dt.date.fromisoformat(rec["reference_date"])
    for u in REV_UNIT.findall(note):
        if REV_REF.search(u) and not re.search(r"FIR|हिरासत|custody", u):
            ds = unit_dates(u)
            if ds and want not in ds:
                return True
    return False


def style(text: str) -> str:
    n_field = len(FIELD_LINE.findall(text))
    return "form" if n_field >= 3 else ("narr" if n_field == 0 else "mixed")


# ---------- loading ----------


def load(rel: str) -> list[dict]:
    with (ROOT / rel).open(encoding="utf-8") as h:
        return [json.loads(x) for x in h if x.strip()]


def note_of(prompt: str) -> str:
    return prompt.split(PROMPT_MARK, 1)[1].rsplit(PROMPT_END, 1)[0]


def rewritten_note(row: dict, source_note: str) -> tuple[str | None, str]:
    """(note text or None, kind) of a returned Adaption row (scripts/analyse_probe.py)."""
    for col in ("enhanced_completion", "enhanced_prompt"):
        value = row.get(col)
        if isinstance(value, str) and value.strip():
            text = value
            break
    else:
        return None, "empty"
    originals = {str(row.get("prompt", "")).strip(), str(row.get("completion", "")).strip()}
    originals.add(source_note.strip())
    if text.strip() in originals - {""} and not text.lstrip().startswith("{"):
        return text, "unchanged"
    if text.lstrip().startswith("{") and '"offences"' in text[:200]:
        return text, "json"
    return text, "rewritten"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as h:
        for r in rows:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")


def fail(msg: str) -> None:
    raise SystemExit(f"BUILD FAILED: {msg}")


def need(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def eval_texts() -> list[str]:
    texts: list[str] = []
    for rel in EVAL_FILES:
        texts += [r["text"] for r in load(rel)]
    return texts


# ---------- build ----------


def build() -> dict:
    src = load("data/main/train.jsonl")
    tpl = load("data/main/train_template_only.jsonl")
    v2 = load("data/main/train_final_v2.jsonl")
    v4 = load("data/night/train_v4.jsonl")
    mr_all = load("data/night/train_v2_mr.jsonl")
    need(len(src) == len(tpl) == len(v2) == len(v4) == EXPECT["T"], "source files are not aligned")
    need(len(mr_all) == len(v2) + EXPECT_MR_KEPT, f"train_v2_mr has {len(mr_all)} rows")
    for name, rows in (("train_final_v2", v2), ("train_v2_mr head", mr_all[: len(v2)])):
        need(all(a["prompt"] == b["prompt"] for a, b in zip(rows, v2, strict=True)), name)

    # Schema check: the earlier uploads used exactly these two keys.
    for rows in (v2, v4, mr_all):
        need(all(list(r.keys()) == ["prompt", "completion"] for r in rows), "unexpected schema")

    # Aligned per-record view (research/overcaution/common.py rows()).
    recs = []
    for s, t, a, b in zip(src, tpl, v2, v4, strict=True):
        need(s["completion"] == t["completion"] == a["completion"] == b["completion"], s["id"])
        tn, n2, n4 = note_of(t["prompt"]), note_of(a["prompt"]), note_of(b["prompt"])
        need(tn == s["text"], f"template note differs from text for {s['id']}")
        recs.append({"s": s, "n2": n2, "n4": n4, "rw2": n2 != tn, "rw4": n4 != tn})

    # Raw (build-dropped) rewrites, used to recover null-flag rows.
    by_id = {s["id"]: s for s in src}
    raw: dict[tuple[str, str], str] = {}
    for arm, path in (("2", "data/main/rewrite_out.jsonl"), ("4", "data/night/rewrite_out_v4.jsonl")):
        for row in load(path):
            s = by_id.get(row.get("id"))
            if s is None:
                continue
            text, kind = rewritten_note(row, s["text"])
            if kind == "rewritten" and text:
                raw[(arm, s["id"])] = text.strip()

    def select(roles: bool) -> tuple[list[str | None], list[str | None], Counter[str]]:
        """Pick the rewrite of every record: (variant, note) lists and the counters."""
        picks: list[str | None] = []
        pnotes: list[str | None] = []
        cc: Counter[str] = Counter()
        for r in recs:
            s = r["s"]
            rec = s["record"]
            anynull = rec["first_time_offender"] is None or rec["other_pending_cases"] is None
            cands: dict[str, str] = {}
            for arm in ("2", "4"):
                if r[f"rw{arm}"]:
                    t = r[f"n{arm}"]
                    if ok(t, s, roles):
                        cands["R" + arm] = t
                    else:
                        p = repair(t, s, roles)
                        if p and ok(p, s, roles):
                            cands["P" + arm] = p
                elif anynull and (arm, s["id"]) in raw:
                    p = repair(raw[(arm, s["id"])], s, roles)
                    if p and ok(p, s, roles):
                        cands["P" + arm] = p
            pick = next((k for k in ("R4", "R2", "P4", "P2") if k in cands), None)
            picks.append(pick)
            pnotes.append(cands[pick] if pick else None)
            cc["T"] += 1
            if pick:
                cc[pick] += 1
        return picks, pnotes, cc

    # Before: the build without the date-role check must reproduce the earlier counts.
    picks0, _, c0 = select(False)
    got0 = {k: c0[k] for k in EXPECT_BEFORE}
    need(got0 == EXPECT_BEFORE, f"counts without the date-role check differ: {got0}")
    picks, pnotes, c = select(True)

    # What the date-role check did, per record: rewrite kept as is / repaired / replaced / lost.
    moved: Counter[str] = Counter()
    for p0, p1 in zip(picks0, picks, strict=True):
        if p0 != p1:
            moved[f"{p0 or 'none'} -> {p1 or 'none'}"] += 1
    by_check: Counter[str] = Counter()
    for r, p0 in zip(recs, picks0, strict=True):
        if p0 is None:
            continue
        arm = p0[1]
        t = r[f"n{arm}"] if r[f"rw{arm}"] else None
        if t is not None and p0[0] == "R":
            by_check[f"{p0}_{date_role_bad(t, r['s']['record'])}"] += 1
    notes: list[tuple[str, int, str]] = []  # (variant, record index, note)
    for i, (pick, pn) in enumerate(zip(picks, pnotes, strict=True)):
        notes.append(("T", i, recs[i]["s"]["text"]))
        if pick:
            assert pn is not None
            notes.append((pick, i, pn))

    # Counts must match the expected ones exactly.
    got = {k: c[k] for k in EXPECT}
    rewrites = sum(c[k] for k in ("R4", "R2", "P4", "P2"))
    if got != EXPECT or rewrites != EXPECT_REWRITES:
        fail(f"variant counts differ from the expected ones: got {got} (rewrites {rewrites}), "
             f"expected {EXPECT} (rewrites {EXPECT_REWRITES}); moved {dict(moved)}; "
             f"dropped by role {dict(by_check)}")
    before_after = {
        k: {"before": EXPECT_BEFORE[k], "after": c[k]} for k in EXPECT
    }
    before_after["rewrites"] = {"before": EXPECT_BEFORE_REWRITES, "after": rewrites}

    # Rows of the template + rewrite half.
    rows: list[dict] = []
    row_meta: list[dict] = []
    for variant, i, note in notes:
        s = recs[i]["s"]
        rows.append({"prompt": build_prompt(note), "completion": s["completion"]})
        status = json.loads(s["completion"])["status"]
        row_meta.append({"variant": variant, "i": i, "note": note, "status": status})

    # Marathi rows: drop the ones whose note shares a 13-gram with an eval note.
    ev = eval_texts()
    mr = mr_all[len(v2):]
    by_completion: dict[str, list[int]] = {}
    for i, g in enumerate(src):
        by_completion.setdefault(g["completion"], []).append(i)
    for row in mr:
        need(row["completion"] in by_completion, "a Marathi completion matches no gold record")
        json.loads(row["completion"])
    mr_leak = compare([note_of(r["prompt"]) for r in mr], ev, n=13).summary()
    mr_flagged = sorted(mr_leak.pop("flagged_a_indices"))
    if len(mr_flagged) != EXPECT_MR_LEAKS:
        fail(f"Marathi 13-gram check flagged {len(mr_flagged)} rows, expected {EXPECT_MR_LEAKS}: "
             f"{mr_flagged}")
    mr_keep = [r for i, r in enumerate(mr) if i not in set(mr_flagged)]
    need(len(mr_keep) == EXPECT_MR_FINAL, f"Marathi rows after the drop: {len(mr_keep)}")
    dropped_mr_rows = [len(v2) + i for i in mr_flagged]
    for r in mr_keep:
        rows.append({"prompt": r["prompt"], "completion": r["completion"]})
        row_meta.append({"variant": "MR", "i": -1, "note": note_of(r["prompt"]),
                         "status": json.loads(r["completion"])["status"]})
    need(len(rows) == EXPECT_TOTAL, f"total rows {len(rows)} != {EXPECT_TOTAL}")

    # ---- asserts on the final content ----
    # 1. every completion parses as JSON; template and rewrite rows equal the record's gold.
    for r, m in zip(rows, row_meta, strict=True):
        json.loads(r["completion"])
        if m["variant"] != "MR":
            need(r["completion"] == recs[m["i"]]["s"]["completion"], f"completion differs: {m}")
            need(note_of(r["prompt"]) == m["note"], "prompt does not carry the chosen note")
    # 2. no absence meta in rewrite notes.
    rw_meta = [m for m in row_meta if m["variant"] in ("R4", "R2", "P4", "P2")]
    ext_hits = sum(bool(EXT_META.search(m["note"])) for m in rw_meta)
    abs_hits = sum(bool(ABSENCE_META.search(m["note"])) for m in rw_meta)
    need(ext_hits == 0, f"{ext_hits} rewrite notes hit EXT_META")
    need(abs_hits == 0, f"{abs_hits} rewrite notes hit ABSENCE_META")
    # 3. INSUFFICIENT_INFO share per note shape in the rewrite half.
    balance: dict[str, dict] = {}
    for st in ("form", "mixed", "narr"):
        grp = [m for m in rw_meta if style(m["note"]) == st]
        share = sum(m["status"] == "INSUFFICIENT_INFO" for m in grp) / max(len(grp), 1)
        balance[st] = {"n": len(grp), "insufficient_info": round(share, 4)}
        need(abs(share - INSUFF_TARGET) <= INSUFF_TOL,
             f"INSUFFICIENT_INFO share {share:.4f} for {st} notes is not within "
             f"{INSUFF_TOL} of {INSUFF_TARGET}")
    # 4. full 13-gram leak check of every v5 note.
    leak = compare([m["note"] for m in row_meta], ev, n=13).summary()
    leak.pop("flagged_a_indices")
    need(leak["flagged_a_texts"] == 0, f"13-gram leak check flags {leak['flagged_a_texts']} notes")

    # 5. the review's detectors on the output: custody-labelled dates on null-custody rows (at most
    # the template baseline), custody-labelled date other than custody_start, and a reference-labelled
    # date other than reference_date in rewrite rows (both 0).
    det_cust: Counter[str] = Counter()
    det_wrong: Counter[str] = Counter()
    det_ref = 0
    for m in row_meta:
        if m["variant"] == "MR":
            continue
        rec = recs[m["i"]]["s"]["record"]
        cd = rev_cust_dates(m["note"])
        if rec["custody_start"] is None:
            det_cust[m["variant"]] += bool(cd)
        elif cd and dt.date.fromisoformat(rec["custody_start"]) not in cd:
            det_wrong[m["variant"]] += 1
        if m["variant"] != "T" and rev_ref_wrong(m["note"], rec):
            det_ref += 1
    tpl_base = det_cust["T"]
    det_total = sum(det_cust.values())
    need(det_total <= tpl_base, f"review detector (null custody, date stated) finds {dict(det_cust)}")
    need(sum(det_wrong.values()) == 0 or det_wrong.keys() <= {"T"},
         f"review detector (custody date wrong) finds {dict(det_wrong)} in rewrite rows")
    need(det_ref == 0, f"review reference-date check finds {det_ref} rewrite rows")

    # Shuffle and write.
    order = list(range(len(rows)))
    random.Random(SHUFFLE_SEED).shuffle(order)
    final = [rows[j] for j in order]
    write_jsonl(OUT_FILE, final)
    digest = hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()

    # Re-read: row count and schema of the written file.
    back = load("data/night/train_v5.jsonl")
    need(len(back) == EXPECT_TOTAL, "written file has the wrong row count")
    need(all(list(r.keys()) == ["prompt", "completion"] for r in back), "written schema")

    summary = {
        "file": "data/night/train_v5.jsonl",
        "sha256": digest,
        "rows_total": len(final),
        "rows_template": c["T"],
        "rows_rewrite": rewrites,
        "rewrite_variants": {k: c[k] for k in ("R4", "R2", "P4", "P2")},
        "counts_before_date_role_check": EXPECT_BEFORE,
        "date_role_check": {
            "before_after": before_after,
            "record_moves": dict(moved),
            "r_rows_failing_by_check": dict(by_check),
            "detector_null_custody_date_stated": dict(det_cust),
            "detector_custody_date_wrong": dict(det_wrong),
            "detector_reference_date_wrong_in_rewrites": det_ref,
        },
        "rows_marathi": len(mr_keep),
        "marathi_in_v2_mr": len(mr),
        "marathi_dropped_by_13gram": len(mr_flagged),
        "marathi_dropped_train_v2_mr_row_index": dropped_mr_rows,
        "marathi_leak_check": mr_leak,
        "rewrite_ext_meta_hits": ext_hits,
        "rewrite_absence_meta_hits": abs_hits,
        "rewrite_insufficient_info_share": balance,
        "status_share_all": {
            k: round(v / len(row_meta), 4)
            for k, v in sorted(Counter(m["status"] for m in row_meta).items())
        },
        "leak_check_all_notes": leak,
        "eval_files": EVAL_FILES,
        "shuffle_seed": SHUFFLE_SEED,
    }
    SUMMARY_FILE.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    summary = build()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"{'variant':10}{'before':>8}{'after':>8}")
    for k, v in summary["date_role_check"]["before_after"].items():
        print(f"{k:10}{v['before']:>8}{v['after']:>8}")
    print(f"{'total':10}{EXPECT_BEFORE_TOTAL:>8}{summary['rows_total']:>8}")


if __name__ == "__main__":
    main()
