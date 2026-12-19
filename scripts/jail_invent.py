"""Rihai-479 v1.1: invent jail-register-style training notes with Adaption (Dec 2026).

Why: Visualize showed the v2inv training data has no jail shorthand (u/s, DOA, JC, PS) and that
jail welfare officer list entries are the weakest style on the hardest notes (messy3).

Steps (`uv run --offline python scripts/jail_invent.py <step> [args]`; state in runs/jail/state.json):
  estimate ROWS        free: credit quote for ROWS notes
  launch TAG ROWS      BILLABLE: invent ROWS notes (TAG: probe or main). Refuses when the quote is
                       above the remaining part of CAP (200 credits for the whole v1.1 job, counting
                       every launch recorded in the state file), or when TAG was launched already.
  fetch TAG            free: wait + download -> runs/jail/inv_<TAG>.jsonl
  balance              free: live credit balance

Prompt: same JSON schema as scripts/fresh_invent.py (so scripts/audit_invent.py logic applies), but
every example string is new (the fresh test set must not share boilerplate with the training set),
no sentence of any benchmark note is quoted, and the welfare officer list format is a larger share.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rihai.adaption.client import AdaptionClient  # noqa: E402

DIR = ROOT / "runs" / "jail"
STATE = DIR / "state.json"
CAP = 200.0

JAIL_PROMPT = """Generate realistic case notes about undertrial prisoners in Indian district jails,
for training a screening aid for Section 479 of the Bharatiya Nagarik Suraksha Sanhita (BNSS).
Each row has two fields.

prompt: ONE case note about ONE prisoner, 45-220 words, in a real format used inside jails and
district courts. Start the note directly with the entry itself: never write the format's name or a
heading such as "Jail register entry:" in front of it. Use these formats in turn:
- jail register line: one terse, crowded line or two, fields run together with slashes, commas and
  semicolons, e.g. "UTP 1187 / Dinesh Meena s/o Hari Ram / vill. Bundi / PS Nainwa Cr.No. 54/25 u/s 420,
  467 IPC / DOA 02.04.25 / JC from 03.04.25 / prev. conv. nil / B/A rejected 11.08.25 / entry
  dt. 19.01.26";
- jail welfare officer's list entry: a small header (jail name, date of the list), then ONE row for
  the prisoner with its fields separated by | or tabs (serial no., name, parentage, district,
  sections, arrest and remand details), then a short "remark" line in the officer's own words that
  carries the facts a table cannot (old case, other case, what the family says, what is missing);
- court remand or production-warrant snippet: who was produced, from which custody, the FIR and
  sections, the dates of arrest and of the next hearing, and the order;
- legal aid (DLSA) lawyer or para-legal volunteer diary after a jail visit: hurried clipped phrases;
- one note in six: a family member's WhatsApp message or a fellow prisoner's application.
Almost every note (about nine in ten) must use the clerks' shorthand and leave it unexpanded: u/s,
r/w, DOA, JC, PS, UTP, FIR no. or Cr.No., NBW, CJM, B/A, prev. conv., chargesheet. Do not explain
them. Every note states its own date once (the date of the entry, list, visit, message or production,
for example "entry dt.", "list dated", "visited on", "produced today 14.03.26"): it is later than
the arrest and is the latest past date in the note. A future hearing date may also appear; label it
"next date". Mix lower case, upper case and stray full stops the way hand-typed registers have them.
Language, by the prisoner's home state: for Uttar Pradesh, Bihar, Madhya Pradesh, Rajasthan, Haryana,
Delhi, Jharkhand, Chhattisgarh and Uttarakhand (use these states for about seven notes in ten) write
the note in Hindi: half of them in Devanagari script (देवनागरी), half in Roman letters (Hinglish),
with the English shorthand and legal terms mixed in. Example, Hinglish: "UTP 3310 / Ramesh Yadav
pita Suresh Yadav / gram Jaunpur / thana Kerakat Cr.No. 77/24 u/s 379, 411 IPC / DOA 03.06.24 se JC
mein / pichla koi case nahi / entry dt. 21.01.26". Example, Devanagari: "UTP 3310 / रमेश यादव पुत्र
सुरेश यादव / PS केराकत Cr.No. 77/24 u/s 379, 411 IPC / DOA 03.06.24 से JC में / पहले कोई केस नहीं /
प्रविष्टि दिनांक 21.01.26". Only for other states (Maharashtra, Gujarat, Odisha, Punjab, Karnataka,
Kerala, Tamil Nadu, West Bengal, Assam) write in English. Mostly clipped phrases, not tidy
'Label: value' forms.
Never mention Section 479, BNSS bail eligibility or any bail rule.

Vary the facts so that every kind of case appears:
- time between the arrest and the note's own date, in turn: under 4 months; 6-12 months; 15-30
  months; over 3 years (arrest as early as 2022);
- offence weight, in turn: light (theft, hurt, mischief, cheating, threat, 379, 323, 341, 420 level),
  medium (burglary, robbery-related, cheating with forgery, 380, 457, 354 level), heavy (394, 395,
  326, 307, 376(1), 302, 304B, 498A with death, or the BNS equivalents), and two sections together;
- first-offence status: a plain "prev. conv. nil"; or a past conviction told as a dated story ("in
  2019 sentenced 8 months in a theft case at ...") with the word 'conviction' absent; or a past
  acquittal, which does NOT make the person a repeat offender;
- other cases: "no other case anywhere", or one more case pending under a different FIR and police
  station, which counts as pending;
- several dates (FIR date, arrest date DOA, first production, remand, bail rejection, the note's
  own date), where only the arrest date starts custody and the note's own date is the latest
  event; the FIR date is often earlier than the arrest and must not be taken as the arrest;
- a co-accused with a different section, who must not be counted for the prisoner;
- about one note in four leaves out exactly one fact entirely, never hinted, never 'not
  mentioned': in turn the arrest date, OR first-offence status, OR whether other cases are pending.
Use ONLY these sections, with the code named in the note (a co-accused may have another one
from the same list):
BNS: 303(2), 304(2), 305, 309(4), 310(2), 316(2), 318(4), 319(2), 324(4), 329(3), 331(3),
115(2), 117(2), 118(1), 126(2), 127(2), 351(2), 352, 74, 75(2), 79, 85, 109(1), 103(1),
137(2), 140(3), 189(2), 191(2), 296, 336(3)
IPC: 379, 380, 381, 392, 394, 395, 406, 409, 411, 420, 323, 324, 325, 326, 341, 342, 354,
363, 366, 376(1), 302, 304B, 307, 498A, 504, 506(2), 147, 148, 457, 467
Mention no section outside these lists: no 34, 120B, 61(2), 35(3), 340, 341(1) or any other; "r/w"
may join two listed sections only. Every listed section written in the note goes into the JSON
"offences". All dates are real calendar dates between 2022 and 2027; write them the way registers do (dd.mm.yy,
dd/mm/yyyy, 5th Jan 2025); the note's own date is after the arrest.

completion: only a JSON object with exactly these keys, copying facts from the note and inventing
nothing: {"offences": [{"code": "BNS" or "IPC", "section": "<as written>"}],
"custody_start": "YYYY-MM-DD" or null, "reference_date": "YYYY-MM-DD" or null,
"first_time_offender": true/false/null, "other_pending_cases": true/false/null,
"style": "jail register entry" or "jail welfare officer list entry" or "legal aid lawyer diary" or
"court remand order snippet" or "family or inmate message",
"lang": "en" or "hi" (Devanagari) or "hi-Latn" (Roman letters)}
reference_date is the note's own date (the entry, list, visit or production date), never a future
hearing date, and must be written in the note.
Use null only when the note truly does not state that fact.
"""


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def _save(**kw) -> None:
    s = _state()
    s.update(kw)
    DIR.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def _attr(o, *names):
    for n in names:
        v = o.get(n) if isinstance(o, dict) else getattr(o, n, None)
        if v is not None:
            return v
    return None


def spent() -> float:
    return sum(v for k, v in _state().items() if k.endswith("_quote") and v)


def main() -> None:
    cmd, *rest = sys.argv[1:] or [""]
    ac = AdaptionClient()
    if cmd == "estimate" and rest:
        rows = int(rest[0])
        print(f"quote for {rows} rows:", ac.estimate("invent", dataset_prompt=JAIL_PROMPT, rows=rows),
              "| already committed:", spent(), "| cap:", CAP)
    elif cmd == "launch" and len(rest) == 2:
        tag, rows = rest[0], int(rest[1])
        if _state().get(f"{tag}_dataset_id"):
            raise SystemExit(f"{tag} already launched: {_state()[f'{tag}_dataset_id']}")
        quote = ac.estimate("invent", dataset_prompt=JAIL_PROMPT, rows=rows)
        print("quote:", quote, "| committed so far:", spent())
        if quote is None or spent() + quote > CAP:
            raise SystemExit(f"quote {quote} + committed {spent()} above cap {CAP}; not launched")
        resp = ac.invent(dataset_prompt=JAIL_PROMPT, rows=rows, name=f"rihai-jail-notes-{tag}",
                         note=f"v1.1: invent {rows} jail-register-style notes ({tag})")
        ds = _attr(resp, "dataset_id", "id")
        _save(**{f"{tag}_dataset_id": ds, f"{tag}_rows": rows, f"{tag}_quote": quote})
        print("launched", ds, _attr(resp, "status"))
    elif cmd == "fetch" and rest:
        ds = _state()[f"{rest[0]}_dataset_id"]
        st = ac.wait_for_dataset(ds, timeout=6 * 3600)
        print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
        out = DIR / f"inv_{rest[0]}.jsonl"
        ac.download_dataset(ds, out, file_format="jsonl")
        print("downloaded:", out)
    elif cmd == "balance":
        r = ac._call("invent_estimate", "datasets.invent", (),
                     {"dataset_prompt": "balance probe", "rows": 10, "estimate": True}, estimate=True)
        print("available credits:", ac._extract(r)["balance"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
