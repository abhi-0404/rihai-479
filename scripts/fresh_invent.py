"""Fresh test set (Dec 17): notes invented by Adaption AFTER training, never seen by any model.

Steps (`uv run --offline python scripts/fresh_invent.py <step> [args]`; state in runs/fresh/state.json):
  estimate ROWS   free: credit quote for ROWS notes
  launch ROWS     BILLABLE: invent ROWS notes (refuses when the quote is above CAP)
  fetch           free: wait + download -> runs/fresh/inv_fresh.jsonl
  balance         free: live credit balance
The prompt follows scripts/week2_spend.py INVENT_PROMPT (same schema, sections and hard patterns) but
biased to real-world formats (jail register, welfare officer list, legal aid diary, remand order).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rihai.adaption.client import AdaptionClient  # noqa: E402

DIR = ROOT / "runs" / "fresh"
STATE = DIR / "state.json"
CAP = 80.0

FRESH_PROMPT = """Generate realistic case notes about undertrial prisoners in Indian district jails,
for testing a screening aid for Section 479 of the Bharatiya Nagarik Suraksha Sanhita (BNSS).
Each row has two fields.

prompt: one case note, 50-250 words, in a REAL-WORLD document format used in Indian jails and
district courts. Use these formats in equal shares, in turn:
- a jail register line or a jail welfare officer's list entry: terse, shorthand-heavy, like
  "UTP no. 214, Ramesh Kumar s/o Shyam Lal, PS Kotwali Cr.No. 112/24 u/s 379 IPC, DOA 12.03.24,
  in JC since 14.03.24, prev. conv. nil ..." (50-120 words);
- a legal aid lawyer's (DLSA panel or para-legal volunteer) hurried diary entry after a jail visit;
- a court cause-list or remand order snippet: "Produced from JC. Accused is in custody since ...
  FIR u/s ... PS ... Remanded to JC till ..." with the hearing and remand dates;
- a family member's WhatsApp message or a fellow prisoner's application (only one note in six).
Most notes (about three in four) must carry the usual shorthand the way clerks write it: u/s, r/w,
DOA, JC, PS, UTP, FIR no./Cr.No., NBW, CJM, chargesheet.
Language, in equal thirds, written the way people actually write: English; Hindi in Devanagari script
(देवनागरी) with the usual English shorthand and legal terms mixed in; Hindi in Roman letters mixed with
English words (Hinglish). Mostly clipped phrases and short sentences, not tidy 'Label: value' forms.
Never mention Section 479, BNSS bail eligibility or any bail rule in the note.
Make the notes hard on purpose, using these patterns in turn:
- a past conviction told as a dated story ("in 2019 he was sentenced for theft and served 8 months"),
  so the person is NOT a first-time offender even though the word 'conviction' never appears;
- a plain negation buried in a long note ("no other case is going on against him anywhere");
- several dates (FIR date, arrest date, remand, hearing, bail rejection, the note's own date),
  where only the arrest date starts custody;
- a co-accused with a different section, which must not be counted for the prisoner;
- about one note in four leaves out exactly one fact entirely, never hinted, never 'not
  mentioned'; rotate which one: the arrest date, OR first-offence status, OR whether other cases
  are pending.
Use ONLY these sections, with the code named in the note (a co-accused may have another one
from the same list):
BNS: 303(2), 304(2), 305, 309(4), 310(2), 316(2), 318(4), 319(2), 324(4), 329(3), 331(3),
115(2), 117(2), 118(1), 126(2), 127(2), 351(2), 352, 74, 75(2), 79, 85, 109(1), 103(1),
137(2), 140(3), 189(2), 191(2), 296, 336(3)
IPC: 379, 380, 381, 392, 394, 395, 406, 409, 411, 420, 323, 324, 325, 326, 341, 342, 354,
363, 366, 376(1), 302, 304B, 307, 498A, 504, 506(2), 147, 148, 457, 467
All dates are real calendar dates between 2022 and 2027; the note's own date is after the arrest.

completion: only a JSON object with exactly these keys, copying facts from the note and inventing
nothing: {"offences": [{"code": "BNS" or "IPC", "section": "<as written>"}],
"custody_start": "YYYY-MM-DD" or null, "reference_date": "YYYY-MM-DD" or null,
"first_time_offender": true/false/null, "other_pending_cases": true/false/null,
"style": "jail register entry" or "jail welfare officer list entry" or "legal aid lawyer diary" or
"court remand order snippet" or "family or inmate message",
"lang": "en" or "hi" (Devanagari) or "hi-Latn" (Roman letters)}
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


def main() -> None:
    cmd, *rest = sys.argv[1:] or [""]
    ac = AdaptionClient()
    if cmd == "estimate":
        rows = int(rest[0])
        print(f"quote for {rows} rows:", ac.estimate("invent", dataset_prompt=FRESH_PROMPT, rows=rows))
    elif cmd == "launch":
        rows = int(rest[0])
        if _state().get("dataset_id"):
            raise SystemExit(f"already launched: {_state()['dataset_id']}")
        quote = ac.estimate("invent", dataset_prompt=FRESH_PROMPT, rows=rows)
        print("quote:", quote)
        if quote is None or quote > CAP:
            raise SystemExit(f"quote {quote} above cap {CAP}; not launched")
        resp = ac.invent(dataset_prompt=FRESH_PROMPT, rows=rows, name="rihai-fresh-notes-dec17",
                         note=f"fresh test set: invent {rows} real-world-format notes")
        ds = _attr(resp, "dataset_id", "id")
        _save(dataset_id=ds, rows=rows, quote=quote)
        print("launched", ds, _attr(resp, "status"))
    elif cmd == "fetch":
        ds = _state()["dataset_id"]
        st = ac.wait_for_dataset(ds, timeout=4 * 3600)
        print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
        out = DIR / "inv_fresh.jsonl"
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
