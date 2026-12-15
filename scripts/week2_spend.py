"""Week 2 Adaption spend (Nov 29 - Dec 5): data the entry can use, not just credits.

Owner's target (2026-11-29): spend as many credits as possible in week 2 (the weekly prize goes to
the most credits used). Balance at the start: 945.

Steps (`uv run --offline python scripts/week2_spend.py <step> [args]`; state in
runs/week2_spend_state.json, so nothing launches twice):

  tr_prepare           free: all 10,500 train notes -> data/week2/tr_in.jsonl
  tr_launch            BILLABLE: upload + translate into LANGS (cap TR_CAP)
  tr_fetch             free: wait + download -> data/week2/tr_out.jsonl
  inv_launch TAG ROWS  BILLABLE: invent ROWS hard case notes with facts (1 credit / 10 rows)
  inv_fetch TAG        free: wait + download -> data/week2/inv_<TAG>.jsonl
  dv_launch            BILLABLE: translate the 300 dev notes into LANGS (12 credits): test set
  dv_fetch             free: wait + download -> data/week2/dev_tr_out.jsonl
  balance              free: live credit balance
  status               free: status of every dataset launched here

The frozen test split never goes to Adaption: inputs come from data/main/train.jsonl only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import main_run as mr_main  # noqa: E402
from rihai.adaption.client import AdaptionClient  # noqa: E402

_attr = mr_main._attr
DIR = ROOT / "data" / "week2"
STATE = ROOT / "runs" / "week2_spend_state.json"
TR_IN = DIR / "tr_in.jsonl"
TR_OUT = DIR / "tr_out.jsonl"
LANGS = ["bn", "ta", "te", "gu"]  # Bengali, Tamil, Telugu, Gujarati
TR_CAP = 450.0

INVENT_PROMPT = """Generate realistic case notes about undertrial prisoners in Indian district jails,
for training a screening aid for Section 479 of the Bharatiya Nagarik Suraksha Sanhita (BNSS).
Each row has two fields.

prompt: one case note, 80-250 words, written the way real people write in India: a relative's
WhatsApp message, a voice-note transcript, a para-legal volunteer's diary entry, a legal aid
lawyer's hurried notes, a jail register line, or a fellow prisoner's application. Use exactly one
language per note, in equal thirds: English; Hindi written in Devanagari script (देवनागरी);
Hindi written in Roman letters. Mostly
flowing sentences, not 'Label: value' forms. Make the notes hard on purpose, using these
patterns in turn:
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
"first_time_offender": true/false/null, "other_pending_cases": true/false/null}
Use null only when the note truly does not state that fact.
"""


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def _save(**kw) -> None:
    s = _state()
    s.update(kw)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def tr_prepare() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in mr_main.TRAIN.read_text(encoding="utf-8").splitlines()]
    with TR_IN.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "prompt": r["text"], "completion": r["text"]},
                               ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {TR_IN}")


def tr_launch(ac: AdaptionClient) -> None:
    if _state().get("tr_out_dataset_id"):
        raise SystemExit("translate already launched; use tr_fetch")
    if not _state().get("tr_dataset_id"):
        # raw mode: a default upload waits for column selection and translate refuses it (409)
        up = ac.upload_file(TR_IN, name="rihai-week2-translate-10k-raw", processing_mode="raw",
                            column_mapping={"prompt": "prompt", "completion": "completion"})
        ds = _attr(up, "dataset_id", "id")
        _save(tr_dataset_id=ds)
        st = ac.wait_for_dataset(ds, timeout=1800)
        print("uploaded", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    ds = _state()["tr_dataset_id"]
    quote = ac.estimate("translate", ds, sample_rate=1.0, languages=LANGS)
    _save(tr_quote=quote)
    print("translate quote:", quote)
    if quote is None or quote > TR_CAP:
        raise SystemExit(f"quote {quote} is above the cap {TR_CAP}; not launched")
    resp = ac.translate(ds, sample_rate=1.0, languages=LANGS,
                        note=f"week 2: translate 10,500 train notes into {LANGS}")
    out = _attr(resp, "dataset_id", "id")
    _save(tr_out_dataset_id=out)
    print("translate launched, output dataset:", out,
          "est credits:", _attr(resp, "estimated_credits_consumed"))


def tr_fetch(ac: AdaptionClient) -> None:
    ds = _state()["tr_out_dataset_id"]
    st = ac.wait_for_dataset(ds, timeout=8 * 3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    ac.download_dataset(ds, TR_OUT, file_format="jsonl")
    print("downloaded:", TR_OUT)


def inv_launch(ac: AdaptionClient, tag: str, rows: int) -> None:
    key = f"inv_{tag}_dataset_id"
    if _state().get(key):
        raise SystemExit(f"invent {tag} already launched: {_state()[key]}")
    cap = rows / 10 + 5
    quote = ac.estimate("invent", dataset_prompt=INVENT_PROMPT, rows=rows)
    print(f"invent {rows} rows quote:", quote)
    if quote is None or quote > cap:
        raise SystemExit(f"quote {quote} is above the cap {cap}; not launched")
    resp = ac.invent(dataset_prompt=INVENT_PROMPT, rows=rows, name=f"rihai-week2-invent-{tag}",
                     note=f"week 2: invent {rows} hard case notes ({tag})")
    ds = _attr(resp, "dataset_id", "id")
    _save(**{key: ds, f"inv_{tag}_quote": quote})
    print(f"invent {tag} launched:", ds, _attr(resp, "status"))


def inv_fetch(ac: AdaptionClient, tag: str) -> None:
    ds = _state()[f"inv_{tag}_dataset_id"]
    st = ac.wait_for_dataset(ds, timeout=8 * 3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    out = DIR / f"inv_{tag}.jsonl"
    ac.download_dataset(ds, out, file_format="jsonl")
    print("downloaded:", out)


DV_IN = DIR / "dev_tr_in.jsonl"
DV_OUT = DIR / "dev_tr_out.jsonl"


def dv_launch(ac: AdaptionClient) -> None:
    if _state().get("dv_out_dataset_id"):
        raise SystemExit("dev translate already launched; use dv_fetch")
    rows = [json.loads(l) for l in (ROOT / "data" / "bench_build" / "dev.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    with DV_IN.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "prompt": r["text"], "completion": r["text"]},
                               ensure_ascii=False) + "\n")
    if not _state().get("dv_dataset_id"):
        up = ac.upload_file(DV_IN, name="rihai-week2-dev-translate-raw", processing_mode="raw",
                            column_mapping={"prompt": "prompt", "completion": "completion"})
        _save(dv_dataset_id=_attr(up, "dataset_id", "id"))
        ac.wait_for_dataset(_state()["dv_dataset_id"], timeout=1800)
    ds = _state()["dv_dataset_id"]
    quote = ac.estimate("translate", ds, sample_rate=1.0, languages=LANGS)
    print("dev translate quote:", quote)
    if quote is None or quote > 15:
        raise SystemExit(f"quote {quote} is above the cap 15; not launched")
    resp = ac.translate(ds, sample_rate=1.0, languages=LANGS, note="week 2: dev set into 4 languages")
    _save(dv_out_dataset_id=_attr(resp, "dataset_id", "id"))
    print("dev translate launched:", _state()["dv_out_dataset_id"])


def dv_fetch(ac: AdaptionClient) -> None:
    ds = _state()["dv_out_dataset_id"]
    st = ac.wait_for_dataset(ds, timeout=4 * 3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    ac.download_dataset(ds, DV_OUT, file_format="jsonl")
    print("downloaded:", DV_OUT)


def balance(ac: AdaptionClient) -> None:
    r = ac._call("invent_estimate", "datasets.invent", (),
                 {"dataset_prompt": "balance probe", "rows": 10, "estimate": True}, estimate=True)
    print("available credits:", ac._extract(r)["balance"])


def status(ac: AdaptionClient) -> None:
    for k, v in _state().items():
        if k.endswith("dataset_id"):
            print(k, v, _attr(ac.get_status(v), "status"))


def main() -> None:
    cmd, *rest = sys.argv[1:] or [""]
    if cmd == "tr_prepare":
        return tr_prepare()
    ac = AdaptionClient()
    if cmd == "inv_launch" and len(rest) == 2:
        inv_launch(ac, rest[0], int(rest[1]))
    elif cmd == "inv_fetch" and rest:
        inv_fetch(ac, rest[0])
    elif cmd in ("tr_launch", "tr_fetch", "dv_launch", "dv_fetch", "balance", "status"):
        globals()[cmd](ac)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
