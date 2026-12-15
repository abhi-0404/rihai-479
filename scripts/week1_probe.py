"""Week 1 platform probe: free calls only (auth check, balance, upload, estimates).

Usage:
  uv run --offline python scripts/week1_probe.py check
  uv run --offline python scripts/week1_probe.py prepare      # writes data/probe/probe500.jsonl
  uv run --offline python scripts/week1_probe.py prepare_v2   # probe500_v2.jsonl (V2 layout)
  uv run --offline python scripts/week1_probe.py upload       # creates a dataset (no adapt)
  uv run --offline python scripts/week1_probe.py estimate <dataset_id>

Nothing here launches a billable job. Every call is logged to runs/credits.csv.
The probe rows map the case note (not the long instruction) to `prompt` and the gold JSON to
`completion`, so Adaptive Data rewrites only the narrative; the training prompt is rebuilt
locally with rihai.gen.prompt afterwards.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rihai.adaption.client import AdaptionClient

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "gen" / "train.jsonl"
PROBE = ROOT / "data" / "probe" / "probe500.jsonl"
STATE = ROOT / "runs" / "probe_state.json"

BLUEPRINT = (
    "Rewrite the case note so it reads like a real note from an Indian district jail: an FIR "
    "extract, a para-legal volunteer's visit note, or a family member's spoken account. Keep the "
    "same language and script as the input (English, Hindi in Devanagari, or Hindi in Roman "
    "script). Keep every fact exactly: every section number and its code (BNS or IPC), every "
    "date, the first-offence status and whether other cases are pending. Do not add any section, "
    "date, name, case or fact that is not in the note. Do not change the completion."
)


# Probe finding (docs/FIDELITY_REPORT.md): Adaption wrote the rewritten note into
# enhanced_completion, and 26 of the 29 remaining real errors were facts the source note never
# stated (first-offence status, other pending cases) that the rewrite invented. V2 forbids that
# and asks for an explicit sentence when the note does state the fact.
BLUEPRINT_V2 = (
    "Rewrite the case note as a plain-text record of an Indian district jail, in the layout named "
    "in the instruction: FIR extract, para-legal volunteer (PLV) visit note, family member's "
    "spoken account, or jail register entry. Write in the same language and the same script as "
    "the note (English; Hindi in Devanagari; or Hindi in Roman letters). Do not translate and do "
    "not mix scripts. Use no markdown: no asterisks, no bold, no headings with #, no tables. "
    "Copy every date exactly as written, keep each date next to what it is the date of, and add "
    "no date. Keep every section number with its code (BNS or IPC) exactly as written, and add "
    "no section. If the note says the person was never convicted before or was convicted before, "
    "state that in one explicit sentence. If the note says another case is pending or none is "
    "pending, state that in one explicit sentence. If the note does not say either of these, do "
    "not mention first offence, previous record or other cases at all, and do not write that "
    "something is unknown or not mentioned. Add no name, case, place, number or fact that is "
    "not in the note. Return only the rewritten note, never JSON."
)

# Probe V2 finding (docs/FIDELITY_REPORT.md "Probe V2"): 27 of 43 drops were dates (arrest or
# reference date left out, or a distractor date moved). V3 = V2 plus an explicit date rule.
BLUEPRINT_V3 = BLUEPRINT_V2.replace(
    "Copy every date exactly as written, keep each date next to what it is the date of, and add "
    "no date.",
    "Every note must contain the arrest (custody) date and the reference date (the date of the "
    "report or 'as on' date), each copied exactly as written. Copy every other date (FIR, next "
    "hearing, bail, remand, chargesheet, old case) exactly as written, keep each date next to what "
    "it is the date of, and add no date.",
)
assert BLUEPRINT_V3 != BLUEPRINT_V2

V2_LAYOUTS = (
    "FIR extract",
    "PLV visit note",
    "family member's spoken account",
    "jail register entry",
)


def _attr(obj, *names):
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


def check(ac: AdaptionClient) -> None:
    models = ac.list_models()
    data = _attr(models, "data") or models
    ids = [_attr(m, "id", "name") for m in data] if isinstance(data, list) else data
    print("models:", ids)
    quote = ac.invent(estimate=True, rows=100, dataset_prompt="probe: balance check only")
    print("balance (available_credits):", _attr(quote, "available_credits"))
    print("invent 100-row quote (not launched):", _attr(quote, "estimated_credits"))


def prepare(n: int = 500) -> None:
    PROBE.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TRAIN.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append({"id": r["id"], "prompt": r["text"], "completion": r["completion"]})
            if len(rows) >= n:
                break
    with PROBE.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {PROBE}")


PROBE_V2 = ROOT / "data" / "probe" / "probe500_v2.jsonl"
NL = chr(10)


def prepare_v2(n: int = 500) -> None:
    """Upload layout v2 (untested against the platform, no API call here).

    Adaption improves the completion column, so completion = the original note (it becomes the
    rewrite in enhanced_completion) and prompt = a short style instruction plus the same note.
    The gold JSON stays in data/gen/train.jsonl and is joined back by id.
    """
    PROBE_V2.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TRAIN.open(encoding="utf-8") as src, PROBE_V2.open("w", encoding="utf-8") as out:
        for i, line in enumerate(src):
            if count >= n:
                break
            r = json.loads(line)
            layout = V2_LAYOUTS[i % len(V2_LAYOUTS)]
            prompt = "Style: " + layout + ". Same language and script." + NL + NL + r["text"]
            row = {"id": r["id"], "prompt": prompt, "completion": r["text"]}
            out.write(json.dumps(row, ensure_ascii=False) + NL)
            count += 1
    print(f"wrote {count} rows to {PROBE_V2}")


def upload(ac: AdaptionClient) -> None:
    up = ac.upload_file(PROBE, name="rihai-probe500")
    ds = _attr(up, "dataset_id", "id")
    STATE.write_text(json.dumps({"probe_dataset_id": ds}, indent=2), encoding="utf-8")
    print("dataset_id:", ds)
    st = ac.wait_for_dataset(ds, timeout=600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))


def estimate(ac: AdaptionClient, ds: str) -> None:
    mapping = {"prompt": "prompt", "completion": "completion"}
    adapt_kw = dict(
        column_mapping=mapping,
        brand_controls={"blueprint": BLUEPRINT},
        recipe_specification={"recipes": {"deduplication": False}},
        job_specification={"max_rows": 500},
    )
    print("adapt 500 (blueprint):", ac.estimate("adapt", ds, **adapt_kw))
    print(
        "translate hi (all rows):",
        ac.estimate("translate", ds, sample_rate=1.0, languages=["hi"]),
    )
    for pair in ({"country": "IN", "language": "hi"}, {"country": "IN", "language": "hi-Latn"}):
        try:
            print(f"localize {pair}:", ac.estimate("localize", ds, sample_rate=1.0, pairs=[pair]))
        except Exception as exc:  # unsupported pairs return 400 with the supported list
            print(f"localize {pair} rejected:", str(exc)[:400])


def adapt_kwargs() -> dict:
    return dict(
        column_mapping={"prompt": "prompt", "completion": "completion"},
        brand_controls={"blueprint": BLUEPRINT},
        recipe_specification={"recipes": {"deduplication": False}},
        job_specification={"max_rows": 500},
    )


def run_adapt(ac: AdaptionClient, ds: str) -> None:
    """BILLABLE (about 5 credits for 500 rows). Launch only with owner approval."""
    run = ac.adapt(ds, note="week1 fidelity probe 500 rows", **adapt_kwargs())
    print("run_id:", _attr(run, "run_id"), "est credits:", _attr(run, "estimated_credits_consumed"))
    st = ac.wait_for_dataset(ds, timeout=3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    out = ROOT / "data" / "probe" / "probe500_adapted.jsonl"
    ac.download_dataset(ds, out, file_format="jsonl")
    print("downloaded:", out)
    ev = ac.get_evaluation(ds)
    print("evaluation:", ev)


ADAPTED_V2 = ROOT / "data" / "probe" / "probe500_v2_adapted.jsonl"


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def adapt_kwargs_v2() -> dict:
    return dict(
        column_mapping={"prompt": "prompt", "completion": "completion"},
        brand_controls={"blueprint": BLUEPRINT_V2},
        recipe_specification={"recipes": {"deduplication": False}},
        job_specification={"max_rows": 500},
    )


def upload_v2(ac: AdaptionClient) -> None:
    up = ac.upload_file(PROBE_V2, name="rihai-probe500-v2")
    ds = _attr(up, "dataset_id", "id")
    STATE.write_text(json.dumps({**_state(), "probe_v2_dataset_id": ds}, indent=2), "utf-8")
    print("dataset_id:", ds)
    st = ac.wait_for_dataset(ds, timeout=600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))


def estimate_v2(ac: AdaptionClient) -> None:
    ds = _state()["probe_v2_dataset_id"]
    print("adapt 500 v2 (blueprint v2):", ac.estimate("adapt", ds, **adapt_kwargs_v2()))


def run_adapt_v2(ac: AdaptionClient) -> None:
    """BILLABLE (about 5 credits for 500 rows). Launch only with owner approval."""
    ds = _state()["probe_v2_dataset_id"]
    run = ac.adapt(ds, note="week1 fidelity probe v2 500 rows", **adapt_kwargs_v2())
    print("run_id:", _attr(run, "run_id"), "est credits:", _attr(run, "estimated_credits_consumed"))
    st = ac.wait_for_dataset(ds, timeout=3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    ac.download_dataset(ds, ADAPTED_V2, file_format="jsonl")
    print("downloaded:", ADAPTED_V2)
    print("evaluation:", ac.get_evaluation(ds))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    v2 = {"upload_v2": upload_v2, "estimate_v2": estimate_v2, "adapt_v2": run_adapt_v2}
    if cmd in v2:
        v2[cmd](AdaptionClient())
        return
    if cmd == "prepare":
        prepare()
        return
    if cmd == "prepare_v2":
        prepare_v2()
        return
    ac = AdaptionClient()
    if cmd == "check":
        check(ac)
    elif cmd == "upload":
        upload(ac)
    elif cmd == "estimate":
        estimate(ac, sys.argv[2])
    elif cmd == "adapt":
        run_adapt(ac, sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
