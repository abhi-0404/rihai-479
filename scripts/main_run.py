"""Main training run: ~10.5k generated rows -> Adaption rewrite -> round-trip filter ->
AutoScientist on Qwen/Qwen3.5-4B.

Steps (`uv run --offline python scripts/main_run.py <step>`, in order; state is kept in
runs/main_run_state.json so any step can be resumed):
  gen           free: generate train rows (20% insufficient)
  prepare       free: rewrite input file (V2 layout)
  upload        free: upload rewrite input
  estimate      free: credit quote for the rewrite
  adapt         BILLABLE: Adaptive Data rewrite + download (refuses if already launched)
  fetch         free: wait for the launched rewrite and download it
  build         free: round-trip filter, final train file
  upload_final  free: raw-mode upload of the final file
  launch        AutoScientist on Qwen3.5-4B (not billed at present, per Adaption support)
  wait          wait for the run, download the adapter
  launch_template / wait_template   same run on template notes only (ablation)
  build_v2      free: as build, also drops rewrites with 'not mentioned' meta sentences
  launch_v2 / wait_v2   upload the v2 file and retrain (same model and settings)

Rows whose rewrite fails the round-trip check keep their template note, so the class mix of the
generator (including the 20% INSUFFICIENT_INFO share) is preserved in the final file.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_probe import rewritten_note  # noqa: E402
from week1_probe import BLUEPRINT_V3, V2_LAYOUTS  # noqa: E402

from rihai.adaption.client import AdaptionClient  # noqa: E402
from rihai.gen.prompt import build_prompt  # noqa: E402
from rihai.schema import CaseRecord  # noqa: E402
from rihai.verify.roundtrip import check  # noqa: E402

N_ROWS = 10500
SEED = 4790  # different from the smoke/probe seed 479, so no row repeats the earlier files
INSUFFICIENT_SHARE = 0.20
DISTRACTOR_RATE = 0.5
MODEL = "Qwen/Qwen3.5-4B"
MAX_ITERATIONS = 5  # AutoScientist runs do not draw credits (Adaption support, 2026-11-26)

DIR = ROOT / "data" / "main"
TRAIN = DIR / "train.jsonl"
REWRITE_IN = DIR / "rewrite_in.jsonl"
REWRITE_OUT = DIR / "rewrite_out.jsonl"
FINAL = DIR / "train_final.jsonl"
TEMPLATE_FINAL = DIR / "train_template_only.jsonl"  # ablation: same rows, template notes only
SUMMARY = DIR / "build_summary.json"
STATE = ROOT / "runs" / "main_run_state.json"
ADAPTER_DIR = ROOT / "runs" / "autoscientist" / "main_qwen35_4b"
NL = "\n"

# v2 build: the v1 main adapter lost to the template-only one on dev (P 0.927 vs 0.987). Cause: the
# rewriter often adds meta sentences such as "Pending cases: Not mentioned" or "... का उल्लेख नहीं
# है", which look like "no other case is pending" but carry a null label, so the model learned to
# read negated Hindi / Roman Hindi statements as "not stated". A real note never says what it does
# not mention, and no template note contains these phrases, so a rewrite that adds one falls back
# to its template note.
FINAL_V2 = DIR / "train_final_v2.jsonl"
SUMMARY_V2 = DIR / "build_summary_v2.json"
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


def adds_absence_meta(rewrite: str, template: str) -> bool:
    """True when the rewrite says a fact is not mentioned or unknown and the template does not."""
    return bool(ABSENCE_META.search(rewrite)) and not ABSENCE_META.search(template)


def _attr(obj, *names):
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def _save(**kw) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({**_state(), **kw}, indent=2), encoding="utf-8")


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline=NL) as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + NL)


def gen() -> None:
    cmd = [
        "rihai", "gen", "--split", "train", "--n", str(N_ROWS), "--seed", str(SEED),
        "--out-dir", str(DIR), "--distractor-rate", str(DISTRACTOR_RATE),
        "--insufficient-share", str(INSUFFICIENT_SHARE), "--sample", "20",
    ]
    subprocess.run(cmd, check=True)
    _save(gen={"n": N_ROWS, "seed": SEED, "insufficient_share": INSUFFICIENT_SHARE,
               "distractor_rate": DISTRACTOR_RATE})


def prepare() -> None:
    """V2 layout: completion = the note (Adaption rewrites it into enhanced_completion),
    prompt = a style line plus the same note. Gold JSON stays local and is joined back by id."""
    rows = []
    for i, r in enumerate(_load(TRAIN)):
        layout = V2_LAYOUTS[i % len(V2_LAYOUTS)]
        prompt = "Style: " + layout + ". Same language and script." + NL + NL + r["text"]
        rows.append({"id": r["id"], "prompt": prompt, "completion": r["text"]})
    _write(REWRITE_IN, rows)
    print(f"wrote {len(rows)} rows to {REWRITE_IN}")


def adapt_kwargs(n: int) -> dict:
    return dict(
        column_mapping={"prompt": "prompt", "completion": "completion"},
        brand_controls={"blueprint": BLUEPRINT_V3},
        recipe_specification={"recipes": {"deduplication": False}},
        job_specification={"max_rows": n},
    )


def upload(ac: AdaptionClient) -> None:
    up = ac.upload_file(REWRITE_IN, name="rihai-main-rewrite-10k")
    ds = _attr(up, "dataset_id", "id")
    _save(rewrite_dataset_id=ds)
    st = ac.wait_for_dataset(ds, timeout=1800)
    print("dataset_id:", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))


def estimate(ac: AdaptionClient) -> None:
    ds = _state()["rewrite_dataset_id"]
    n = len(_load(REWRITE_IN))
    quote = ac.estimate("adapt", ds, **adapt_kwargs(n))
    _save(rewrite_quote=quote)
    print(f"adapt {n} rows (blueprint v3) quote:", quote)


def adapt(ac: AdaptionClient) -> None:
    """BILLABLE: about 1 credit per 100 rows (probe: 5 credits for 500)."""
    ds = _state()["rewrite_dataset_id"]
    n = len(_load(REWRITE_IN))
    if _state().get("rewrite_run_id"):
        raise SystemExit("rewrite already launched; use `fetch` to wait and download")
    run = ac.adapt(ds, note=f"main run rewrite {n} rows blueprint v3", **adapt_kwargs(n))
    _save(rewrite_run_id=_attr(run, "run_id"))
    print("run_id:", _attr(run, "run_id"), "est credits:", _attr(run, "estimated_credits_consumed"))
    fetch(ac)


def fetch(ac: AdaptionClient) -> None:
    """Free: wait for the launched rewrite to finish and download it (never relaunches)."""
    ds = _state()["rewrite_dataset_id"]
    st = ac.wait_for_dataset(ds, timeout=4 * 3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    ac.download_dataset(ds, REWRITE_OUT, file_format="jsonl")
    print("downloaded:", REWRITE_OUT)
    try:
        print("evaluation:", ac.get_evaluation(ds))
    except Exception as exc:  # evaluation is informative only
        print("evaluation unavailable:", str(exc)[:200])


def build(v2: bool = False) -> dict:
    """Keep each rewrite that passes the round-trip check; otherwise keep the template note.
    v2 also drops rewrites that add a 'not mentioned' meta sentence (see ABSENCE_META) and writes
    FINAL_V2 / SUMMARY_V2, leaving the v1 files (used by the first main run) untouched."""
    src = {r["id"]: r for r in _load(TRAIN)}
    rewrites: dict[str, str] = {}
    kinds: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    per_status: dict[str, Counter[str]] = {}
    if REWRITE_OUT.exists():
        for row in _load(REWRITE_OUT):
            s = src.get(row.get("id"))
            if s is None:
                kinds["unjoined"] += 1
                continue
            text, kind = rewritten_note(row, s["text"])
            kinds[kind] += 1
            if kind != "rewritten" or text is None:
                continue
            if v2 and adds_absence_meta(text, s["text"]):
                reasons["absence_meta"] += 1
                continue
            res = check(
                CaseRecord.model_validate(s["record"]),
                text,
                lang=s.get("lang"),
                distractors=(s.get("meta") or {}).get("distractors"),
            )
            if res.ok:
                rewrites[s["id"]] = text.strip()
            else:
                for cat in res.categories():
                    reasons[cat] += 1
    final = []
    for rid, s in src.items():
        note = rewrites.get(rid)
        source = "rewrite" if note else "template"
        status = json.loads(s["completion"]).get("status", "?")
        per_status.setdefault(status, Counter())[source] += 1
        final.append({"id": rid, "prompt": build_prompt(note or s["text"]),
                      "completion": s["completion"], "source": source, "lang": s.get("lang")})
    final_path, summary_path = (FINAL_V2, SUMMARY_V2) if v2 else (FINAL, SUMMARY)
    _write(final_path, [{"prompt": r["prompt"], "completion": r["completion"]} for r in final])
    if not v2:
        _write(TEMPLATE_FINAL, [{"prompt": build_prompt(s["text"]), "completion": s["completion"]}
                                for s in src.values()])
    summary = {
        "rows": len(final),
        "rewrite_rows_returned": dict(kinds),
        "rewrites_kept": len(rewrites),
        "template_rows": len(final) - len(rewrites),
        "drop_reasons": dict(reasons),
        "per_status": {k: dict(v) for k, v in sorted(per_status.items())},
        "per_lang_rewrite": dict(Counter(r["lang"] for r in final if r["source"] == "rewrite")),
        "final_file": str(final_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def upload_final(ac: AdaptionClient) -> None:
    up = ac.upload_file(
        FINAL,
        name="rihai-main-train-10k",
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    ds = _attr(up, "dataset_id", "id")
    _save(final_dataset_id=ds)
    st = ac.wait_for_dataset(ds, timeout=1800)
    print("dataset_id:", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    try:
        print("recommended hyperparams:", ac.recommend_hyperparams(ds, model=MODEL))
    except Exception as exc:
        print("recommend unavailable:", str(exc)[:200])


def launch(ac: AdaptionClient) -> None:
    """BILLABLE: AutoScientist on Qwen3.5-4B."""
    if _state().get("main_run_id"):
        raise SystemExit("main run already launched; use `wait` to wait and download")
    ds = _state()["final_dataset_id"]
    run = ac.autoscientist_create(
        ds,
        model=MODEL,
        training_method="instruction",
        max_iterations=MAX_ITERATIONS,
        note=f"main run {MODEL} ~10.5k rows (rewrites + template fallback), 20% insufficient",
    )
    run_id = _attr(run, "id", "run_id")
    _save(main_run_id=run_id)
    print("run:", run)


def launch_template(ac: AdaptionClient) -> None:
    """Ablation (AutoScientist is not billed): same rows, same model and settings, template notes
    only. The clean original-versus-improved data comparison for Hackyard and the model card."""
    if not _state().get("template_dataset_id"):
        up = ac.upload_file(
            TEMPLATE_FINAL,
            name="rihai-main-train-10k-template-only",
            processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        ds = _attr(up, "dataset_id", "id")
        _save(template_dataset_id=ds)
        st = ac.wait_for_dataset(ds, timeout=1800)
        print("dataset_id:", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    if _state().get("template_run_id"):
        raise SystemExit("template ablation already launched")
    run = ac.autoscientist_create(
        _state()["template_dataset_id"],
        model=MODEL,
        training_method="instruction",
        max_iterations=MAX_ITERATIONS,
        note=f"ablation {MODEL} same 10.5k rows, template notes only (no Adaptive Data)",
    )
    run_id = _attr(run, "id", "run_id")
    _save(template_run_id=run_id)
    print("run:", run)


def launch_v2(ac: AdaptionClient) -> None:
    """Retrain on the v2 file (rewrites with 'not mentioned' meta sentences dropped). Same model and
    settings as the v1 main run and the template ablation, so the three adapters compare cleanly."""
    if not _state().get("final_v2_dataset_id"):
        up = ac.upload_file(
            FINAL_V2,
            name="rihai-main-train-10k-v2",
            processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        ds = _attr(up, "dataset_id", "id")
        _save(final_v2_dataset_id=ds)
        st = ac.wait_for_dataset(ds, timeout=1800)
        print("dataset_id:", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    if _state().get("v2_run_id"):
        raise SystemExit("v2 run already launched; use `wait_v2` to wait and download")
    run = ac.autoscientist_create(
        _state()["final_v2_dataset_id"],
        model=MODEL,
        training_method="instruction",
        max_iterations=MAX_ITERATIONS,
        note=f"main v2 {MODEL} 10.5k rows, rewrites without 'not mentioned' meta sentences",
    )
    _save(v2_run_id=_attr(run, "id", "run_id"))
    print("run:", run)


def _wait_run(ac: AdaptionClient, key: str, sub: str) -> None:
    run_id = _state()[key]
    final = ac.autoscientist_wait(run_id, timeout=24 * 3600)
    print("final:", final)
    out = ADAPTER_DIR.parent / sub
    out.mkdir(parents=True, exist_ok=True)
    path = ac.autoscientist_download(run_id, out / "best.tgz")
    _save(**{key.replace("_run_id", "_adapter"): str(path)})
    print("downloaded:", path)


def wait(ac: AdaptionClient) -> None:
    _wait_run(ac, "main_run_id", ADAPTER_DIR.name)


def wait_template(ac: AdaptionClient) -> None:
    _wait_run(ac, "template_run_id", "template_qwen35_4b")


def wait_v2(ac: AdaptionClient) -> None:
    _wait_run(ac, "v2_run_id", "main_v2_qwen35_4b")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    local = {"gen": gen, "prepare": prepare, "build": build, "build_v2": lambda: build(v2=True)}
    remote = {"upload": upload, "estimate": estimate, "adapt": adapt, "fetch": fetch,
              "upload_final": upload_final, "launch": launch, "wait": wait,
              "launch_template": launch_template, "wait_template": wait_template,
              "launch_v2": launch_v2, "wait_v2": wait_v2}
    if cmd in local:
        local[cmd]()
    elif cmd in remote:
        remote[cmd](AdaptionClient())
    else:
        raise SystemExit(f"unknown command {cmd!r}; one of {[*local, *remote]}")


if __name__ == "__main__":
    main()
