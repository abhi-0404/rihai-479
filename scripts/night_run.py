"""Overnight run (2026-11-27): more models and data on Adaption, all reusable for the final entry.

Steps (`.venv\\Scripts\\python.exe scripts\\night_run.py <step>`; state in
runs/night_run_state.json, so every step can be resumed and no launch happens twice):

  launch_2b      AutoScientist Qwen3.5-2B on the v2 train file (not billed at present)
  launch_9b      AutoScientist Qwen3.5-9B on the v2 train file (not billed at present)
  mr_prepare     free: pick MR_N train rows (en + hi notes) for Marathi translation
  mr_upload      free: upload them
  mr_estimate    free: credit quote for translate -> mr
  mr_translate   BILLABLE: translate (refuses above MAX_MR_CREDITS or if already launched)
  mr_fetch       free: wait + download the translated dataset
  mr_build       free: round-trip check every Marathi note, write v2 + Marathi train file
  launch_mr      AutoScientist Qwen3.5-4B on v2 + Marathi (not billed at present)
  v4_upload / v4_estimate   free: upload the rewrite input again, quote a BLUEPRINT_V4 rewrite
  v4_adapt       BILLABLE: rewrite with BLUEPRINT_V4 (refuses above MAX_V4_CREDITS)
  v4_fetch / v4_build       free: download, round-trip filter (with the v2 meta-line filter)
  launch_v4      AutoScientist Qwen3.5-4B on the v4 train file
  launch_v5      AutoScientist Qwen3.5-4B on data/night/train_v5.jsonl (scripts/build_v5.py)
  wait <key>     wait for a run (key: run_2b, run_9b, run_mr, run_v4, run_v5), download it
  status         print every run's status (free)

The frozen test split and the test templates never go to Adaption: everything here is built from
data/main/train.jsonl (training seed 4790).
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import main_run as mr_main  # noqa: E402
from analyse_probe import rewritten_note  # noqa: E402
from week1_probe import BLUEPRINT_V3  # noqa: E402

from rihai.adaption.client import AdaptionClient  # noqa: E402
from rihai.gen.prompt import build_prompt  # noqa: E402
from rihai.schema import CaseRecord  # noqa: E402
from rihai.verify.roundtrip import check  # noqa: E402

STATE = ROOT / "runs" / "night_run_state.json"
DIR = ROOT / "data" / "night"
ADAPTERS = ROOT / "runs" / "autoscientist"
MAX_ITERATIONS = 5

MR_N = 3000
MR_SEED = 2711
MAX_MR_CREDITS = 80.0
MAX_V4_CREDITS = 130.0
MR_IN = DIR / "mr_in.jsonl"
MR_OUT = DIR / "mr_out.jsonl"
TRAIN_MR = DIR / "train_v2_mr.jsonl"
V4_OUT = DIR / "rewrite_out_v4.jsonl"
TRAIN_V4 = DIR / "train_v4.jsonl"
TRAIN_V5 = DIR / "train_v5.jsonl"  # built by scripts/build_v5.py (2026-11-28)
# v5b: the same build after the review fix (date-role check), copied so the upload is pinned
TRAIN_V5B = DIR / "train_v5b.jsonl"

BLUEPRINT_V4 = BLUEPRINT_V3 + (
    " Never write that a fact is not mentioned, not known, not stated, unclear or unavailable, in "
    "any language or script (for example 'Pending cases: Not mentioned', 'का उल्लेख नहीं है', "
    "'jaankari nahi'). If the original note does not give a fact, leave that fact out completely."
)

RUNS = {  # key -> (model, dataset state key, adapter folder)
    "run_2b": ("Qwen/Qwen3.5-2B", "v2", "v2_qwen35_2b"),
    # one training run per dataset at a time (409 TRAINING_LAUNCH_IN_FLIGHT): own upload of v2
    "run_9b": ("Qwen/Qwen3.5-9B", "v2_9b_dataset_id", "v2_qwen35_9b"),
    "run_mr": ("Qwen/Qwen3.5-4B", "mr_train_dataset_id", "v2mr_qwen35_4b"),
    "run_v4": ("Qwen/Qwen3.5-4B", "v4_train_dataset_id", "v4_qwen35_4b"),
    "run_v5": ("Qwen/Qwen3.5-4B", "v5_train_dataset_id", "v5_qwen35_4b"),
    "run_v5b": ("Qwen/Qwen3.5-4B", "v5b_train_dataset_id", "v5b_qwen35_4b"),
    "run_v5c": ("Qwen/Qwen3.5-4B", "v5b_train_dataset_id", "v5c_qwen35_4b"),
}


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8-sig")) if STATE.exists() else {}


def _save(**kw) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({**_state(), **kw}, indent=2), encoding="utf-8")


_attr, _load, _write = mr_main._attr, mr_main._load, mr_main._write


def _dataset_for(source: str) -> str:
    if source == "v2":
        return mr_main._state()["final_v2_dataset_id"]
    return _state()[source]


def _launch(ac: AdaptionClient, key: str, note: str) -> None:
    if _state().get(key):
        raise SystemExit(f"{key} already launched: {_state()[key]}")
    model, source, _ = RUNS[key]
    run = ac.autoscientist_create(
        _dataset_for(source), model=model, training_method="instruction",
        max_iterations=MAX_ITERATIONS, note=note,
    )
    _save(**{key: _attr(run, "id", "run_id")})
    print(key, "launched:", _attr(run, "id", "run_id"), _attr(run, "status"))


def launch_2b(ac: AdaptionClient) -> None:
    _launch(ac, "run_2b", "v2 data, Qwen3.5-2B (edge model)")


def launch_9b(ac: AdaptionClient) -> None:
    _upload_raw(ac, mr_main.FINAL_V2, "rihai-main-train-10k-v2-9b", "v2_9b_dataset_id")
    _launch(ac, "run_9b", "v2 data, Qwen3.5-9B (largest under 10B)")


def _upload_raw(ac: AdaptionClient, path: Path, name: str, key: str) -> str:
    if _state().get(key):
        return _state()[key]
    up = ac.upload_file(path, name=name, processing_mode="raw",
                        column_mapping={"prompt": "prompt", "completion": "completion"})
    ds = _attr(up, "dataset_id", "id")
    _save(**{key: ds})
    st = ac.wait_for_dataset(ds, timeout=1800)
    print(key, ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    return ds


# ---------- Marathi ----------

def mr_prepare() -> None:
    rows = [r for r in _load(mr_main.TRAIN) if r.get("lang") in ("en", "hi")]
    random.Random(MR_SEED).shuffle(rows)
    pick = rows[:MR_N]
    _write(MR_IN, [{"id": r["id"], "prompt": r["text"], "completion": r["text"]} for r in pick])
    print(f"wrote {len(pick)} rows to {MR_IN}:", dict(Counter(r["lang"] for r in pick)))


def mr_upload(ac: AdaptionClient) -> None:
    # raw mode: a default upload waits for column selection and translate refuses it (409)
    if _state().get("mr_dataset_id"):
        print("already uploaded:", _state()["mr_dataset_id"])
        return
    up = ac.upload_file(MR_IN, name="rihai-mr-translate-3k-raw", processing_mode="raw",
                        column_mapping={"prompt": "prompt", "completion": "completion"})
    ds = _attr(up, "dataset_id", "id")
    _save(mr_dataset_id=ds)
    st = ac.wait_for_dataset(ds, timeout=1800)
    print("mr dataset:", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))


def mr_estimate(ac: AdaptionClient) -> float | None:
    quote = ac.estimate("translate", _state()["mr_dataset_id"], sample_rate=1.0, languages=["mr"])
    _save(mr_quote=quote)
    print("translate -> mr quote (credits):", quote)
    return quote


def mr_translate(ac: AdaptionClient) -> None:
    if _state().get("mr_translate_dataset_id"):
        raise SystemExit("translate already launched; use mr_fetch")
    quote = mr_estimate(ac)
    if quote is None or quote > MAX_MR_CREDITS:
        raise SystemExit(f"quote {quote} is above the cap {MAX_MR_CREDITS}; not launched")
    resp = ac.translate(_state()["mr_dataset_id"], sample_rate=1.0, languages=["mr"],
                        note=f"Marathi translation of {MR_N} train notes")
    out = _attr(resp, "dataset_id", "id")
    _save(mr_translate_dataset_id=out)
    print("translate launched, output dataset:", out,
          "est credits:", _attr(resp, "estimated_credits_consumed"))


def mr_fetch(ac: AdaptionClient) -> None:
    ds = _state()["mr_translate_dataset_id"]
    st = ac.wait_for_dataset(ds, timeout=4 * 3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    ac.download_dataset(ds, MR_OUT, file_format="jsonl")
    print("downloaded:", MR_OUT)


def _devanagari_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("ऀ" <= c <= "ॿ" for c in letters) / max(1, len(letters))


def mr_build() -> dict:
    """Keep a translated note only when it differs from its source, is in Devanagari, and passes
    the round-trip check as Marathi. Writes the v2 train rows plus the kept Marathi rows."""
    # Output layout (translate): every source row comes back with target_language_code "original"
    # and its translation with "mr"; the pair shares translation_join_id. In the "mr" row the
    # Marathi text is in original_completion (enhanced_completion is null). The id column is not
    # kept, so a source row is found by its note text.
    by_text = {r["text"].strip(): r for r in _load(mr_main.TRAIN)}
    out = _load(MR_OUT)
    origin = {r["translation_join_id"]: by_text.get((r.get("original_completion") or "").strip())
              for r in out if r.get("target_language_code") == "original"}
    kept: list[dict] = []
    reasons: Counter[str] = Counter()
    seen = Counter()
    for row in out:
        if row.get("target_language_code") != "mr":
            continue
        s = origin.get(row.get("translation_join_id"))
        if s is None:
            reasons["unjoined"] += 1
            continue
        text = row.get("enhanced_completion") or row.get("original_completion") or ""
        if not isinstance(text, str) or text.strip() == s["text"].strip():
            seen["source_copy"] += 1
            continue
        if _devanagari_share(text) < 0.6:
            reasons["not_devanagari"] += 1
            continue
        if mr_main.adds_absence_meta(text, s["text"]):
            reasons["absence_meta"] += 1
            continue
        res = check(CaseRecord.model_validate(s["record"]), text, lang="mr",
                    distractors=(s.get("meta") or {}).get("distractors"))
        if res.ok:
            kept.append({"prompt": build_prompt(text.strip()), "completion": s["completion"]})
        else:
            for cat in res.categories():
                reasons[cat] += 1
    base = _load(mr_main.FINAL_V2)
    _write(TRAIN_MR, base + kept)
    summary = {"mr_rows_returned": sum(seen.values()) + len(kept) + sum(reasons.values()),
               "source_copies": seen["source_copy"], "mr_kept": len(kept),
               "drop_reasons": dict(reasons), "train_rows": len(base) + len(kept),
               "file": str(TRAIN_MR)}
    (DIR / "mr_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def launch_mr(ac: AdaptionClient) -> None:
    _upload_raw(ac, TRAIN_MR, "rihai-train-v2-plus-marathi", "mr_train_dataset_id")
    _launch(ac, "run_mr", "v2 data + round-trip-checked Marathi translations, Qwen3.5-4B")


# ---------- v4 rewrite ----------

def _v4_kwargs(n: int) -> dict:
    kw = mr_main.adapt_kwargs(n)
    kw["brand_controls"] = {"blueprint": BLUEPRINT_V4}
    return kw


def v4_upload(ac: AdaptionClient) -> None:
    if _state().get("v4_dataset_id"):
        print("already uploaded:", _state()["v4_dataset_id"])
        return
    up = ac.upload_file(mr_main.REWRITE_IN, name="rihai-main-rewrite-10k-v4")
    ds = _attr(up, "dataset_id", "id")
    _save(v4_dataset_id=ds)
    st = ac.wait_for_dataset(ds, timeout=1800)
    print("v4 dataset:", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))


def v4_estimate(ac: AdaptionClient) -> float | None:
    n = len(_load(mr_main.REWRITE_IN))
    quote = ac.estimate("adapt", _state()["v4_dataset_id"], **_v4_kwargs(n))
    _save(v4_quote=quote)
    print(f"adapt {n} rows (blueprint v4) quote:", quote)
    return quote


def v4_adapt(ac: AdaptionClient) -> None:
    if _state().get("v4_run_id"):
        raise SystemExit("v4 rewrite already launched; use v4_fetch")
    quote = v4_estimate(ac)
    if quote is None or quote > MAX_V4_CREDITS:
        raise SystemExit(f"quote {quote} is above the cap {MAX_V4_CREDITS}; not launched")
    n = len(_load(mr_main.REWRITE_IN))
    run = ac.adapt(_state()["v4_dataset_id"], note=f"rewrite {n} rows blueprint v4",
                   **_v4_kwargs(n))
    _save(v4_run_id=_attr(run, "run_id"))
    print("v4 run:", _attr(run, "run_id"), "est credits:", _attr(run, "estimated_credits_consumed"))


def v4_fetch(ac: AdaptionClient) -> None:
    ds = _state()["v4_dataset_id"]
    st = ac.wait_for_dataset(ds, timeout=4 * 3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    ac.download_dataset(ds, V4_OUT, file_format="jsonl")
    print("downloaded:", V4_OUT)


def v4_build() -> dict:
    src = {r["id"]: r for r in _load(mr_main.TRAIN)}
    rewrites: dict[str, str] = {}
    reasons: Counter[str] = Counter()
    for row in _load(V4_OUT):
        s = src.get(row.get("id"))
        if s is None:
            reasons["unjoined"] += 1
            continue
        text, kind = rewritten_note(row, s["text"])
        if kind != "rewritten" or text is None:
            reasons[kind] += 1
            continue
        if mr_main.adds_absence_meta(text, s["text"]):
            reasons["absence_meta"] += 1
            continue
        res = check(CaseRecord.model_validate(s["record"]), text, lang=s.get("lang"),
                    distractors=(s.get("meta") or {}).get("distractors"))
        if res.ok:
            rewrites[s["id"]] = text.strip()
        else:
            for cat in res.categories():
                reasons[cat] += 1
    rows = [{"prompt": build_prompt(rewrites.get(rid) or s["text"]), "completion": s["completion"]}
            for rid, s in src.items()]
    _write(TRAIN_V4, rows)
    summary = {"rows": len(rows), "rewrites_kept": len(rewrites),
               "template_rows": len(rows) - len(rewrites), "drop_reasons": dict(reasons),
               "file": str(TRAIN_V4)}
    (DIR / "v4_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def launch_v4(ac: AdaptionClient) -> None:
    _upload_raw(ac, TRAIN_V4, "rihai-main-train-10k-v4", "v4_train_dataset_id")
    _launch(ac, "run_v4", "v4 rewrite (blueprint forbids 'not mentioned' lines), Qwen3.5-4B")


def launch_v5(ac: AdaptionClient) -> None:
    _upload_raw(ac, TRAIN_V5, "rihai-train-v5-balanced-22k", "v5_train_dataset_id")
    _launch(ac, "run_v5", "v5: template + filter-balanced rewrites + Marathi, Qwen3.5-4B")


def launch_v5b(ac: AdaptionClient) -> None:
    _upload_raw(ac, TRAIN_V5B, "rihai-train-v5b-date-role-22k", "v5b_train_dataset_id")
    _launch(ac, "run_v5b", "v5b: v5 plus date-role check (review fix), Qwen3.5-4B")


# v2 and template runs both ended with these (read back from the API); v5b's AutoScientist run
# stopped after 1 iteration at lr 1e-5, 1 epoch, r16, so v5c pins the v2 recipe to isolate the data.
V2_RECIPE = {"training_type": "lora", "n_epochs": 3, "learning_rate": 1e-4, "lora_r": 32,
             "lora_alpha": 64, "warmup_ratio": 0.1, "min_lr_ratio": 0.1, "train_on_inputs": False}


def launch_v5c(ac: AdaptionClient) -> None:
    if _state().get("run_v5c"):
        raise SystemExit(f"run_v5c already launched: {_state()['run_v5c']}")
    run = ac.autoscientist_create(
        _dataset_for("v5b_train_dataset_id"), model="Qwen/Qwen3.5-4B",
        training_method="instruction", max_iterations=1, hyperparams=V2_RECIPE,
        note="v5c: v5b data with the v2 recipe pinned (r32, lr 1e-4, 3 epochs), Qwen3.5-4B",
    )
    _save(run_v5c=_attr(run, "id", "run_id"))
    print("run_v5c launched:", _attr(run, "id", "run_id"), _attr(run, "status"))


# ---------- shared ----------

def wait(ac: AdaptionClient, key: str) -> None:
    run_id = _state()[key]
    final = ac.autoscientist_wait(run_id, timeout=24 * 3600)
    print("final:", final)
    out = ADAPTERS / RUNS[key][2]
    out.mkdir(parents=True, exist_ok=True)
    path = ac.autoscientist_download(run_id, out / "best.tgz")
    _save(**{key.replace("run_", "adapter_"): str(path),
             key.replace("run_", "winrate_"): _attr(final, "best_win_rate")})
    print("downloaded:", path)


def status(ac: AdaptionClient) -> None:
    for key in RUNS:
        if _state().get(key):
            r = ac.autoscientist_get(_state()[key])
            print(key, _attr(r, "status"), "iterations:", _attr(r, "iterations_completed"),
                  "best win rate:", _attr(r, "best_win_rate"))
    for key in ("mr_translate_dataset_id", "v4_dataset_id"):
        if _state().get(key):
            print(key, _attr(ac.get_status(_state()[key]), "status"))


def main() -> None:
    cmd, *rest = sys.argv[1:] or [""]
    local = {"mr_prepare": mr_prepare, "mr_build": mr_build, "v4_build": v4_build}
    remote = {"launch_2b": launch_2b, "launch_9b": launch_9b, "mr_upload": mr_upload,
              "mr_estimate": mr_estimate, "mr_translate": mr_translate, "mr_fetch": mr_fetch,
              "launch_mr": launch_mr, "v4_upload": v4_upload, "v4_estimate": v4_estimate,
              "v4_adapt": v4_adapt, "v4_fetch": v4_fetch, "launch_v4": launch_v4,
              "launch_v5": launch_v5, "launch_v5b": launch_v5b,
              "launch_v5c": launch_v5c, "status": status}
    if cmd in local:
        local[cmd]()
    elif cmd in remote:
        remote[cmd](AdaptionClient())
    elif cmd == "wait" and rest:
        wait(AdaptionClient(), rest[0])
    else:
        raise SystemExit(f"unknown command {cmd!r}; one of {[*local, *remote, 'wait <key>']}")


if __name__ == "__main__":
    main()
