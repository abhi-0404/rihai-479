"""Narrative-direction rewrite experiment (2026-11-28): rewrite toward mess, not polish.

Finding behind it: the V3 rewrite turned half the notes into tidy "Label: value" forms, and the
model trained on it lost to the template-only model on indirect, story-like notes (messy2,
messy3). This run asks Adaption for the opposite direction: realistic, unstructured notes written
by real people, with every fact kept. Training rows are the same 10,500 records as the template
arm; the notes of the rows whose narrative rewrite passes every check replace the template note,
and the training recipe is pinned to the one the template arm and v2 ended with.

Fairness: the blueprint describes real-world mess in general terms. Benchmark notes (frozen,
messy, messy2, messy3) are never sent to Adaption; only rows of data/main/train.jsonl are.

Steps (`uv run --offline python scripts/narr_run.py <step> [tag]`; state in
runs/narr_run_state.json, so nothing launches twice):

  prepare               free: fixed shuffle of the training rows -> probe (first 500) and main
                        (next 5,000) rewrite inputs with persona style lines
  upload <tag>          free: upload data/narr/narr_in_<tag>.jsonl (tag: probe or main)
  estimate <tag>        free: credit quote
  adapt <tag>           BILLABLE: rewrite (refuses above the cap for the tag, or if launched)
  fetch <tag>           free: wait + download
  build                 free: strict filter over every fetched tag, write data/narr/train_narr.jsonl
  launch                AutoScientist Qwen3.5-4B on train_narr, recipe pinned, 1 iteration
  wait                  wait for the run, download the adapter
  status                free
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_v5 as v5  # noqa: E402
import main_run as mr_main  # noqa: E402
from analyse_probe import rewritten_note  # noqa: E402
from night_run import V2_RECIPE  # noqa: E402

from rihai.adaption.client import AdaptionClient  # noqa: E402
from rihai.gen.prompt import build_prompt  # noqa: E402
from rihai.schema import CaseRecord  # noqa: E402
from rihai.verify.roundtrip import check  # noqa: E402

STATE = ROOT / "runs" / "narr_run_state.json"
DIR = ROOT / "data" / "narr"
TRAIN_NARR = DIR / "train_narr.jsonl"
ADAPTER = ROOT / "runs" / "autoscientist" / "narr_qwen35_4b"
SEED = 1128
SIZES = {"probe": 500, "main": 5000}
CAPS = {"probe": 10.0, "main": 60.0}  # credits; a quote above the cap is not launched

PERSONAS = (
    "a relative's WhatsApp message to the legal aid helpline",
    "a voice-note transcript of a family member talking",
    "a para-legal volunteer's quick diary note after a jail visit",
    "an application written for him by a fellow prisoner",
    "a hurried NGO intake note in free text",
    "a legal aid lawyer's short case-diary entry",
)

BLUEPRINT_NARR = (
    "Rewrite the case note as a realistic, unstructured note written by a real person in India, "
    "in the voice named in the instruction (a relative's WhatsApp message, a voice-note "
    "transcript, a para-legal volunteer's diary, a fellow prisoner's application, a hurried NGO "
    "intake note, or a legal aid lawyer's diary). Write flowing sentences the way such a person "
    "writes or talks, not a form: do not write lines of the kind 'Label: value', no lists, no "
    "headings, no markdown. Tell the facts as events in everyday words: for example say when the "
    "police took him or when he was arrested, rather than a field such as 'Date of arrest'. The "
    "facts may come in any order, mixed with a few ordinary details of the person's life "
    "(family, health, work, money, the jail visit) that add no new legal fact. Write in the same "
    "language and the same script as the note (English; Hindi in Devanagari; or Hindi in Roman "
    "letters). A note in English stays entirely in English, with no Hindi words; a note in Hindi "
    "may use common English legal words. Do not translate and do not switch language or script. "
    "Every note must contain the arrest (custody) date and the date the note is "
    "written (the reference date), each copied exactly as written, and must make clear which is "
    "which. Copy every other date (FIR, next hearing, bail, remand, chargesheet, old case) exactly "
    "as written, keep each date with the event it belongs to, and add no date. Keep every section "
    "number with its code (BNS or IPC) exactly as written, and add no section. If the note says "
    "the person was never convicted before, or was convicted before, say that clearly in your own "
    "words in one sentence. If the note says another case is pending, or none is pending, say "
    "that clearly in your own words in one sentence. If the note does not say either of these, "
    "do not mention previous record or other cases at all, and never write that something is "
    "unknown, not known or not mentioned. Add no name, case, place, number or fact that is not "
    "in the note. Return only the rewritten note, never JSON."
)

FIELD_LINE = re.compile(r"(?m)^[^:\n]{2,40}:\s*\S")
# Probe finding: 72 of 167 English notes came back as Roman Hindi (same script, so the round-trip
# script check passes). Share of common Hindi function words among Latin words: English template
# notes have a median of 0, Roman Hindi ones about 0.31.
HINDI_FN = re.compile(
    r"\b(hai|hain|ko|ka|ki|ke|ne|tha|thi|aur|mein|nahi|uska|uski|woh|yeh|se|par|abhi|koi|bhi)\b",
    re.I,
)


def hindi_share(text: str) -> float:
    return len(HINDI_FN.findall(text)) / max(1, len(re.findall(r"[A-Za-z]+", text)))


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8-sig")) if STATE.exists() else {}


def _save(**kw) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({**_state(), **kw}, indent=2), encoding="utf-8")


_attr, _load, _write = mr_main._attr, mr_main._load, mr_main._write


def _in(tag: str) -> Path:
    return DIR / f"narr_in_{tag}.jsonl"


def _out(tag: str) -> Path:
    return DIR / f"narr_out_{tag}.jsonl"


def _kwargs(n: int) -> dict:
    kw = mr_main.adapt_kwargs(n)
    kw["brand_controls"] = {"blueprint": BLUEPRINT_NARR}
    return kw


def prepare() -> None:
    rows = _load(mr_main.TRAIN)
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    start = 0
    for tag, n in SIZES.items():
        out = []
        for k, i in enumerate(order[start:start + n]):
            r = rows[i]
            style = PERSONAS[k % len(PERSONAS)]
            prompt = f"Voice: {style}. Same language and script.\n\n{r['text']}"
            out.append({"id": r["id"], "prompt": prompt, "completion": r["text"]})
        _write(_in(tag), out)
        print(f"{tag}: wrote {len(out)} rows to {_in(tag)}")
        start += n


def upload(ac: AdaptionClient, tag: str) -> None:
    key = f"{tag}_dataset_id"
    if _state().get(key):
        print("already uploaded:", _state()[key])
        return
    up = ac.upload_file(_in(tag), name=f"rihai-narr-{tag}")
    ds = _attr(up, "dataset_id", "id")
    _save(**{key: ds})
    st = ac.wait_for_dataset(ds, timeout=1800)
    print(f"{tag} dataset:", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))


def estimate(ac: AdaptionClient, tag: str) -> float | None:
    n = len(_load(_in(tag)))
    quote = ac.estimate("adapt", _state()[f"{tag}_dataset_id"], **_kwargs(n))
    _save(**{f"{tag}_quote": quote})
    print(f"adapt {n} rows (narrative blueprint, {tag}) quote:", quote)
    return quote


def adapt(ac: AdaptionClient, tag: str) -> None:
    if _state().get(f"{tag}_run_id"):
        raise SystemExit(f"{tag} rewrite already launched; use fetch {tag}")
    quote = estimate(ac, tag)
    if quote is None or quote > CAPS[tag]:
        raise SystemExit(f"quote {quote} is above the cap {CAPS[tag]}; not launched")
    n = len(_load(_in(tag)))
    run = ac.adapt(_state()[f"{tag}_dataset_id"], note=f"narrative rewrite {n} rows ({tag})",
                   **_kwargs(n))
    _save(**{f"{tag}_run_id": _attr(run, "run_id")})
    print(f"{tag} run:", _attr(run, "run_id"), "est credits:",
          _attr(run, "estimated_credits_consumed"))


def fetch(ac: AdaptionClient, tag: str) -> None:
    ds = _state()[f"{tag}_dataset_id"]
    st = ac.wait_for_dataset(ds, timeout=4 * 3600)
    print("status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    ac.download_dataset(ds, _out(tag), file_format="jsonl")
    print("downloaded:", _out(tag))


def judge_rewrite(text: str, s: dict) -> str | None:
    """None when the narrative rewrite is kept, else the first failing check."""
    if s.get("lang") == "en" and hindi_share(text) > 0.12:
        return "language_switch"
    if mr_main.adds_absence_meta(text, s["text"]) or v5.meta_bad(text, s["text"]):
        return "absence_meta"
    if v5.leak_neg(text, s["record"]):
        return "negated_null_fact"
    role = v5.date_role_bad(text, s["record"])
    if role:
        return f"date_role_{role}"
    if len(FIELD_LINE.findall(text)) >= 3:
        return "form_shaped"
    res = check(CaseRecord.model_validate(s["record"]), text, lang=s.get("lang"),
                distractors=(s.get("meta") or {}).get("distractors"))
    if not res.ok:
        return "roundtrip_" + "+".join(sorted(res.categories()))
    return None


def build() -> dict:
    src = {r["id"]: r for r in _load(mr_main.TRAIN)}
    kept: dict[str, str] = {}
    reasons: Counter[str] = Counter()
    per_tag: dict[str, dict] = {}
    for tag in SIZES:
        if not _out(tag).exists():
            continue
        t_kept = t_seen = 0
        for row in _load(_out(tag)):
            s = src.get(row.get("id"))
            if s is None:
                reasons["unjoined"] += 1
                continue
            t_seen += 1
            text, kind = rewritten_note(row, s["text"])
            if kind != "rewritten" or text is None:
                reasons[kind] += 1
                continue
            why = judge_rewrite(text.strip(), s)
            if why:
                reasons[why.split("+")[0]] += 1
                continue
            kept[s["id"]] = text.strip()
            t_kept += 1
        per_tag[tag] = {"rows": t_seen, "kept": t_kept,
                        "keep_rate": round(t_kept / t_seen, 3) if t_seen else None}
    # Balance: rows with a null fact pass the filter less often (probe: 55% against 86%). Keep both
    # groups at the same rate, or the narrative style would come to mean "every fact stated" (the
    # uneven filter is what made v2 over-cautious). Deterministic subsample of the larger group.
    def has_null(rid: str) -> bool:
        r = src[rid]["record"]
        return None in (r["custody_start"], r["first_time_offender"], r["other_pending_cases"])

    sampled = [row["id"] for tag in SIZES if _out(tag).exists() for row in _load(_out(tag))
               if row.get("id") in src]
    groups = {g: [rid for rid in sampled if has_null(rid) == g] for g in (True, False)}
    kept_g = {g: [rid for rid in groups[g] if rid in kept] for g in groups}
    rate = min(len(kept_g[g]) / len(groups[g]) for g in groups if groups[g])
    balance = {}
    for g in groups:
        target = round(rate * len(groups[g]))
        keep_ids = sorted(kept_g[g])
        random.Random(SEED + int(g)).shuffle(keep_ids)
        for rid in keep_ids[target:]:
            del kept[rid]
        balance["null_fact" if g else "all_stated"] = {
            "sampled": len(groups[g]), "passed": len(kept_g[g]), "used": min(target, len(keep_ids))}
    rows = [{"prompt": build_prompt(kept.get(rid) or s["text"]), "completion": s["completion"]}
            for rid, s in src.items()]
    _write(TRAIN_NARR, rows)
    cats = Counter(src[rid]["meta"]["category"] for rid in kept)
    langs = Counter(src[rid]["lang"] for rid in kept)
    summary = {"rows": len(rows), "narrative_rewrites_kept": len(kept),
               "template_rows": len(rows) - len(kept), "per_tag": per_tag,
               "balance": balance, "balanced_keep_rate": round(rate, 3),
               "drop_reasons": dict(reasons.most_common()), "kept_by_category": dict(cats),
               "kept_by_lang": dict(langs), "file": str(TRAIN_NARR.relative_to(ROOT))}
    (DIR / "narr_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def launch(ac: AdaptionClient) -> None:
    if _state().get("run_id"):
        raise SystemExit(f"already launched: {_state()['run_id']}")
    if not _state().get("train_dataset_id"):
        up = ac.upload_file(TRAIN_NARR, name="rihai-train-narr-10k", processing_mode="raw",
                            column_mapping={"prompt": "prompt", "completion": "completion"})
        ds = _attr(up, "dataset_id", "id")
        _save(train_dataset_id=ds)
        st = ac.wait_for_dataset(ds, timeout=1800)
        print("train dataset", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    run = ac.autoscientist_create(
        _state()["train_dataset_id"], model="Qwen/Qwen3.5-4B", training_method="instruction",
        max_iterations=1, hyperparams=V2_RECIPE,
        note="narr: template rows + narrative-direction Adaption rewrites, v2/template recipe pinned",
    )
    _save(run_id=_attr(run, "id", "run_id"))
    print("narr run launched:", _attr(run, "id", "run_id"), _attr(run, "status"))


def wait(ac: AdaptionClient) -> None:
    run_id = _state()["run_id"]
    final = ac.autoscientist_wait(run_id, timeout=24 * 3600)
    print("final:", final)
    ADAPTER.mkdir(parents=True, exist_ok=True)
    path = ac.autoscientist_download(run_id, ADAPTER / "best.tgz")
    _save(adapter=str(path), winrate=_attr(final, "best_win_rate"))
    print("downloaded:", path)


def status(ac: AdaptionClient) -> None:
    st = _state()
    print(json.dumps(st, indent=2))
    for tag in SIZES:
        if st.get(f"{tag}_dataset_id"):
            print(tag, _attr(ac.get_status(st[f"{tag}_dataset_id"]), "status"))
    if st.get("run_id"):
        r = ac.autoscientist_get(st["run_id"])
        print("run", _attr(r, "status"), "best win rate:", _attr(r, "best_win_rate"))


def main() -> None:
    cmd, *rest = sys.argv[1:] or [""]
    tagged = {"upload": upload, "estimate": estimate, "adapt": adapt, "fetch": fetch}
    if cmd == "prepare":
        prepare()
    elif cmd == "build":
        build()
    elif cmd in tagged:
        if not rest or rest[0] not in SIZES:
            raise SystemExit(f"{cmd} needs a tag: {list(SIZES)}")
        tagged[cmd](AdaptionClient(), rest[0])
    elif cmd in {"launch": 1, "wait": 1, "status": 1}:
        {"launch": launch, "wait": wait, "status": status}[cmd](AdaptionClient())
    else:
        raise SystemExit("unknown command; see the module docstring")


if __name__ == "__main__":
    main()
