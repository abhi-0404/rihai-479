"""Build DPO preference pairs (prompt, chosen, rejected) from the training notes we already have.

Prompts: every v2 training note (10,500), every Marathi note (2,241) and every v4 rewrite whose
wording differs from v2 (about 9,400): one pair per note, about 22,100 pairs (platform minimum
12,000). No eval note is used: the messy set, the Marathi dev set and the frozen bench never enter.

chosen   = the gold JSON (sampler record + rule engine), exactly the SFT completion.
rejected = a WRONG answer built by corrupting the gold facts in one realistic way and re-running
           the rule engine, so the rejected JSON is internally consistent but wrong for the note.
           Error kinds, weighted towards what the messy eval showed (false "not enough
           information" when a fact is stated indirectly):
  false_null      a stated fact (arrest date, conviction flag, pending flag, offences) set to null
  invented        a fact the note does NOT state filled in (balances false_null, so the model is
                  not pushed to guess)
  fir_as_arrest   the FIR date used as the arrest date
  distractor_date a hearing / remand / bail / chargesheet date used as the arrest date
  co_accused      the co-accused's sections added to the accused's offences
  old_case        an old acquittal/discharge read as a conviction or as a pending case
  flag_flip       the conviction or pending flag flipped
  arithmetic      right facts, wrong status/date (no engine: a calculation slip)
Only kinds that apply to the row are drawn. Deterministic (seed 479).

Output (data/dpo/): pairs.jsonl (with id, source, lang, kind) and dpo_adaption.jsonl (prompt,
chosen, rejected only, for upload), plus dpo_summary.json.

Run: uv run --offline python scripts/dpo_build.py
"""

from __future__ import annotations

import datetime as dt
import json
import random
from collections import Counter
from pathlib import Path

from rihai.gen.prompt import gold_completion
from rihai.gen.sampler import default_pool
from rihai.rules.bnss479 import Section479Engine
from rihai.schema import CaseRecord, Code, Offence, Status, Verdict
from rihai.verify.dedup import compare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "dpo"
SEED = 479
WEIGHTS = {
    "false_null": 0.18,
    "invented": 0.18,
    "fir_as_arrest": 0.10,
    "distractor_date": 0.08,
    "co_accused": 0.10,
    "old_case": 0.07,
    "flag_flip": 0.10,
    "arithmetic": 0.07,
}
EVAL_FILES = [
    "data/bench_messy/messy.jsonl",
    "data/bench_dev/dev_mr.jsonl",
    "bench_frozen/dev.jsonl",
    "bench_frozen/core.jsonl",
    "bench_frozen/marathi.jsonl",
    "bench_frozen/trackb.jsonl",
    "bench_frozen/counterfactual.jsonl",
]
PROMPT_MARK = "\n\nCase note:\n"
ENGINE = Section479Engine()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _table() -> dict[tuple[str, str], tuple[float | None, bool]]:
    return {
        (s.code.value, s.section): (s.max_years, s.life_or_death) for s in default_pool().sections
    }


TABLE = _table()


def _answer(record: CaseRecord) -> str:
    return gold_completion(record, ENGINE.evaluate(record))


def _with(record: CaseRecord, **changes) -> CaseRecord:
    return record.model_copy(update=changes)


def corrupt(kind: str, rec: CaseRecord, meta: dict, rng: random.Random) -> str | None:
    """The rejected JSON for `kind`, or None if the kind does not apply to this row."""
    distractors = meta.get("distractors") or []
    if kind == "false_null":
        options = [f for f in ("custody_start", "first_time_offender", "other_pending_cases")
                   if getattr(rec, f) is not None]
        if rec.offences:
            options.append("offences")
        if not options:
            return None
        field = rng.choice(options)
        return _answer(_with(rec, **{field: [] if field == "offences" else None}))
    if kind == "invented":
        options = [f for f in ("custody_start", "first_time_offender", "other_pending_cases")
                   if getattr(rec, f) is None]
        if not options:
            return None
        # Half the time fill every missing fact, so the rejected answer really leaves
        # INSUFFICIENT_INFO (a guessed verdict), not just a different list of missing facts.
        fields = options if rng.random() < 0.5 else [rng.choice(options)]
        changes = {}
        for field in fields:
            if field == "custody_start":
                changes[field] = rec.fir_date or rec.reference_date - dt.timedelta(
                    days=rng.randint(200, 900)
                )
            elif field == "first_time_offender":
                changes[field] = True
            else:
                changes[field] = False
        return _answer(_with(rec, **changes))
    if kind == "fir_as_arrest":
        if rec.fir_date and rec.custody_start and rec.fir_date != rec.custody_start:
            return _answer(_with(rec, custody_start=rec.fir_date))
        return None
    if kind == "distractor_date":
        dates = [d["date"] for d in distractors if d.get("date")]
        dates = [dt.date.fromisoformat(d) for d in dates]
        dates = [d for d in dates if rec.custody_start and d != rec.custody_start
                 and d <= rec.reference_date]
        if not dates:
            return None
        return _answer(_with(rec, custody_start=rng.choice(dates)))
    if kind == "co_accused":
        extra = []
        for d in distractors:
            if d["kind"] != "co_accused":
                continue
            for code, section in d.get("sections") or []:
                info = TABLE.get((code, section))
                if info is None:
                    continue
                extra.append(Offence(code=Code(code), section=section,
                                     max_years=info[0], life_or_death=info[1]))
        have = {(o.code, o.section) for o in rec.offences}
        extra = [o for o in extra if (o.code, o.section) not in have]
        if not extra:
            return None
        return _answer(_with(rec, offences=[*rec.offences, *extra]))
    if kind == "old_case":
        if not any(d["kind"] == "old_case" for d in distractors):
            return None
        wrong = {"first_time_offender": False, "other_pending_cases": True}
        options = [f for f, v in wrong.items() if getattr(rec, f) != v]
        if not options:
            return None
        field = rng.choice(options)
        return _answer(_with(rec, **{field: wrong[field]}))
    if kind == "flag_flip":
        options = [f for f in ("first_time_offender", "other_pending_cases")
                   if getattr(rec, f) is not None]
        if not options:
            return None
        field = rng.choice(options)
        return _answer(_with(rec, **{field: not getattr(rec, field)}))
    if kind == "arithmetic":
        v = ENGINE.evaluate(rec)
        if v.status == Status.ELIGIBLE_ON_DATE:
            wrong = v.model_copy(update={"status": Status.ELIGIBLE_NOW})
        elif v.status == Status.ELIGIBLE_NOW and v.eligible_from:
            shift = dt.timedelta(days=rng.randint(60, 400))
            later = max(v.eligible_from + shift, rec.reference_date + dt.timedelta(days=30))
            wrong = v.model_copy(update={"status": Status.ELIGIBLE_ON_DATE,
                                         "eligible_from": later})
        else:
            return None
        return gold_completion(rec, Verdict.model_validate(wrong.model_dump()))
    raise ValueError(kind)


def pick_rejected(rec: CaseRecord, meta: dict, chosen: str, rng: random.Random) -> tuple[str, str]:
    """Draw one kind among those that apply to this row, with the WEIGHTS renormalised over them.

    When the gold answer is INSUFFICIENT_INFO the rejected answer must not be another
    "not enough information" answer: invented facts are the real error there, so false_null is
    excluded and invented is used whenever it applies (other kinds only as a fallback).
    """
    insufficient = json.loads(chosen)["status"] == Status.INSUFFICIENT_INFO.value
    candidates: dict[str, tuple[float, str]] = {}
    for kind in WEIGHTS:
        if insufficient and kind == "false_null":
            continue
        rejected = corrupt(kind, rec, meta, rng)
        if rejected is not None and rejected != chosen:
            weight = WEIGHTS[kind] * (4.0 if insufficient and kind == "invented" else 1)
            candidates[kind] = (weight, rejected)
    if not candidates:
        raise RuntimeError("no rejection kind applies")
    if insufficient and "invented" in candidates:
        return "invented", candidates["invented"][1]
    kind = rng.choices(list(candidates), weights=[w for w, _ in candidates.values()])[0]
    return kind, candidates[kind][1]


def _note(prompt: str) -> str:
    return prompt.split(PROMPT_MARK, 1)[1].rsplit("\n\nJSON:", 1)[0]


def main() -> int:
    gold = read_jsonl(ROOT / "data/main/train.jsonl")
    v2 = read_jsonl(ROOT / "data/main/train_final_v2.jsonl")
    v4 = read_jsonl(ROOT / "data/night/train_v4.jsonl")
    mr = read_jsonl(ROOT / "data/night/train_v2_mr.jsonl")[len(v2):]
    by_completion: dict[str, list[int]] = {}
    for i, g in enumerate(gold):
        by_completion.setdefault(g["completion"], []).append(i)

    sources: list[tuple[str, int, dict]] = []  # (source, gold index, prompt row)
    sources += [("v2", i, row) for i, row in enumerate(v2)]
    # Marathi rows join to gold by identical completion; skip the few whose completion matches
    # more than one record (fir_date / distractors could come from the wrong case).
    sources += [("mr", by_completion[row["completion"]][0], row) for row in mr
                if len(by_completion[row["completion"]]) == 1]
    sources += [("v4", i, row) for i, row in enumerate(v4) if row["prompt"] != v2[i]["prompt"]]

    rng = random.Random(f"rihai-dpo:{SEED}")
    pairs = []
    for n, (source, gi, row) in enumerate(sources):
        g = gold[gi]
        rec = CaseRecord.model_validate(g["record"])
        chosen = row["completion"]
        assert json.loads(chosen) == json.loads(g["completion"]), (source, gi)
        kind, rejected = pick_rejected(rec, g.get("meta") or {}, chosen, rng)
        lang = "mr" if source == "mr" else g["lang"]
        pairs.append({"id": f"dpo-{n:05d}", "source": source, "gold_id": g["id"], "lang": lang,
                      "kind": kind, "prompt": row["prompt"], "chosen": chosen,
                      "rejected": rejected})

    eval_texts = []
    for rel in EVAL_FILES:
        eval_texts += [r["text"] for r in read_jsonl(ROOT / rel)]
    leak = compare([_note(p["prompt"]) for p in pairs], eval_texts, n=13).summary()
    flagged = set(leak.pop("flagged_a_indices"))
    dropped_overlap = [pairs[i]["gold_id"] for i in sorted(flagged)]
    pairs = [p for i, p in enumerate(pairs) if i not in flagged]

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pairs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with (OUT / "dpo_adaption.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for p in pairs:
            f.write(json.dumps({k: p[k] for k in ("prompt", "chosen", "rejected")},
                               ensure_ascii=False) + "\n")
    summary = {
        "pairs": len(pairs),
        "source": dict(Counter(p["source"] for p in pairs)),
        "lang": dict(Counter(p["lang"] for p in pairs)),
        "kind": dict(Counter(p["kind"] for p in pairs)),
        "rejected_status": dict(Counter(json.loads(p["rejected"])["status"] for p in pairs)),
        "chosen_status": dict(Counter(json.loads(p["chosen"])["status"] for p in pairs)),
        "eval_overlap_13gram_before_drop": leak,
        "dropped_for_eval_overlap": dropped_overlap,
    }
    (OUT / "dpo_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
