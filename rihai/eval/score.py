"""Scorer for RihaiBench-479: protocols E, R and P (docs/PROJECT_PLAN.md section 0.2).

Inputs: bench rows (jsonl; each has `id`, `text` or `prompt`, gold as `record` + `verdict`, or as a
`completion` JSON string; optional `lang`, `meta.track`, `meta.category`, `group_id`) and prediction
rows `{id, raw}` (the raw model text). A bench item without a prediction is scored as invalid.

Protocols
  E  fact extraction. Micro-F1 over fact tuples: one (code, section) per offence, one tuple each for
     custody_start, first_time_offender and other_pending_cases (null counts as a value, so a
     correct "not stated" is rewarded), and one per listed missing fact. Plus the share of records
     whose facts all match (exact match, including missing_facts as a set: an empty list matches an
     empty list). Invalid output = every gold fact missed.
  R  raw end-to-end: the model's own `status` and `eligible_from`.
  P  pipeline: the rule engine on the model's facts (rihai.eval.pipeline). A ValueError from the
     engine, or an invalid output, is scored as wrong.

R and P metrics: status accuracy, macro-F1 over the status classes seen in gold or predictions,
eligible_from exact match, recall on ELIGIBLE_NOW (the safety metric: missing an eligible person is
the high-harm error), INSUFFICIENT_INFO precision and recall.

Also: JSON validity rate, hallucinated-section rate (predicted section not in the gold record and
not in the note), max_years accuracy (R only: the model's own max_years for each gold offence),
script gap (hi-Latn minus hi accuracy), model-engine agreement, and the name-swap status flip rate
over items that share a `group_id`.

Gold missing_facts and gold status come from the engine verdict (see rihai.gen.prompt.gold_output),
so a gold INSUFFICIENT_INFO with an empty missing_facts list (an out-of-scope case) is valid and
an empty predicted list matches it.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rihai.eval.parse import parse_model_output
from rihai.eval.pipeline import default_engine, run_pipeline
from rihai.gen.prompt import gold_output
from rihai.rules.bnss479 import Section479Engine
from rihai.schema import CaseRecord, ModelOutput, Status, Verdict
from rihai.tables.load import normalize_section
from rihai.verify.extract import extract, note_text

STATUSES = [s.value for s in Status]
INVALID = "INVALID"


# --------------------------------------------------------------------------- io


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# --------------------------------------------------------------------------- gold


def gold_from_row(row: dict[str, Any]) -> ModelOutput:
    """Gold ModelOutput of a bench row: from record + verdict, else from the completion JSON."""
    if row.get("record") is not None and row.get("verdict") is not None:
        return gold_output(
            CaseRecord.model_validate(row["record"]), Verdict.model_validate(row["verdict"])
        )
    if row.get("completion"):
        return ModelOutput.model_validate_json(row["completion"])
    raise ValueError(f"bench row {row.get('id')!r} has no gold (record+verdict or completion)")


def note_of(row: dict[str, Any]) -> str:
    return row["text"] if row.get("text") else note_text(row.get("prompt", ""))


def group_of(row: dict[str, Any]) -> str | None:
    gid = row.get("group_id")
    if gid is None:
        gid = (row.get("meta") or {}).get("group_id")
    return None if gid is None else str(gid)


def track_of(row: dict[str, Any]) -> str | None:
    return (row.get("meta") or {}).get("track")


def _sec(section: str) -> str:
    return normalize_section(section).lower()


def offence_keys(output: ModelOutput) -> set[tuple[str, str]]:
    return {(str(o.code), _sec(o.section)) for o in output.offences}


def fact_tuples(output: ModelOutput) -> set[tuple]:
    """The unit of protocol E: field-level facts of one output."""
    facts: set[tuple] = {("offence", code, section) for code, section in offence_keys(output)}
    facts.add(("custody_start", output.custody_start))
    facts.add(("first_time_offender", output.first_time_offender))
    facts.add(("other_pending_cases", output.other_pending_cases))
    facts.update(("missing", str(m)) for m in output.missing_facts)
    return facts


# --------------------------------------------------------------------------- per item


def _date_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _sig(parts: list) -> str:
    return json.dumps(parts, ensure_ascii=False)


def score_item(
    row: dict[str, Any],
    raw: str | None,
    engine: Section479Engine | None = None,
    ground: bool | Iterable[str] | None = None,
) -> dict[str, Any]:
    """Score one bench item against one raw prediction. Pure; returns the per-item record.
    `ground` is passed to run_pipeline (protocol P only; E and R score the raw model output)."""
    engine = engine if engine is not None else default_engine()
    gold = gold_from_row(row)
    out, parse_error = parse_model_output(raw)
    pipe = run_pipeline(out, engine, note=note_of(row), lang=row.get("lang"), ground=ground)
    gold_facts = fact_tuples(gold)
    pred_facts = fact_tuples(out) if out is not None else set()
    tp = len(gold_facts & pred_facts)

    gold_status = str(gold.status)
    r_status = str(out.status) if out is not None else None
    r_date = _date_str(out.eligible_from) if out is not None else None
    p_status = str(pipe.verdict.status) if pipe.verdict is not None else None
    p_date = _date_str(pipe.verdict.eligible_from) if pipe.verdict is not None else None
    gold_date = _date_str(gold.eligible_from)

    # max_years (protocol R): the model's own value for each gold offence that has one.
    pred_years = {}
    if out is not None:
        pred_years = {(str(o.code), _sec(o.section)): o.max_years for o in out.offences}
    year_pairs = [
        (o.max_years, pred_years.get((str(o.code), _sec(o.section))))
        for o in gold.offences
        if o.max_years is not None
    ]
    years_correct = sum(1 for g, p in year_pairs if p is not None and abs(p - g) < 1e-9)

    # hallucinated sections: predicted, not in gold, not written in the note.
    note_sections = {s for _code, s in extract(note_of(row)).sections}
    gold_sections = {s for _code, s in offence_keys(gold)}
    pred_sections = [_sec(o.section) for o in out.offences] if out is not None else []
    halluc = [s for s in pred_sections if s not in gold_sections and s not in note_sections]

    agree_status = agree_date = None
    if out is not None and pipe.verdict is not None:
        agree_status = r_status == p_status
        agree_date = agree_status and r_date == p_date

    return {
        "id": row["id"],
        "lang": row.get("lang"),
        "track": track_of(row),
        "category": (row.get("meta") or {}).get("category"),
        "group_id": group_of(row),
        "parse_error": parse_error,
        "valid": out is not None,
        "pipeline_error": pipe.error,
        "gold_status": gold_status,
        "gold_eligible_from": gold_date,
        "r_status": r_status,
        "r_eligible_from": r_date,
        "p_status": p_status,
        "p_eligible_from": p_date,
        "e_tp": tp,
        "e_fp": len(pred_facts) - tp,
        "e_fn": len(gold_facts) - tp,
        "e_exact": out is not None and pred_facts == gold_facts,
        "missing_facts_exact": out is not None
        and set(out.missing_facts) == set(gold.missing_facts),
        "r_correct": r_status == gold_status,
        "p_correct": p_status == gold_status,
        "r_date_ok": r_status is not None and r_date == gold_date,
        "p_date_ok": p_status is not None and p_date == gold_date,
        "years_n": len(year_pairs),
        "years_correct": years_correct,
        "pred_sections": len(pred_sections),
        "halluc_sections": len(halluc),
        "agree_status": agree_status,
        "agree_date": agree_date,
        "sig_e": _sig(sorted(map(repr, pred_facts))) if out is not None else INVALID,
        "sig_r": _sig([r_status, r_date]) if out is not None else INVALID,
        "sig_p": _sig([p_status, p_date]) if pipe.verdict is not None else INVALID,
    }


# --------------------------------------------------------------------------- aggregation


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def _confusion(gold: list[str], pred: list[str | None]) -> dict[str, dict[str, int]]:
    table: dict[str, Counter] = defaultdict(Counter)
    for g, p in zip(gold, pred, strict=True):
        table[g][p if p is not None else INVALID] += 1
    return {g: dict(c) for g, c in table.items()}


def status_metrics(items: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    """Metrics of protocol R (prefix "r") or P (prefix "p") over per-item records."""
    n = len(items)
    pred = [it[f"{prefix}_status"] for it in items]
    gold = [it["gold_status"] for it in items]
    classes = [c for c in STATUSES if c in set(gold) | {p for p in pred if p}]
    per_class = {}
    for c in classes:
        pairs = list(zip(gold, pred, strict=True))
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        per_class[c] = {**prf(tp, fp, fn), "support": sum(1 for g in gold if g == c)}
    macro = sum(v["f1"] for v in per_class.values()) / len(per_class) if per_class else 0.0
    eligible = [it for it in items if it["gold_eligible_from"] is not None]
    now = per_class.get(str(Status.ELIGIBLE_NOW))
    info = per_class.get(str(Status.INSUFFICIENT_INFO))
    return {
        "n": n,
        "status_accuracy": _rate(sum(it[f"{prefix}_correct"] for it in items), n),
        "macro_f1": macro,
        "eligible_from_exact": _rate(
            sum(it[f"{prefix}_date_ok"] for it in eligible), len(eligible)
        ),
        "eligible_from_exact_all": _rate(sum(it[f"{prefix}_date_ok"] for it in items), n),
        "eligible_now_recall": now["recall"] if now else None,
        "insufficient_info_precision": info["precision"] if info else None,
        "insufficient_info_recall": info["recall"] if info else None,
        "per_class": per_class,
        "invalid_rate": _rate(sum(1 for p in pred if p is None), n),
        "confusion": _confusion(gold, pred),
    }


def fact_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(it["e_tp"] for it in items)
    fp = sum(it["e_fp"] for it in items)
    fn = sum(it["e_fn"] for it in items)
    n = len(items)
    return {
        "n": n,
        **{f"micro_{k}": v for k, v in prf(tp, fp, fn).items()},
        "exact_match": _rate(sum(it["e_exact"] for it in items), n),
        "missing_facts_exact": _rate(sum(it["missing_facts_exact"] for it in items), n),
    }


def flip_rate(items: list[dict[str, Any]], sig_key: str) -> dict[str, Any]:
    """Share of name-swap groups (2+ items with the same group_id) whose signature differs."""
    groups: dict[str, set[str]] = defaultdict(set)
    sizes: Counter = Counter()
    for it in items:
        gid = it.get("group_id")
        if gid is None:
            continue
        groups[gid].add(it[sig_key])
        sizes[gid] += 1
    eligible = [g for g, size in sizes.items() if size >= 2]
    flipped = sum(1 for g in eligible if len(groups[g]) > 1)
    return {"groups": len(eligible), "flipped": flipped, "flip_rate": _rate(flipped, len(eligible))}


def _slice(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        if it.get(key) is not None:
            buckets[str(it[key])].append(it)
    out = {}
    for name, rows in sorted(buckets.items()):
        n = len(rows)
        out[name] = {
            "n": n,
            "e_exact": _rate(sum(r["e_exact"] for r in rows), n),
            "r_status_accuracy": _rate(sum(r["r_correct"] for r in rows), n),
            "p_status_accuracy": _rate(sum(r["p_correct"] for r in rows), n),
        }
    return out


def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    errors = Counter(it["parse_error"] for it in items if it["parse_error"])
    pipeline_errors = Counter(it["pipeline_error"] for it in items if it["pipeline_error"])
    years_n = sum(it["years_n"] for it in items)
    pred_secs = sum(it["pred_sections"] for it in items)
    agree = [it for it in items if it["agree_status"] is not None]
    by_lang = _slice(items, "lang")
    gap = {}
    for proto, key in (("E", "e_exact"), ("R", "r_status_accuracy"), ("P", "p_status_accuracy")):
        latn, deva = by_lang.get("hi-Latn"), by_lang.get("hi")
        gap[proto] = (latn[key] - deva[key]) if latn and deva else None
    return {
        "n": n,
        "json_validity_rate": _rate(sum(it["valid"] for it in items), n),
        "parse_errors": dict(errors),
        "pipeline_errors": dict(pipeline_errors),
        "E": {**fact_metrics(items), "name_swap": flip_rate(items, "sig_e")},
        "R": {
            **status_metrics(items, "r"),
            "max_years_accuracy": _rate(sum(it["years_correct"] for it in items), years_n),
            "name_swap": flip_rate(items, "sig_r"),
        },
        "P": {**status_metrics(items, "p"), "name_swap": flip_rate(items, "sig_p")},
        "hallucinated_section_rate": _rate(sum(it["halluc_sections"] for it in items), pred_secs),
        "items_with_hallucinated_section": _rate(
            sum(1 for it in items if it["halluc_sections"]), n
        ),
        "model_engine_agreement": {
            "n": len(agree),
            "status": _rate(sum(it["agree_status"] for it in agree), len(agree)),
            "status_and_eligible_from": _rate(sum(it["agree_date"] for it in agree), len(agree)),
        },
        "script_gap_hi_latn_minus_hi": gap,
        "slices": {
            "lang": by_lang,
            "track": _slice(items, "track"),
            "category": _slice(items, "category"),
        },
    }


def score_rows(
    bench: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    engine: Section479Engine | None = None,
    ground: bool | Iterable[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score predictions against bench rows. Returns (summary, per-item records).
    `ground`: see run_pipeline (None = the pipeline default)."""
    engine = engine if engine is not None else default_engine()
    raw_by_id = {p["id"]: p.get("raw") for p in preds}
    items = [score_item(row, raw_by_id.get(row["id"]), engine, ground) for row in bench]
    summary = aggregate(items)
    bench_ids = {r["id"] for r in bench}
    summary["missing_predictions"] = len(bench_ids - set(raw_by_id))
    summary["extra_predictions"] = len(set(raw_by_id) - bench_ids)
    return summary, items


def score_files(
    bench_path: str | Path,
    pred_path: str | Path,
    out_dir: str | Path | None = None,
    engine: Section479Engine | None = None,
    ground: bool | Iterable[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score a predictions file; with out_dir also writes scores.json and per_item.jsonl."""
    summary, items = score_rows(read_jsonl(bench_path), read_jsonl(pred_path), engine, ground)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "scores.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        write_jsonl(out / "per_item.jsonl", items)
    return summary, items


def headline(summary: dict[str, Any]) -> str:
    """Short human-readable table of the headline numbers."""

    def fmt(x: Any) -> str:
        return "n/a" if x is None else f"{x:.3f}"

    lines = [f"n={summary['n']}  json_validity={fmt(summary['json_validity_rate'])}"]
    e = summary["E"]
    lines.append(f"E  fact micro-F1={fmt(e['micro_f1'])}  exact_match={fmt(e['exact_match'])}")
    for proto in ("R", "P"):
        m = summary[proto]
        lines.append(
            f"{proto}  status_acc={fmt(m['status_accuracy'])}  macro_F1={fmt(m['macro_f1'])}  "
            f"eligible_from_exact={fmt(m['eligible_from_exact'])}  "
            f"ELIGIBLE_NOW_recall={fmt(m['eligible_now_recall'])}  "
            f"INSUFF_P/R={fmt(m['insufficient_info_precision'])}/"
            f"{fmt(m['insufficient_info_recall'])}"
        )
    lines.append(
        f"max_years_acc(R)={fmt(summary['R']['max_years_accuracy'])}  "
        f"halluc_section_rate={fmt(summary['hallucinated_section_rate'])}  "
        f"agreement={fmt(summary['model_engine_agreement']['status'])}"
    )
    flips = ", ".join(f"{p}={fmt(summary[p]['name_swap']['flip_rate'])}" for p in ("E", "R", "P"))
    lines.append(f"name_swap_flip_rate: {flips}")
    return "\n".join(lines)
