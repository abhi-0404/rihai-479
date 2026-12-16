"""T1: one source of truth for the final numbers.

Scores every prediction file that exists for the untrained 4B model, its prompt-only baselines and
the three runs of the final model (v2inv, v2inv-r2, v2inv-r3) on every bench split, and writes:

  runs/eval/final_results.json     every reported number (a cell with no predictions yet is null)
  docs/assets/final_tables.md      the same numbers as plain-word tables
  docs/assets/error_analysis.md    where the final model is still wrong on messy3 and messy2
  docs/assets/charts/final_repeats.png   (through make_charts.chart_final_repeats)

Headline metric: "right decision" = protocol P (the rule engine run on the facts the model read).
Nothing is estimated: a number comes from a prediction file scored here, or it is
"not run".
The script exits 0 when predictions are still missing; rerun it when the Kaggle chain finishes.

Run: uv run --offline python scripts/final_results.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from rihai.bench.verify_hash import main as verify_main
from rihai.eval.parse import parse_model_output
from rihai.eval.score import (
    aggregate,
    gold_from_row,
    note_of,
    offence_keys,
    read_jsonl,
    score_rows,
)
from rihai.eval.stats import compare_predictions, mcnemar_exact, paired_bootstrap
from rihai.verify.dedup import compare as dedup_compare

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "runs" / "tmp_bench"
FROZENDIR = ROOT / "bench_frozen"
EVAL_DIR = ROOT / "runs" / "eval"
OUT_JSON = EVAL_DIR / "final_results.json"
OUT_TABLES = ROOT / "docs" / "assets" / "final_tables.md"
OUT_ERRORS = ROOT / "docs" / "assets" / "error_analysis.md"
TRAIN_V2INV = ROOT / "data" / "week2" / "train_v2inv.jsonl"
TRAIN_V2_MR = ROOT / "data" / "night" / "train_v2_mr.jsonl"

SPLITS = ["dev", "messy", "messy2", "messy3", "core", "trackb", "marathi", "counterfactual"]
HARD_SPLITS = ["dev", "messy", "messy2", "messy3"]
FROZEN_SPLITS = ["core", "trackb", "marathi", "counterfactual"]

# arm name -> (eval folder, decoding arm folder, label, optional)
ARMS: dict[str, tuple[str, str, str, bool]] = {
    "untrained": ("qwen3.5-4b", "zero_shot", "Untrained 4B model", False),
    "rule_in_prompt": ("qwen3.5-4b", "rule_in_prompt", "Untrained 4B, rule in the prompt", False),
    "few_shot": ("qwen3.5-4b", "few_shot", "Untrained 4B, worked examples in the prompt", False),
    "untrained_9b": ("qwen3.5-9b", "zero_shot", "Untrained 9B model", True),
    "few_shot_9b": (
        "qwen3.5-9b", "few_shot", "Untrained 9B, worked examples in the prompt", True
    ),
    "rule_in_prompt_27b": (
        "qwen3.5-27b-gguf-q4-k-m", "rule_in_prompt",
        "Untrained 27B (4-bit), rule in the prompt", True
    ),
    "few_shot_27b": (
        "qwen3.5-27b-gguf-q4-k-m", "few_shot",
        "Untrained 27B (4-bit), worked examples in the prompt", True
    ),
    "v2inv_run1": ("qwen3.5-4b__v2inv", "zero_shot", "Final model, run 1", False),
    "v2inv_run2": ("qwen3.5-4b__v2inv-r2", "zero_shot", "Final model, run 2", False),
    "v2inv_run3": ("qwen3.5-4b__v2inv-r3", "zero_shot", "Final model, run 3", False),
    "gguf_q8": (
        "qwen3.5-4b__v2inv-gguf-q8-0", "zero_shot", "Final model run 1, Q8_0 GGUF (CPU)", True
    ),
    "gguf_q4": (
        "qwen3.5-4b__v2inv-gguf-q4-k-m", "zero_shot", "Final model run 1, Q4_K_M GGUF (CPU)", True
    ),
}
RUNS = ["v2inv_run1", "v2inv_run2", "v2inv_run3"]

# Earlier experiments (same base model, same pinned recipe, two runs each), scored on the four hard
# sets only. Kept out of ARMS so they do not add "not run" columns to the main tables.
# key -> (eval folder, label)
EARLIER_ARMS: dict[str, tuple[str, str]] = {
    "template_run1": ("qwen3.5-4b__template", "Template only, run 1"),
    "template_run2": ("qwen3.5-4b__rtpl", "Template only, run 2 (repeat)"),
    "v2_run1": ("qwen3.5-4b__v2", "v2 (Adaption rewrite), run 1"),
    "v2_run2": ("qwen3.5-4b__rv2", "v2 (Adaption rewrite), run 2 (repeat)"),
}
BASELINES = [
    "untrained", "rule_in_prompt", "few_shot", "untrained_9b", "few_shot_9b",
    "rule_in_prompt_27b", "few_shot_27b",
]
NOT_YET = "not run"

ERROR_SPLITS = ["messy3", "messy2"]
KIND_ORDER = [
    "invalid_output",
    "wrong_section",
    "wrong_date_role",
    "wrong_today_date",
    "date_not_found",
    "first_offender_flag_wrong",
    "pending_flag_wrong",
    "missed_insufficient",
    "false_insufficient",
    "other",
]
KIND_WORDS = {
    "invalid_output": "the output could not be used",
    "false_insufficient": "said there was not enough information when the note had enough",
    "wrong_section": "read a wrong or missing offence section",
    "wrong_date_role": "took the wrong date as the start of custody",
    "wrong_today_date": "read the wrong date for today (the date of the note)",
    "date_not_found": "did not find the custody start date",
    "first_offender_flag_wrong": "got the first-time-offender answer wrong",
    "pending_flag_wrong": "got the other-pending-cases answer wrong",
    "missed_insufficient": "gave a decision although facts were missing",
    "other": "another mistake",
}
INSUFFICIENT = "INSUFFICIENT_INFO"


# --------------------------------------------------------------------------- paths and loading


def pred_path(arm: str, split: str, eval_dir: Path = EVAL_DIR) -> Path:
    if arm in EARLIER_ARMS:
        return eval_dir / EARLIER_ARMS[arm][0] / "zero_shot" / split / "predictions.jsonl"
    folder, decoding, _label, _optional = ARMS[arm]
    return eval_dir / folder / decoding / split / "predictions.jsonl"


def verify_bench(bench_dir: Path = BENCH_DIR, frozen_dir: Path = FROZENDIR) -> dict[str, Any]:
    """`rihai bench verify` must pass; the staged files must be the frozen bytes."""
    code = verify_main([str(frozen_dir)])
    if code != 0:
        raise SystemExit("rihai bench verify failed: the frozen benchmark changed")
    manifest = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    staged = {}
    for name, info in manifest["files"].items():
        digest = hashlib.sha256((bench_dir / info["path"]).read_bytes()).hexdigest()
        if digest != info["sha256"]:
            raise SystemExit(f"{bench_dir / info['path']} differs from the frozen bench")
        staged[name] = digest[:12]
    return {"frozen_root_sha256": manifest["root_sha256"], "staged_files_match": staged}


def load_bench(split: str, bench_dir: Path = BENCH_DIR) -> list[dict[str, Any]]:
    return read_jsonl(bench_dir / f"{split}.jsonl")


# --------------------------------------------------------------------------- subsets


def trackb_overlap(
    bench_rows: list[dict[str, Any]], train_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Track B items whose offence sections appear in the training completions (computed here)."""
    from rihai.schema import ModelOutput

    train_keys: set[tuple[str, str]] = set()
    rows_touching: set[int] = set()
    mentions = 0
    bench_keys: set[tuple[str, str]] = set()
    item_keys: dict[str, set[tuple[str, str]]] = {}
    for row in bench_rows:
        keys = offence_keys(gold_from_row(row))
        item_keys[row["id"]] = keys
        bench_keys |= keys
    train_sets = [
        offence_keys(ModelOutput.model_validate_json(r["completion"])) for r in train_rows
    ]
    for keys in train_sets:
        train_keys |= keys
    shared = bench_keys & train_keys
    for index, keys in enumerate(train_sets):
        hit = keys & shared
        if hit:
            rows_touching.add(index)
            mentions += len(hit)
    affected = sorted(i for i, keys in item_keys.items() if keys & shared)
    clean = sorted(set(item_keys) - set(affected))
    return {
        "shared_sections": sorted(f"{code} {section}" for code, section in shared),
        "n_shared_sections": len(shared),
        "training_rows_touching": len(rows_touching),
        "training_section_mentions": mentions,
        "affected_ids": affected,
        "clean_ids": clean,
        "n_items": len(item_keys),
        "n_affected": len(affected),
        "n_clean": len(clean),
    }


def marathi_overlap(
    bench_rows: list[dict[str, Any]], train_rows: list[dict[str, Any]], n: int = 13
) -> dict[str, Any]:
    """Marathi test notes sharing a 13-word run with the Marathi training file (stock sentence)."""
    report = dedup_compare([r["text"] for r in bench_rows], [note_of(r) for r in train_rows], n=n)
    flagged = sorted({h.a_index for h in report.exact} | {h.a_index for h in report.ngram})
    tagged = sorted(bench_rows[i]["id"] for i in flagged)
    untagged = sorted(set(r["id"] for r in bench_rows) - set(tagged))
    return {
        "ngram_size": n,
        "train_file": "data/night/train_v2_mr.jsonl",
        "tagged_ids": tagged,
        "untagged_ids": untagged,
        "n_items": len(bench_rows),
        "n_tagged": len(tagged),
        "n_untagged": len(untagged),
    }


# --------------------------------------------------------------------------- per-item facts


def item_facts(row: dict[str, Any], raw: str | None, item: dict[str, Any]) -> dict[str, Any]:
    """Extra per-item data: missing-fact counts and the kinds of mistake (empty when right)."""
    gold = gold_from_row(row)
    out, _err = parse_model_output(raw)
    gold_missing = {str(m) for m in gold.missing_facts}
    pred_missing = {str(m) for m in out.missing_facts} if out is not None else set()
    return {
        "gold_missing": len(gold_missing),
        "found_missing": len(gold_missing & pred_missing),
        "kinds": error_kinds(gold, out, item),
    }


def error_kinds(gold: Any, out: Any, item: dict[str, Any]) -> list[str]:
    """Kinds of mistake behind a wrong right-decision (protocol P). Empty list when it is right."""
    if item["p_correct"]:
        return []
    if out is None:
        return ["invalid_output"]
    kinds: list[str] = []
    gold_status, p_status = item["gold_status"], item["p_status"]
    if p_status == INSUFFICIENT and gold_status != INSUFFICIENT:
        kinds.append("false_insufficient")
    if gold_status == INSUFFICIENT and p_status not in (None, INSUFFICIENT):
        kinds.append("missed_insufficient")
    if offence_keys(out) != offence_keys(gold):
        kinds.append("wrong_section")
    if out.custody_start is not None and out.custody_start != gold.custody_start:
        kinds.append("wrong_date_role")
    if out.reference_date != gold.reference_date:
        kinds.append("wrong_today_date")
    if out.custody_start is None and gold.custody_start is not None:
        kinds.append("date_not_found")
    if out.first_time_offender != gold.first_time_offender:
        kinds.append("first_offender_flag_wrong")
    if out.other_pending_cases != gold.other_pending_cases:
        kinds.append("pending_flag_wrong")
    if not kinds:
        kinds.append("other")
    return kinds


def primary_kind(kinds: list[str]) -> str | None:
    """Root cause: the first kind in KIND_ORDER (false INSUFFICIENT is a symptom of the others)."""
    for kind in KIND_ORDER:
        if kind in kinds:
            return kind
    return None


# --------------------------------------------------------------------------- one cell


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def metrics(items: list[dict[str, Any]], facts: list[dict[str, Any]]) -> dict[str, Any]:
    """Every reported number of one (arm, split) cell, over the given per-item records."""
    agg = aggregate(items)
    p, r = agg["P"], agg["R"]
    per_class = p["per_class"]
    gold_missing = sum(f["gold_missing"] for f in facts)
    out: dict[str, Any] = {
        "n": agg["n"],
        "right_decision": p["status_accuracy"],
        "right_decision_count": sum(1 for it in items if it["p_correct"]),
        "model_own_answer_right": r["status_accuracy"],
        "facts_all_exact": agg["E"]["exact_match"],
        "facts_micro_f1": agg["E"]["micro_f1"],
        "eligible_now_recall": p["eligible_now_recall"],
        "eligible_on_date_recall": (per_class.get("ELIGIBLE_ON_DATE") or {}).get("recall"),
        "insufficient_info_recall": p["insufficient_info_recall"],
        "insufficient_info_precision": p["insufficient_info_precision"],
        "missing_fact_recall": _rate(sum(f["found_missing"] for f in facts), gold_missing),
        "missing_fact_gold_count": gold_missing,
        "invented_sections": sum(it["halluc_sections"] for it in items),
        "invented_section_rate": agg["hallucinated_section_rate"],
        "json_validity": agg["json_validity_rate"],
    }
    swap = p["name_swap"]
    if swap["groups"]:
        out["name_swap"] = {
            "groups": swap["groups"],
            "flipped": swap["flipped"],
            "flip_rate": swap["flip_rate"],
        }
    return out


class Scored:
    """Per-item records and extras of one prediction file, plus its path."""

    def __init__(self, arm: str, split: str, path: Path, items: list, facts: list, summary: dict):
        self.arm, self.split, self.path = arm, split, path
        self.items, self.facts, self.summary = items, facts, summary

    def subset(self, ids: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        keep = [i for i, it in enumerate(self.items) if it["id"] in ids]
        return [self.items[i] for i in keep], [self.facts[i] for i in keep]


def score_cell(
    arm: str, split: str, eval_dir: Path = EVAL_DIR, bench_dir: Path = BENCH_DIR
) -> tuple[Scored | None, str | None]:
    """Score one prediction file. (None, reason) when it does not exist or is incomplete."""
    path = pred_path(arm, split, eval_dir)
    if not path.exists():
        return None, "no predictions file"
    bench = load_bench(split, bench_dir)
    preds = read_jsonl(path)
    summary, items = score_rows(bench, preds)
    if summary["missing_predictions"]:
        return None, f"{summary['missing_predictions']} of {len(bench)} predictions missing"
    raw_by_id = {p["id"]: p.get("raw") for p in preds}
    facts = [
        item_facts(row, raw_by_id.get(row["id"]), it)
        for row, it in zip(bench, items, strict=True)
    ]
    return Scored(arm, split, path, items, facts, summary), None


def measure_cell(arm: str, split: str, **kw: Any) -> dict[str, Any] | None:
    scored, _reason = score_cell(arm, split, **kw)
    return None if scored is None else metrics(scored.items, scored.facts)


# --------------------------------------------------------------------------- paired comparison


def _paired_from_items(a: Scored, b: Scored, ids: set[str] | None = None) -> dict[str, Any]:
    ai = {it["id"]: it["p_correct"] for it in a.items}
    bi = {it["id"]: it["p_correct"] for it in b.items}
    keep = sorted(ai if ids is None else ids)
    va, vb = [ai[i] for i in keep], [bi[i] for i in keep]
    return {
        "protocol": "P",
        "metric": "status accuracy",
        **paired_bootstrap(va, vb),
        "mcnemar": mcnemar_exact(va, vb),
    }


def paired_row(
    a: Scored, b: Scored, subset_ids: set[str] | None, bench_dir: Path = BENCH_DIR
) -> dict[str, Any]:
    """A minus B on the right decision: compare_predictions for a whole split, the same
    bootstrap and McNemar on the kept items for a subset."""
    if subset_ids is None:
        return compare_predictions(bench_dir / f"{a.split}.jsonl", a.path, b.path, protocol="P")
    return _paired_from_items(a, b, subset_ids)


# --------------------------------------------------------------------------- error analysis


def error_analysis(
    split: str, scored: dict[str, Scored], bench_dir: Path = BENCH_DIR
) -> dict[str, Any] | None:
    """Per-note errors over the three final-model runs. None unless all three runs are scored."""
    if any(scored.get(run) is None for run in RUNS):
        return None
    bench = {r["id"]: r for r in load_bench(split, bench_dir)}
    ids = [it["id"] for it in scored[RUNS[0]].items]
    by_run = {
        run: {
            it["id"]: (it, f)
            for it, f in zip(scored[run].items, scored[run].facts, strict=True)
        }
        for run in RUNS
    }
    wrong_counts: Counter = Counter()
    kind_any: Counter = Counter()  # (note, run) pairs where the kind is present
    kind_primary: Counter = Counter()
    wrong_all: list[str] = []
    rows = {}
    for nid in ids:
        kinds_per_run = [by_run[run][nid][1]["kinds"] for run in RUNS]
        n_wrong = sum(1 for k in kinds_per_run if k)
        wrong_counts[n_wrong] += 1
        for kinds in kinds_per_run:
            for kind in kinds:
                kind_any[kind] += 1
            if kinds:
                kind_primary[primary_kind(kinds)] += 1
        if n_wrong == len(RUNS):
            wrong_all.append(nid)
            rows[nid] = kinds_per_run
    # Note-level kind for the notes wrong in all runs: the most common root cause over the runs.
    note_kind: dict[str, str] = {}
    for nid in wrong_all:
        counts = Counter(primary_kind(k) for k in rows[nid])
        best = max(counts.values())
        note_kind[nid] = next(k for k in KIND_ORDER if counts.get(k) == best)
    kind_notes = Counter(note_kind.values())
    examples = _examples(bench, by_run, wrong_all, note_kind, kind_notes)
    return {
        "split": split,
        "n_notes": len(ids),
        "runs": RUNS,
        "notes_by_runs_wrong": {str(k): wrong_counts.get(k, 0) for k in range(len(RUNS) + 1)},
        "wrong_in_all_runs": len(wrong_all),
        "wrong_in_all_runs_share": len(wrong_all) / len(ids),
        "wrong_in_all_runs_ids": wrong_all,
        "wrong_in_all_runs_by_root_cause": {k: kind_notes.get(k, 0) for k in KIND_ORDER},
        "mistakes_by_kind_any": {k: kind_any.get(k, 0) for k in KIND_ORDER},
        "mistakes_by_root_cause": {k: kind_primary.get(k, 0) for k in KIND_ORDER},
        "n_wrong_decisions_all_runs": sum(kind_primary.values()),
        "examples": examples,
    }


def _flat(text: str, limit: int = 230) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _facts_line(out: Any) -> str:
    if out is None:
        return "no usable output"
    secs = ", ".join(f"{o.code} {o.section}" for o in out.offences) or "none"
    return (
        f"sections {secs}; custody start {out.custody_start}; today's date "
        f"{out.reference_date}; first offender {out.first_time_offender}; "
        f"other pending cases {out.other_pending_cases}"
    )


def _examples(
    bench: dict[str, dict[str, Any]],
    by_run: dict[str, dict[str, tuple]],
    wrong_all: list[str],
    note_kind: dict[str, str],
    kind_notes: Counter,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """One note per root cause (commonest first), the lowest id of each, up to `limit`."""
    picked = []
    ranked = sorted(kind_notes.items(), key=lambda kv: (-kv[1], KIND_ORDER.index(kv[0])))
    for kind, _count in ranked:
        nid = min(n for n in wrong_all if note_kind[n] == kind)
        picked.append((kind, nid))
        if len(picked) == limit:
            break
    examples = []
    for kind, nid in picked:
        row = bench[nid]
        gold = gold_from_row(row)
        first_item = by_run[RUNS[0]][nid][0]
        # re-parse run 1 for the facts line
        decisions = [by_run[run][nid][0]["p_status"] for run in RUNS]
        examples.append(
            {
                "id": nid,
                "lang": row.get("lang"),
                "root_cause": kind,
                "note_start": _flat(note_of(row)),
                "gold_decision": first_item["gold_status"],
                "model_decisions": decisions,
                "gold_facts": _facts_line(gold),
            }
        )
    return examples


def attach_run1_facts(
    examples: list[dict[str, Any]], scored_run1: Scored, split: str, bench_dir: Path = BENCH_DIR
) -> None:
    """Add the facts the first run read for each example (parsed again from its prediction)."""
    raw = {p["id"]: p.get("raw") for p in read_jsonl(scored_run1.path)}
    for ex in examples:
        out, _ = parse_model_output(raw.get(ex["id"]))
        ex["run1_facts"] = _facts_line(out)


# --------------------------------------------------------------------------- build everything


def build(
    eval_dir: Path = EVAL_DIR, bench_dir: Path = BENCH_DIR, frozen_dir: Path = FROZENDIR
) -> dict[str, Any]:
    bench_check = verify_bench(bench_dir, frozen_dir)
    scored: dict[str, dict[str, Scored | None]] = {a: {} for a in ARMS}
    reasons: dict[str, str] = {}
    for arm in ARMS:
        for split in SPLITS:
            sc, reason = score_cell(arm, split, eval_dir, bench_dir)
            scored[arm][split] = sc
            if sc is None and reason != "no predictions file":
                reasons[f"{arm}/{split}"] = reason or ""

    arms_present = [a for a in ARMS if not ARMS[a][3] or any(scored[a].values())]
    cells: dict[str, dict[str, Any]] = {}
    for arm in arms_present:
        cells[arm] = {}
        for split in SPLITS:
            sc = scored[arm][split]
            cells[arm][split] = None if sc is None else metrics(sc.items, sc.facts)

    # subsets: Track B (sections absent from the training completions) and Marathi (untagged)
    tb_info = trackb_overlap(load_bench("trackb", bench_dir), read_jsonl(TRAIN_V2INV))
    mr_info = marathi_overlap(load_bench("marathi", bench_dir), read_jsonl(TRAIN_V2_MR))
    subsets = {"trackb": ("clean", set(tb_info["clean_ids"])),
               "marathi": ("untagged", set(mr_info["untagged_ids"]))}
    sub_cells: dict[str, dict[str, Any]] = {}
    for arm in arms_present:
        sub_cells[arm] = {}
        for split, (name, ids) in subsets.items():
            sc = scored[arm][split]
            sub_cells[arm][split] = None if sc is None else metrics(*sc.subset(ids))
            if sc is not None:
                sub_cells[arm][split]["subset"] = name

    # earlier experiments: right decision on the four hard sets (null when not scored)
    earlier: dict[str, Any] = {}
    for key, (folder, label) in EARLIER_ARMS.items():
        row: dict[str, Any] = {"label": label, "folder": f"{folder}/zero_shot"}
        for split in HARD_SPLITS:
            sc, _reason = score_cell(key, split, eval_dir, bench_dir)
            row[split] = None if sc is None else metrics(sc.items, sc.facts)["right_decision"]
        earlier[key] = row
    for family, (k1, k2) in {"template_mean": ("template_run1", "template_run2"),
                             "v2_mean": ("v2_run1", "v2_run2")}.items():
        name = earlier[k1]["label"].split(",")[0]
        mean_row: dict[str, Any] = {"label": f"{name}, mean of 2 runs"}
        for split in HARD_SPLITS:
            pair = [earlier[k1][split], earlier[k2][split]]
            mean_row[split] = None if None in pair else sum(pair) / 2
        earlier[family] = mean_row

    # three-run summary of the final model
    repeats: dict[str, Any] = {}
    for split in SPLITS:
        vals = [(cells[r][split] or {}).get("right_decision") for r in RUNS]
        have = [v for v in vals if v is not None]
        repeats[split] = {
            "runs": dict(zip(RUNS, vals, strict=True)),
            "n_runs": len(have),
            "mean": sum(have) / len(have) if have else None,
            "min": min(have) if have else None,
            "max": max(have) if have else None,
        }

    # paired comparisons (A minus B, right decision)
    paired: list[dict[str, Any]] = []

    def add_pair(split: str, a_arm: str, b_arm: str, label: str) -> None:
        a, b = scored[a_arm][split], scored[b_arm][split]
        if a is None or b is None:
            return
        entries = [(split, None)]
        if split in subsets:
            entries.append((f"{split}_{subsets[split][0]}", subsets[split][1]))
        for name, ids in entries:
            paired.append({"split": name, "a": a_arm, "b": b_arm, "comparison": label,
                           **paired_row(a, b, ids, bench_dir)})

    for split in SPLITS:
        for run in RUNS:
            add_pair(split, run, "untrained", f"{ARMS[run][2]} against untrained 4B")
        for base in BASELINES[1:]:
            if base in cells:
                name = ARMS[base][2]
                add_pair(split, "v2inv_run1", base,
                         f"Final model, run 1 against {name[0].lower()}{name[1:]}")

    # counterfactual (name swap)
    cf = load_bench("counterfactual", bench_dir)
    sizes = Counter(r["group_id"] for r in cf)
    cf_groups = {"base_items": len(sizes), "variants_per_item": sorted(set(sizes.values()))}

    # error analysis
    errors = {}
    for split in ERROR_SPLITS:
        result = error_analysis(split, {r: scored[r][split] for r in RUNS}, bench_dir)
        if result is not None:
            attach_run1_facts(result["examples"], scored["v2inv_run1"][split], split, bench_dir)
        errors[split] = result

    not_measured = [f"{a}/{s}" for a in cells for s in SPLITS if cells[a][s] is None]
    return {
        "about": {
            "headline_metric": "right decision = protocol P (rule engine on the facts the model "
            "read), share of notes with the right bail status",
            "bench_files": "runs/tmp_bench/<split>.jsonl (the frozen bench bytes, checked)",
            "bench_check": bench_check,
            "arms": {a: {"label": ARMS[a][2], "folder": f"{ARMS[a][0]}/{ARMS[a][1]}"}
                     for a in cells},
            "null_means": NOT_YET,
            "incomplete_predictions": reasons,
        },
        "cells": cells,
        "final_model_runs": repeats,
        "earlier_runs": earlier,
        "trackb": {
            "overlap": tb_info,
            "all": {a: cells[a]["trackb"] for a in cells},
            "clean": {a: sub_cells[a]["trackb"] for a in cells},
        },
        "marathi": {
            "overlap": mr_info,
            "all": {a: cells[a]["marathi"] for a in cells},
            "untagged": {a: sub_cells[a]["marathi"] for a in cells},
        },
        "counterfactual": {
            "groups": cf_groups,
            "flip_rate": {a: (cells[a]["counterfactual"] or {}).get("name_swap") for a in cells},
        },
        "paired": paired,
        "error_analysis": errors,
        "not_measured_yet": not_measured,
    }


# --------------------------------------------------------------------------- markdown


def pct(x: float | None, none: str = NOT_YET) -> str:
    return none if x is None else f"{100 * x:.1f}%"


def _repeat_cell(rep: dict[str, Any]) -> tuple[str, str]:
    if not rep["n_runs"]:
        return NOT_YET, NOT_YET
    if rep["n_runs"] == len(RUNS):
        suffix = ""
    elif rep["n_runs"] == 1:
        suffix = " (run 1 only)"
    else:
        suffix = f" ({rep['n_runs']} of {len(RUNS)} runs)"
    mean = f"{100 * rep['mean']:.1f}%{suffix}"
    spread = f"{100 * rep['min']:.1f}-{100 * rep['max']:.1f}%"
    if rep["min"] == rep["max"]:
        spread = f"{100 * rep['min']:.1f}%"
    return mean, spread


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def decision_table(res: dict[str, Any], cols: list[tuple[str, str, str]]) -> list[str]:
    """cols: (header, split, which) with which in all / clean / untagged."""
    cells = res["cells"]

    def get(arm: str, split: str, which: str) -> float | None:
        if which == "all":
            c = cells[arm][split]
        elif split == "trackb":
            c = res["trackb"]["clean"][arm]
        else:
            c = res["marathi"]["untagged"][arm]
        return None if c is None else c["right_decision"]

    rows = []
    for arm in cells:
        if arm in RUNS:
            continue
        rows.append([ARMS[arm][2]] + [pct(get(arm, s, w)) for _h, s, w in cols])
    for run in RUNS:
        if run in cells:
            rows.append([ARMS[run][2]] + [pct(get(run, s, w)) for _h, s, w in cols])
    means, spreads = [], []
    for _h, s, w in cols:
        if w == "all":
            m, sp = _repeat_cell(res["final_model_runs"][s])
        else:
            vals = [get(r, s, w) for r in RUNS]
            have = [v for v in vals if v is not None]
            rep = {"n_runs": len(have), "mean": sum(have) / len(have) if have else None,
                   "min": min(have) if have else None, "max": max(have) if have else None}
            m, sp = _repeat_cell(rep)
        means.append(m)
        spreads.append(sp)
    rows.append(["Final model, mean of runs"] + means)
    rows.append(["Final model, lowest to highest run"] + spreads)
    return _table(["Model"] + [h for h, _s, _w in cols], rows)


def render_tables(res: dict[str, Any]) -> str:
    cells = res["cells"]
    tb, mr = res["trackb"]["overlap"], res["marathi"]["overlap"]
    L: list[str] = ["# Final results", ""]
    L += [
        "Every number below is read from `runs/eval/final_results.json`, written by "
        "`scripts/final_results.py` from the prediction files under `runs/eval/`. "
        f"\"{NOT_YET}\" means we did not score that combination (no prediction file).",
        "",
        "**Right decision** is the share of notes where the rule engine, given the facts the model "
        "read from the note, reaches the correct bail status (protocol P). The final model is "
        "trained three times on the same data (runs 1, 2 and 3).",
        "",
        "## Development and hard-note sets",
        "",
    ]
    L += decision_table(res, [("Dev (300)", "dev", "all"), ("Messy (240)", "messy", "all"),
                              ("Messy2 (240)", "messy2", "all"), ("Messy3 (114)", "messy3", "all")])
    L += ["", "## Frozen test sets (hashed before training)", ""]
    L += decision_table(
        res,
        [("Core (700)", "core", "all"), (f"Track B, all ({tb['n_items']})", "trackb", "all"),
         (f"Track B, {tb['n_clean']} clean items", "trackb", "clean"),
         (f"Marathi, all ({mr['n_items']})", "marathi", "all"),
         (f"Marathi, {mr['n_untagged']} untagged", "marathi", "untagged"),
         ("Name swap (1000)", "counterfactual", "all")],
    )
    L += [
        "",
        f"Track B: {tb['n_shared_sections']} of its sections appear in the training notes of the "
        f"final model ({tb['training_rows_touching']} training rows, "
        f"{tb['training_section_mentions']} section mentions), which touches "
        f"{tb['n_affected']} of {tb['n_items']} items. The other "
        f"{tb['n_clean']} items use sections the final model never saw in training. "
        "The untrained models never saw any of them.",
        "",
        f"Marathi: {mr['n_tagged']} of {mr['n_items']} test notes share a 13-word stock sentence "
        f"with the Marathi training file; the {mr['n_untagged']} untagged notes do not.",
        "",
        "## Name swap: does the decision change when only the name changes?",
        "",
    ]
    rows = []
    for arm, swap in res["counterfactual"]["flip_rate"].items():
        if swap is None:
            rows.append([ARMS[arm][2], NOT_YET, NOT_YET, NOT_YET])
        else:
            rows.append([ARMS[arm][2], str(swap["groups"]), str(swap["flipped"]),
                         pct(swap["flip_rate"])])
    cg = res["counterfactual"]["groups"]
    L += _table(["Model", "Notes with 5 name variants", "Decision changed", "Share changed"], rows)
    L += ["", f"Each of the {cg['base_items']} base notes is rewritten with "
          f"{', '.join(str(v) for v in cg['variants_per_item'])} different names; a note counts "
          "as changed when the five decisions are not all the same.", ""]

    L += ["## Detail per model and test set", ""]
    detail = []
    for split in SPLITS:
        for arm in cells:
            c = cells[arm][split]
            if c is None:
                continue
            detail.append([
                split, ARMS[arm][2], str(c["n"]), pct(c["right_decision"]),
                pct(c["facts_all_exact"]), pct(c["eligible_now_recall"], "n/a"),
                pct(c["eligible_on_date_recall"], "n/a"), pct(c["insufficient_info_recall"], "n/a"),
                pct(c["missing_fact_recall"], "n/a"), str(c["invented_sections"]),
                pct(c["json_validity"]),
            ])
    L += _table(
        ["Set", "Model", "Notes", "Right decision", "All facts exact", "Eligible-now found",
         "Eligible-on-date found", "Not-enough-info found", "Missing facts found",
         "Invented sections", "Valid JSON"],
        detail,
    )
    L += ["", "Found = share of notes of that kind where the decision was right. "
          "Missing facts found = share of the listed missing facts the model also listed. "
          "Invented sections = offence sections the model wrote that are neither in the gold "
          "answer nor in the note.", ""]

    L += ["## Paired comparison (right decision, 95% interval, exact McNemar test)", ""]
    prow = []
    for p in res["paired"]:
        mc = p["mcnemar"]
        prow.append([
            p["split"], p["comparison"], str(int(p["n"])),
            f"{100 * p['diff']:+.1f} points",
            f"{100 * p['ci_low']:+.1f} to {100 * p['ci_high']:+.1f}",
            f"{int(mc['b'])} / {int(mc['c'])}", f"{mc['p_value']:.2g}",
        ])
    if prow:
        L += _table(["Set", "Comparison", "Notes", "Difference", "95% interval",
                     "Only first right / only second right", "p value"], prow)
    else:
        L.append(NOT_YET)
    L += ["", "## Not measured yet", ""]
    nm = res["not_measured_yet"]
    L.append(", ".join(nm) if nm else "Nothing: every cell has predictions.")
    inc = res["about"]["incomplete_predictions"]
    if inc:
        L += ["", "Prediction files that exist but are incomplete (treated as not measured): "
              + "; ".join(f"{k}: {v}" for k, v in inc.items())]
    L.append("")
    return "\n".join(L)


def render_errors(res: dict[str, Any]) -> str:
    L = ["# Error analysis of the final model", "",
         "Per-note view over the three training runs of the final model. A note is wrong when the "
         "rule engine, given the facts the model read, reaches the wrong bail status (the right "
         "decision metric). The root cause of a mistake is the first of these that applies: "
         + ", ".join(KIND_WORDS[k] for k in KIND_ORDER if k != "false_insufficient") + "; "
         "\"said not enough information\" is counted last because it usually follows from a "
         "fact the model could not find.", ""]
    for split in ERROR_SPLITS:
        ea = res["error_analysis"][split]
        L += [f"## {split}", ""]
        if ea is None:
            L += [f"{NOT_YET} (needs predictions of all three runs).", ""]
            continue
        n = ea["n_notes"]
        L += [f"{n} notes. Wrong in all three runs: **{ea['wrong_in_all_runs']}** "
              f"({100 * ea['wrong_in_all_runs_share']:.1f}%).", ""]
        L += _table(["Runs in which the note is wrong", "Notes"],
                    [[k, str(v)] for k, v in ea["notes_by_runs_wrong"].items()])
        L += ["", "Mistakes by root cause (a wrong decision in one run counts once):", ""]
        total = ea["n_wrong_decisions_all_runs"]
        rows = []
        for k in KIND_ORDER:
            c = ea["mistakes_by_root_cause"][k]
            if c:
                rows.append([KIND_WORDS[k], str(c), f"{100 * c / total:.0f}%",
                             str(ea["wrong_in_all_runs_by_root_cause"][k]),
                             str(ea["mistakes_by_kind_any"][k])])
        L += _table(["What went wrong", "Wrong decisions (3 runs)", "Share",
                     "Notes wrong in all 3 runs", "Times present (any cause)"], rows)
        L += ["", "\"Times present\" counts every mistake a wrong decision contains, so it adds up "
              "to more than the number of wrong decisions.", ""]
        L += [f"### Examples from {split} (wrong in all three runs)", ""]
        for ex in ea["examples"]:
            L += [
                f"- **{ex['id']}** ({ex['lang']}): {KIND_WORDS[ex['root_cause']]}.",
                f"  - Correct decision: {ex['gold_decision']}. Model decisions in runs 1, 2, 3: "
                + ", ".join(d or "no usable decision" for d in ex["model_decisions"]) + ".",
                f"  - Correct facts: {ex['gold_facts']}.",
                f"  - Run 1 read: {ex['run1_facts']}.",
                f"  - Note starts: \"{ex['note_start']}\"",
            ]
        L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- output


def clean_dashes(text: str) -> str:
    return text.replace(chr(0x2013), "-").replace(chr(0x2014), "-")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(clean_dashes(text), encoding="utf-8", newline="\n")


def draw_chart_if_possible() -> None:
    path = ROOT / "scripts" / "make_charts.py"
    spec = importlib.util.spec_from_file_location("make_charts", path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.chart_final_repeats()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--out-tables", type=Path, default=OUT_TABLES)
    ap.add_argument("--out-errors", type=Path, default=OUT_ERRORS)
    ap.add_argument("--no-chart", action="store_true")
    args = ap.parse_args(argv)

    res = build()
    write_text(args.out_json, json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    write_text(args.out_tables, render_tables(res))
    write_text(args.out_errors, render_errors(res))
    print(f"wrote {args.out_json}\nwrote {args.out_tables}\nwrote {args.out_errors}")
    if not args.no_chart and args.out_json == OUT_JSON:
        draw_chart_if_possible()
    print(f"not measured yet: {len(res['not_measured_yet'])} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
