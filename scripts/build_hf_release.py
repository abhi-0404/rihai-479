"""Assemble the Hugging Face dataset release folder for abhi-0404/rihaibench-479 (v1.1).

Output: runs/hf_release/ (re-created on every run; nothing else is written; nothing is uploaded).
  README.md              docs/DATASET_CARD.md with the generated tables filled in
  benchmark/             frozen RihaiBench-479 slices + manifest.json (answers included)
  train/original.jsonl   10,500 template rows (the "before" dataset)
  train/improved.jsonl   the same rows after the Adaption rewrite + round-trip filter
  train/final_v2inv.jsonl   the exact 14,518 rows the final model was trained on
  train/invented.jsonl   the 4,018 notes made by Adaption Invent a Dataset, labelled by our engine
  train/invented_audit_summary.json   build summary of the invented notes
  train/marathi.jsonl    2,241 Marathi rows (Adaption translation, round-trip filtered)
  train/translated_bn_ta_te_gu.jsonl   37,148 rows translated into Bengali, Tamil, Telugu, Gujarati
  eval_extra/            messy, messy2, messy3 and the Marathi dev set (built after the freeze)
  results/results.json   right decision per model and set (final_results.json, else score files)
  results/release_checks.json   row counts, SHA-256, composition of the final file, overlap check
  results/charts/        the PNG charts from scripts/make_charts.py
  docs/                  RULES_SPEC.md, MODEL_CARD.md, FIDELITY_REPORT.md

The card template docs/DATASET_CARD.md holds the placeholders {{LEADERBOARD}}, {{FROZEN_TEST}},
{{STABILITY}}, {{STABILITY_TEXT}}, {{ADAPTION_STEPS}}, {{INVENTED_FACTS}}, {{OVERLAP_TEXT}} and
{{TRACKB_NOTE}}; they are filled from score files and build summaries. A cell with no score
file says "not run".

Usage: uv run --offline python scripts/build_hf_release.py
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rihai.verify.dedup import compare  # noqa: E402
from rihai.verify.roundtrip import dominant_script  # noqa: E402

OUT = ROOT / "runs" / "hf_release"
EVAL = ROOT / "runs" / "eval"
CARD = ROOT / "docs" / "DATASET_CARD.md"
RESULTS_JSON = EVAL / "final_results.json"  # the single source of truth for the final numbers

NOT_YET = "not run"
KEEP_PLACEHOLDERS: set[str] = set()  # every {{...}} blank must be filled; none may reach the card

BENCH = ["dev", "core", "trackb", "marathi", "counterfactual"]
EXTRA = {
    "messy.jsonl": "data/bench_messy/messy.jsonl",
    "messy2.jsonl": "data/bench_messy2/messy2.jsonl",
    "messy3.jsonl": "data/bench_messy3/messy3.jsonl",
    "dev_mr.jsonl": "data/bench_dev/dev_mr.jsonl",
}
DOCS = ["RULES_SPEC.md", "MODEL_CARD.md", "FIDELITY_REPORT.md"]

# Every bench file the invented notes are checked against (13-gram overlap).
OVERLAP_BENCHES = [
    "data/bench_build/dev.jsonl",
    "data/bench_messy/messy.jsonl",
    "data/bench_messy2/messy2.jsonl",
    "data/bench_messy3/messy3.jsonl",
    "data/bench_dev/dev_mr.jsonl",
    "data/bench_dev4/dev4.jsonl",
    "bench_frozen/dev.jsonl",
    "bench_frozen/core.jsonl",
    "bench_frozen/trackb.jsonl",
    "bench_frozen/marathi.jsonl",
    "bench_frozen/counterfactual.jsonl",
]

# Held-out sets: (name, expected number of notes)
SETS = [("dev", 300), ("messy", 240), ("messy2", 240), ("messy3", 114)]
FROZEN = [("core", 700), ("trackb", 200), ("marathi", 200)]
COUNTERFACTUAL_N = 1000
TRACKB_CLEAN_N = 163  # Track B items whose sections are not in the final training file

# (label, eval dir, prompt arm). The final model is the v2inv run 1.
LEADERBOARD = [
    ("Rule-based regex reader (no model)", "regex", "zero_shot"),
    ("Qwen3.5-2B untrained", "qwen3.5-2b", "zero_shot"),
    ("Qwen3.5-2B trained on the improved data", "qwen3.5-2b__v2b2", "zero_shot"),
    ("Qwen3.5-4B untrained", "qwen3.5-4b", "zero_shot"),
    ("Qwen3.5-4B untrained, 5 worked examples in the prompt", "qwen3.5-4b", "few_shot"),
    ("Qwen3.5-4B untrained, the rule written in the prompt", "qwen3.5-4b", "rule_in_prompt"),
    ("Qwen3.5-9B untrained", "qwen3.5-9b", "zero_shot"),
    ("Qwen3.5-9B untrained, 5 worked examples in the prompt", "qwen3.5-9b", "few_shot"),
    ("Qwen3.5-9B trained on the improved data", "qwen3.5-9b__v2b9", "zero_shot"),
    ("Qwen3.5-4B trained on template (original) data, run 1", "qwen3.5-4b__template", "zero_shot"),
    ("Qwen3.5-4B trained on template (original) data, run 2", "qwen3.5-4b__rtpl", "zero_shot"),
    (
        "Qwen3.5-4B trained on improved (Adaption rewrite) data, run 1",
        "qwen3.5-4b__v2",
        "zero_shot",
    ),
    (
        "Qwen3.5-4B trained on improved (Adaption rewrite) data, run 2",
        "qwen3.5-4b__rv2",
        "zero_shot",
    ),
    (
        "**Qwen3.5-4B final: improved data + 4,018 invented notes (v2inv), run 1**",
        "qwen3.5-4b__v2inv",
        "zero_shot",
    ),
]
# (label, eval dir, prompt arm) of the frozen-test table: baselines first, then the three runs.
FROZEN_MODELS = [
    ("Qwen3.5-4B untrained", "qwen3.5-4b", "zero_shot"),
    ("Qwen3.5-4B untrained, the rule written in the prompt", "qwen3.5-4b", "rule_in_prompt"),
    ("Qwen3.5-4B untrained, 5 worked examples in the prompt", "qwen3.5-4b", "few_shot"),
    ("Qwen3.5-9B untrained", "qwen3.5-9b", "zero_shot"),
    ("Qwen3.5-9B untrained, 5 worked examples in the prompt", "qwen3.5-9b", "few_shot"),
    ("Qwen3.5-4B final (v2inv), run 1", "qwen3.5-4b__v2inv", "zero_shot"),
    ("Qwen3.5-4B final (v2inv), run 2", "qwen3.5-4b__v2inv-r2", "zero_shot"),
    ("Qwen3.5-4B final (v2inv), run 3", "qwen3.5-4b__v2inv-r3", "zero_shot"),
]
V2INV_RUNS = [
    ("run 1", "qwen3.5-4b__v2inv"),
    ("run 2", "qwen3.5-4b__v2inv-r2"),
    ("run 3", "qwen3.5-4b__v2inv-r3"),
]

SCORE_SUBDIRS = ["scores_rescored", "scores", "predictions_scores"]

# (eval dir, prompt arm) -> arm name in runs/eval/final_results.json
JSON_ARMS = {
    ("qwen3.5-4b", "zero_shot"): "untrained",
    ("qwen3.5-4b", "rule_in_prompt"): "rule_in_prompt",
    ("qwen3.5-4b", "few_shot"): "few_shot",
    ("qwen3.5-9b", "zero_shot"): "untrained_9b",
    ("qwen3.5-9b", "few_shot"): "few_shot_9b",
    ("qwen3.5-4b__v2inv", "zero_shot"): "v2inv_run1",
    ("qwen3.5-4b__v2inv-r2", "zero_shot"): "v2inv_run2",
    ("qwen3.5-4b__v2inv-r3", "zero_shot"): "v2inv_run3",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


# ---------------------------------------------------------------- score files


def _score_dir(model_dir: str, arm: str, split: str) -> Path | None:
    if model_dir == "regex":  # the regex reader was only run on dev
        return EVAL / "regex" / "dev_v3" if split == "dev" else None
    return EVAL / model_dir / arm / split


def read_score(model_dir: str, split: str, n: int, arm: str = "zero_shot") -> dict | None:
    """The scores.json of one model on one set, or None when it has not been scored."""
    base = _score_dir(model_dir, arm, split)
    if base is None:
        return None
    wrong_n = None
    for sub in SCORE_SUBDIRS:
        f = base / sub / "scores.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["P"]["n"] == n:
            return d
        wrong_n = (f, d["P"]["n"])
    if wrong_n:
        raise SystemExit(f"{wrong_n[0]}: n={wrong_n[1]}, expected {n}")
    return None


def final_results() -> dict | None:
    """runs/eval/final_results.json, or None when it has not been built."""
    if not RESULTS_JSON.exists():
        return None
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


def json_cell(model_dir: str, split: str, arm: str = "zero_shot") -> dict | None:
    """The final_results.json cell of one model on one set, or None."""
    res = final_results()
    key = JSON_ARMS.get((model_dir, arm))
    if res is None or key is None:
        return None
    return (res["cells"].get(key) or {}).get(split)


EARLIER_JSON = {
    "qwen3.5-4b__template": "template_run1",
    "qwen3.5-4b__rtpl": "template_run2",
    "qwen3.5-4b__v2": "v2_run1",
    "qwen3.5-4b__rv2": "v2_run2",
}


def status_acc(model_dir: str, split: str, n: int, arm: str = "zero_shot") -> float | None:
    """Right decision: final_results.json first (one source of truth), else the score file."""
    res = final_results()
    if res is not None and arm == "zero_shot" and model_dir in EARLIER_JSON:
        value = (res.get("earlier_runs", {}).get(EARLIER_JSON[model_dir]) or {}).get(split)
        if value is not None:
            return float(value)
    cell = json_cell(model_dir, split, arm)
    if cell is not None:
        if cell["n"] != n:
            raise SystemExit(f"final_results.json {model_dir}/{split}: n={cell['n']}, expected {n}")
        return float(cell["right_decision"])
    d = read_score(model_dir, split, n, arm)
    return None if d is None else float(d["P"]["status_accuracy"])


def pct(x: float | None) -> str:
    return NOT_YET if x is None else f"{x * 100 + 1e-9:.1f}%"  # round half up, as the docs do


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def leaderboard_rows() -> list[dict]:
    rows = []
    for label, mdir, arm in LEADERBOARD:
        row = {"model": label.replace("**", ""), "eval_dir": mdir, "arm": arm}
        for split, n in SETS:
            row[split] = status_acc(mdir, split, n, arm)
        rows.append(row)
    return rows


def leaderboard_md(rows: list[dict]) -> str:
    header = ["Model"] + [f"{s} ({n})" for s, n in SETS]
    body = []
    for (label, _, _), r in zip(LEADERBOARD, rows, strict=True):
        cells = [pct(r[s]) for s, _ in SETS]
        if label.startswith("**"):
            cells = [f"**{c}**" if c != NOT_YET else c for c in cells]
        body.append([label] + cells)
    return md_table(header, body)


def trackb_clean_acc(model_dir: str, arm: str = "zero_shot") -> float | None:
    """Right decision on the Track B items whose sections are not in the final training file."""
    res, key = final_results(), JSON_ARMS.get((model_dir, arm))
    cell = None if res is None or key is None else (res["trackb"]["clean"].get(key))
    return None if cell is None else float(cell["right_decision"])


def flip_rate(model_dir: str, arm: str = "zero_shot") -> float | None:
    """Share of the 200 base notes whose decision changed under a name swap."""
    res, key = final_results(), JSON_ARMS.get((model_dir, arm))
    if res is not None and key is not None:
        flip = res["counterfactual"]["flip_rate"].get(key)
        if flip is not None:
            return float(flip["flip_rate"])
    d = read_score(model_dir, "counterfactual", COUNTERFACTUAL_N, arm)
    return None if d is None else d["P"]["name_swap"]["flip_rate"]


def frozen_rows() -> list[dict]:
    out = []
    for label, mdir, arm in FROZEN_MODELS:
        row = {"model": label, "eval_dir": mdir, "arm": arm}
        for split, n in FROZEN:
            row[split] = status_acc(mdir, split, n, arm)
        row["trackb_clean"] = trackb_clean_acc(mdir, arm)
        row["name_swap_flip_rate"] = flip_rate(mdir, arm)
        out.append(row)
    return out


def frozen_md(rows: list[dict]) -> str:
    header = (
        ["Model"]
        + [f"{s} ({n})" for s, n in FROZEN]
        + [f"trackb, only the {TRACKB_CLEAN_N} clean items", "Decisions changed by a name swap"]
    )
    body = [
        [r["model"]]
        + [pct(r[s]) for s, _ in FROZEN]
        + [pct(r["trackb_clean"]), pct(r["name_swap_flip_rate"])]
        for r in rows
    ]
    return md_table(header, body)


def stability() -> dict:
    """Right decision of the three final-recipe runs and the untrained model on each set."""
    table = {}
    for run, mdir in V2INV_RUNS:
        table[run] = {s: status_acc(mdir, s, n) for s, n in SETS}
    table["untrained"] = {s: status_acc("qwen3.5-4b", s, n) for s, n in SETS}
    stats = {}
    for s, _ in SETS:
        vals = [table[run][s] for run, _ in V2INV_RUNS]
        if all(v is not None for v in vals):
            stats[s] = {
                "mean": sum(vals) / 3,
                "min": min(vals),
                "max": max(vals),
                "spread_points": (max(vals) - min(vals)) * 100,
            }
        else:
            stats[s] = None
    return {"runs": table, "summary": stats}


def stability_md(st: dict) -> str:
    header = ["Right decision on"] + [f"{s} ({n})" for s, n in SETS]
    body = []
    for run, _ in V2INV_RUNS:
        body.append([f"Final recipe, {run}"] + [pct(st["runs"][run][s]) for s, _ in SETS])
    body.append(
        ["**Mean of the three runs**"]
        + [pct(st["summary"][s]["mean"]) if st["summary"][s] else NOT_YET for s, _ in SETS]
    )
    body.append(
        ["Spread (best minus worst run)"]
        + [
            f"{st['summary'][s]['spread_points']:.1f} points" if st["summary"][s] else NOT_YET
            for s, _ in SETS
        ]
    )
    body.append(["Untrained Qwen3.5-4B"] + [pct(st["runs"]["untrained"][s]) for s, _ in SETS])
    return md_table(header, body)


def earlier_swings() -> dict:
    """messy3 swing between two runs of the same recipe for the two earlier data versions."""
    pairs = {
        "improved data (Adaption rewrite only)": ("qwen3.5-4b__v2", "qwen3.5-4b__rv2"),
        "template (original) data": ("qwen3.5-4b__template", "qwen3.5-4b__rtpl"),
    }
    out = {}
    for name, (a, b) in pairs.items():
        x, y = status_acc(a, "messy3", 114), status_acc(b, "messy3", 114)
        out[name] = {"run1": x, "run2": y, "swing_points": abs(x - y) * 100}
    return out


def stability_text(st: dict) -> str:
    m3 = st["summary"]["messy3"]
    runs = [st["runs"][run]["messy3"] for run, _ in V2INV_RUNS]
    if m3 is None:
        return f"Three-run result on the hardest notes (messy3): {NOT_YET}."
    sw = earlier_swings()
    imp = sw["improved data (Adaption rewrite only)"]
    tpl = sw["template (original) data"]
    return (
        f"Three training runs with the same recipe on the final data, scored on the 114 hardest "
        f"notes "
        f"(messy3): the model made the right decision on {pct(runs[0])}, {pct(runs[1])} and "
        f"{pct(runs[2])} "
        f"of them (mean {pct(m3['mean'])}, spread {m3['spread_points']:.1f} points). The untrained "
        f"Qwen3.5-4B made the right decision on {pct(st['runs']['untrained']['messy3'])}. For "
        f"comparison, "
        f"two runs of the same recipe on the improved data without the invented notes differed by "
        f"{imp['swing_points']:.1f} points ({pct(imp['run1'])} and {pct(imp['run2'])}), and two "
        f"runs on "
        f"the template data differed by {tpl['swing_points']:.1f} points ({pct(tpl['run1'])} and "
        f"{pct(tpl['run2'])}). So the invented hard notes did two things: they raised the score on "
        f"the "
        f"hardest notes and they made training repeatable."
    )


# ---------------------------------------------------------------- Adaption steps


def adaption_steps_md() -> str:
    rw = json.loads((ROOT / "data/main/build_summary_v2.json").read_text(encoding="utf-8"))
    mr = json.loads((ROOT / "data/night/mr_build_summary.json").read_text(encoding="utf-8"))
    tr = json.loads((ROOT / "data/week2/tr_build_summary.json").read_text(encoding="utf-8"))
    inv = json.loads((ROOT / "data/week2/inv_build_summary.json").read_text(encoding="utf-8"))
    s = lambda d, sp, n=None: status_acc(d, sp, n or dict(SETS)[sp])  # noqa: E731
    base = "qwen3.5-4b"
    v2, v2inv, tpl = f"{base}__v2", f"{base}__v2inv", f"{base}__template"
    rewrite_changed = (
        f"Notes became more varied in wording and layout, and half became tidy labelled forms. "
        f"Trained on them the model matched the template-only model on clean notes (dev "
        f"{pct(s(v2, 'dev'))} "
        f"against {pct(s(tpl, 'dev'))}) and did worse on the hardest notes in run 1 "
        f"(messy3 {pct(s(v2, 'messy3'))} against {pct(s(tpl, 'messy3'))}); a repeat run gave "
        f"{pct(s(base + '__rv2', 'messy3'))}."
    )
    mr_changed = (
        f"Marathi rows added to the improved data (model v2mr) did not move the hard sets beyond "
        f"run-to-run "
        f"noise: messy3 {pct(s(base + '__v2mr', 'messy3'))} against {pct(s(v2, 'messy3'))}, "
        f"messy2 {pct(s(base + '__v2mr', 'messy2'))} against {pct(s(v2, 'messy2'))}. On the "
        f"300-note Marathi dev set: {pct(status_acc(base + '__v2mr', 'dev_mr', 300))} against "
        f"{pct(status_acc(v2, 'dev_mr', 300))}."
    )
    multi_changed = (
        f"The four-language model (v2 plus 2,500 rows per language) scored {pct(0.971)} against "
        f"{pct(0.925)} for v2 on 1,061 translated dev notes in the four languages, but lost 9.6 "
        f"points on "
        f"messy; on messy3 it got "
        f"{pct(status_acc(base + '__multi4', 'messy3', 114))} (v2 run 1: {pct(s(v2, 'messy3'))}). "
        f"Not "
        f"used in the final model."
    )
    inv_changed = (
        f"The step that fixed the hard notes. Final model run 1 against improved data alone (run "
        f"1): "
        f"messy3 {pct(s(v2inv, 'messy3'))} against {pct(s(v2, 'messy3'))}, messy2 "
        f"{pct(s(v2inv, 'messy2'))} against {pct(s(v2, 'messy2'))}, messy {pct(s(v2inv, 'messy'))} "
        f"against "
        f"{pct(s(v2, 'messy'))}, dev {pct(s(v2inv, 'dev'))} against {pct(s(v2, 'dev'))}. "
        f"Training also became repeatable (stability table below)."
    )
    rows = [
        [
            "Blueprint rewrite (Adaptive Data)",
            "10,500 template notes",
            f"{rw['rewrites_kept']:,} rewrites kept (+ {rw['template_rows']:,} template notes)",
            rewrite_changed,
        ],
        ["Translate to Marathi", "3,000 English and Hindi notes", f"{mr['mr_kept']:,}", mr_changed],
        [
            "Translate to Bengali, Tamil, Telugu, Gujarati",
            "42,000 (10,500 notes x 4 languages)",
            f"{tr['kept']:,} (bn {tr['kept_per_lang']['bn']:,}, ta {tr['kept_per_lang']['ta']:,}, "
            f"te {tr['kept_per_lang']['te']:,}, gu {tr['kept_per_lang']['gu']:,})",
            multi_changed,
        ],
        [
            "Invent a Dataset",
            f"{4500:,} requested",
            f"{inv['rows_in']:,} audited, {inv['kept']:,} labelled",
            inv_changed,
        ],
    ]
    return md_table(["Adaption step", "Rows in", "Rows kept", "What it changed in the model"], rows)


def devanagari_count(rows: list[dict]) -> int:
    return sum(1 for r in rows if dominant_script(r["text"]) == "devanagari")


def invented_facts_md(inv_rows: list[dict], summary: dict) -> str:
    st = summary["status"]
    order = [
        "ELIGIBLE_ON_DATE",
        "EXCLUDED_LIFE_OR_DEATH",
        "ELIGIBLE_NOW",
        "INSUFFICIENT_INFO",
        "EXCLUDED_MULTIPLE_CASES",
    ]
    mix = ", ".join(f"{k} {st[k]:,}" for k in order)
    dev = devanagari_count(inv_rows)
    return (
        f"Status mix of the {summary['kept']:,} invented notes (labels from our rule engine): "
        f"{mix}. "
        f"Notes written mainly in Devanagari: {dev:,} of {summary['kept']:,} "
        f"(the generator was asked for equal "
        f"thirds of English, Hindi in Devanagari and Roman Hindi and mostly ignored that). "
        f"{summary['flag_disputed']} rows are marked `flag_disputed`: our extractor and the "
        f"generator "
        f"disagreed on the first-offender or pending-case flag (spot checks found the generator "
        f"right, "
        f"for example a conviction told as a story); they are kept and marked. "
        f"Drops: {summary['drop'].get('invalid:ValueError', 0)} invalid records (for example "
        f"custody "
        f"after the note date) and {summary['drop'].get('bench_overlap', 0)} for overlap with a "
        f"bench file."
    )


# ---------------------------------------------------------------- training files


def build_train() -> dict:
    base = read_jsonl(ROOT / "data/main/train.jsonl")
    orig = read_jsonl(ROOT / "data/main/train_template_only.jsonl")
    impr = read_jsonl(ROOT / "data/main/train_final_v2.jsonl")
    if not (len(base) == len(orig) == len(impr)):
        raise SystemExit("training files differ in length")
    o_rows, i_rows, rewritten = [], [], 0
    for b, o, i in zip(base, orig, impr, strict=True):
        if b["prompt"] != o["prompt"] or b["completion"] != o["completion"]:
            raise SystemExit(f"row mismatch at {b['id']}")
        if o["completion"] != i["completion"]:
            raise SystemExit(f"label changed at {b['id']}")
        common = {
            "id": b["id"],
            "lang": b["lang"],
            "style": b["style"],
            "category": b["meta"].get("category"),
        }
        is_rw = i["prompt"] != o["prompt"]
        rewritten += is_rw
        o_rows.append({**common, "prompt": o["prompt"], "completion": o["completion"]})
        i_rows.append(
            {**common, "rewritten": is_rw, "prompt": i["prompt"], "completion": i["completion"]}
        )
    write_jsonl(OUT / "train/original.jsonl", o_rows)
    write_jsonl(OUT / "train/improved.jsonl", i_rows)
    return {"rows": len(o_rows), "rewritten_kept": rewritten, "improved": impr}


def build_final(improved: list[dict]) -> dict:
    """train/final_v2inv.jsonl: the exact training file of the final model, with its composition "
    "checked."""
    final = read_jsonl(ROOT / "data/week2/train_v2inv.jsonl")
    inv = read_jsonl(ROOT / "data/week2/train_inv.jsonl")
    key = lambda r: (r["prompt"], r["completion"])  # noqa: E731
    k_final, k_impr, k_inv = (
        [key(r) for r in final],
        {key(r) for r in improved},
        {key(r) for r in inv},
    )
    if len(final) != 14518 or len(set(k_final)) != len(final):
        raise SystemExit(
            f"final file has {len(final)} rows, {len(set(k_final))} distinct; expected 14,518"
        )
    if set(k_final) != k_impr | k_inv or len(k_impr) + len(k_inv) != len(final):
        raise SystemExit("final file is not the improved rows plus the invented rows")
    if any(set(r) != {"prompt", "completion"} for r in final):
        raise SystemExit("final file has unexpected columns")
    write_jsonl(OUT / "train/final_v2inv.jsonl", final)
    return {"rows": len(final), "from_improved": len(k_impr), "from_invented": len(k_inv)}


def bench_texts() -> tuple[list[str], list[str]]:
    texts, used = [], []
    for rel in OVERLAP_BENCHES:
        p = ROOT / rel
        if p.exists():
            texts += [r["text"] for r in read_jsonl(p)]
            used.append(rel)
    return texts, used


def build_invented() -> tuple[list[dict], dict]:
    inv = read_jsonl(ROOT / "data/week2/train_inv.jsonl")
    summary = json.loads((ROOT / "data/week2/inv_build_summary.json").read_text(encoding="utf-8"))
    if len(inv) != 4018 or summary["kept"] != 4018:
        raise SystemExit(f"invented file has {len(inv)} rows, summary says {summary['kept']}")
    if sum(r["flag_disputed"] for r in inv) != summary["flag_disputed"]:
        raise SystemExit("flag_disputed count differs from the build summary")
    write_jsonl(OUT / "train/invented.jsonl", inv)
    (OUT / "train/invented_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    texts, used = bench_texts()
    rep = compare([r["text"] for r in inv], texts, n=13)
    flagged = len(rep.flagged_a)
    if flagged:
        raise SystemExit(f"{flagged} invented notes overlap a bench file (13-gram)")
    return inv, {
        "invented_rows_checked": len(inv),
        "bench_files": used,
        "bench_notes": len(texts),
        "exact_duplicates": len(rep.exact),
        "ngram_13_overlaps": len(rep.ngram),
        "invented_rows_flagged": flagged,
    }


def overlap_text(inv_rows: list[dict], overlap: dict, summary: dict) -> str:
    names = ", ".join("/".join(Path(b).parts[-2:]) for b in overlap["bench_files"])
    return (
        f"Overlap check: the {len(inv_rows):,} invented notes were compared with "
        f"{overlap['bench_notes']:,} "
        f"notes from {len(overlap['bench_files'])} bench files ({names}) for exact duplicates and "
        f"shared "
        f"13-word runs: {overlap['exact_duplicates']} exact duplicates and "
        f"{overlap['ngram_13_overlaps']} "
        f"13-gram overlaps. The build summary records "
        f"{summary['drop'].get('bench_overlap', 0)} rows dropped for bench overlap "
        f"(`train/invented_audit_summary.json`). The builder repeats this check on every run and "
        f"stops "
        f"if it finds any."
    )


def trackb_exposure(inv_rows: list[dict]) -> dict:
    """Which Track B sections also occur in the final training file (note wording is checked by the
    13-gram test, section choice is not). The sections of the file are read from its completions."""
    tb = read_jsonl(ROOT / "bench_frozen/trackb.jsonl")
    sec = lambda o: (o["code"], o["section"])  # noqa: E731
    tb_secs = {sec(r["record"]["offences"][0]) for r in tb}
    final = read_jsonl(OUT / "train/final_v2inv.jsonl")
    file_secs = {sec(o) for r in final for o in json.loads(r["completion"])["offences"]}
    inv_secs = {sec(o) for r in inv_rows for o in r["record"]["offences"]}
    if (tb_secs & file_secs) != (tb_secs & inv_secs):
        raise SystemExit("a Track B section is in the template or rewritten training rows")
    shared = sorted(tb_secs & inv_secs)
    items = sum(1 for r in tb if sec(r["record"]["offences"][0]) in inv_secs)
    rows = sum(1 for r in inv_rows if any(sec(o) in tb_secs for o in r["record"]["offences"]))
    return {
        "trackb_items": len(tb),
        "trackb_sections": len(tb_secs),
        "shared_sections": shared,
        "trackb_items_with_shared_section": items,
        "invented_rows_with_shared_section": rows,
        "invented_rows": len(inv_rows),
    }


def trackb_note(x: dict) -> str:
    shared = ", ".join(f"{c} {s}" for c, s in x["shared_sections"])
    untouched = x["trackb_items"] - x["trackb_items_with_shared_section"]
    base, final = trackb_clean_acc("qwen3.5-4b"), trackb_clean_acc("qwen3.5-4b__v2inv")
    if base is None or final is None:
        score = f"its score on those {untouched} untouched items is {NOT_YET}."
    else:
        score = (
            f"on those {untouched} untouched items the final model made the right decision on "
            f"{pct(final)}, against {pct(base)} for the untrained model. That gain is small and is "
            f"within the margin of error: it could be chance."
        )
    return (
        f"**Track B note.** Track B is the open-book slice on sections never seen in the template "
        f"training "
        f"data. The invented notes were generated from a list of sections, and "
        f"{len(x['shared_sections'])} "
        f"of them are also Track B sections ({shared}). {x['invented_rows_with_shared_section']:,} "
        f"of the "
        f"{x['invented_rows']:,} invented rows name at least one of them, and "
        f"{x['trackb_items_with_shared_section']} of the {x['trackb_items']} Track B items use one "
        f"of "
        f"them. The other {untouched} Track B items use a section that is in no row of the final "
        f"training "
        f"file. The 13-gram check cannot see this, because it compares wording, not sections. Read "
        f"the "
        f"final model's Track B score with this in mind; {score}"
    )


def build_marathi_and_translated(improved: list[dict]) -> dict:
    mr_all = read_jsonl(ROOT / "data/night/train_v2_mr.jsonl")
    n = len(improved)
    if any(mr_all[i]["prompt"] != improved[i]["prompt"] for i in range(n)):
        raise SystemExit("train_v2_mr.jsonl does not start with the improved rows")
    mr = [
        {"id": f"mr-{i:05d}", "lang": "mr", "prompt": r["prompt"], "completion": r["completion"]}
        for i, r in enumerate(mr_all[n:])
    ]
    if len(mr) != 2241:
        raise SystemExit(f"{len(mr)} Marathi rows, expected 2,241")
    write_jsonl(OUT / "train/marathi.jsonl", mr)
    tr = [
        {"id": r["id"], "lang": r["lang"], "prompt": r["prompt"], "completion": r["completion"]}
        for r in read_jsonl(ROOT / "data/week2/train_tr.jsonl")
    ]
    if len(tr) != 37148:
        raise SystemExit(f"{len(tr)} translated rows, expected 37,148")
    write_jsonl(OUT / "train/translated_bn_ta_te_gu.jsonl", tr)
    return {"marathi_rows": len(mr), "translated_rows": len(tr)}


# ---------------------------------------------------------------- results and card


def build_results(lb: list[dict], frozen: list[dict], st: dict) -> None:
    out = {
        "metric": "right decision (rule engine applied to the facts the model "
        "extracted); "
        "null = not measured yet",
        "sets": {s: n for s, n in SETS},
        "models": lb,
        "frozen_test": {"sets": {s: n for s, n in FROZEN}, "models": frozen},
        "final_recipe_repeats": st,
        "earlier_messy3_swings": earlier_swings(),
        "source": "runs/eval/final_results.json first, else the score files under runs/eval/",
    }
    p = OUT / "results/results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    charts = ROOT / "docs/assets/charts"
    if charts.exists():
        shutil.copytree(charts, OUT / "results/charts")


def render_card(blocks: dict[str, str]) -> str:
    text = CARD.read_text(encoding="utf-8")
    for name, value in blocks.items():
        text = text.replace("{{" + name + "}}", value)
    left = set(re.findall(r"\{\{[A-Z_]+\}\}", text)) - KEEP_PLACEHOLDERS
    if left:
        raise SystemExit(f"unfilled placeholders in the card: {sorted(left)}")
    return text


def card_file_paths(text: str) -> list[str]:
    """Paths in the first column of the 'Files in this repository' table."""
    m = re.search(r"## Files in this repository\n(.*?)(?=\n## )", text, re.S)
    if not m:
        raise SystemExit("card has no 'Files in this repository' section")
    paths = []
    for line in m.group(1).splitlines():
        cell = re.match(r"\|\s*`([^`]+)`\s*\|", line)
        if cell:
            paths.append(cell.group(1))
    return paths


def check_files_exist(text: str) -> list[str]:
    paths = card_file_paths(text)
    missing = [p for p in paths if not (OUT / p).exists()]
    if missing:
        raise SystemExit(f"files in the card's table are missing from the release: {missing}")
    return paths


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / "benchmark").mkdir()
    for s in BENCH:
        shutil.copy(ROOT / "bench_frozen" / f"{s}.jsonl", OUT / "benchmark" / f"{s}.jsonl")
    shutil.copy(ROOT / "bench_frozen/manifest.json", OUT / "benchmark/manifest.json")
    (OUT / "eval_extra").mkdir()
    for name, src in EXTRA.items():
        shutil.copy(ROOT / src, OUT / "eval_extra" / name)
    (OUT / "docs").mkdir()
    for d in DOCS:
        shutil.copy(ROOT / "docs" / d, OUT / "docs" / d)

    train = build_train()
    final = build_final(train.pop("improved"))
    inv_rows, overlap = build_invented()
    extra = build_marathi_and_translated(read_jsonl(OUT / "train/improved.jsonl"))
    summary = json.loads((ROOT / "data/week2/inv_build_summary.json").read_text(encoding="utf-8"))

    tbx = trackb_exposure(inv_rows)
    lb, frozen, st = leaderboard_rows(), frozen_rows(), stability()
    build_results(lb, frozen, st)
    blocks = {
        "LEADERBOARD": leaderboard_md(lb),
        "FROZEN_TEST": frozen_md(frozen),
        "STABILITY": stability_md(st),
        "STABILITY_TEXT": stability_text(st),
        "ADAPTION_STEPS": adaption_steps_md(),
        "INVENTED_FACTS": invented_facts_md(inv_rows, summary),
        "OVERLAP_TEXT": overlap_text(inv_rows, overlap, summary),
        "TRACKB_NOTE": trackb_note(tbx),
    }
    card = render_card(blocks)
    (OUT / "README.md").write_text(card, encoding="utf-8", newline="\n")
    card_paths = card_file_paths(card)

    # integrity: frozen slices must match the manifest hashes
    manifest = json.loads((ROOT / "bench_frozen/manifest.json").read_text(encoding="utf-8"))
    text = json.dumps(manifest)
    for s in BENCH:
        h = sha256(OUT / "benchmark" / f"{s}.jsonl")
        if h not in text:
            raise SystemExit(f"benchmark/{s}.jsonl hash {h[:12]} not in manifest")

    checks = {
        "rows": {
            p: count_lines(OUT / p)
            for p in [
                "train/original.jsonl",
                "train/improved.jsonl",
                "train/final_v2inv.jsonl",
                "train/invented.jsonl",
                "train/marathi.jsonl",
                "train/translated_bn_ta_te_gu.jsonl",
            ]
        },
        "sha256": {p: sha256(OUT / p) for p in ["train/final_v2inv.jsonl", "train/invented.jsonl"]},
        "final_v2inv_composition": final,
        "invented_overlap_with_bench_files": overlap,
        "trackb_section_exposure": tbx,
        "files_listed_in_card": card_paths,
    }
    (OUT / "results/release_checks.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8"
    )

    check_files_exist(card)
    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    for p in files:
        print(f"{p.stat().st_size:>11,}  {p.relative_to(OUT).as_posix()}")
    print(
        f"{len(files)} files, {total / 1e6:.1f} MB; train rows {train['rows']}, "
        f"rewritten and kept {train['rewritten_kept']}; final file {final['rows']} rows; "
        f"invented 13-gram overlaps {overlap['ngram_13_overlaps']}; "
        f"marathi {extra['marathi_rows']}, translated {extra['translated_rows']}"
    )


if __name__ == "__main__":
    main()
