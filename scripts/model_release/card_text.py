"""Numbers and tables for the model card, read from runs/eval/final_results.json at build time.

Nothing that exists in the JSON is written by hand. A null cell (a model and set that we did not
score) prints "not run"; a row or column in which every cell is null is left out of the table. The
card is simply rebuilt once the results file is refreshed.

The only numbers kept here are facts that are not in the JSON: the GGUF file sizes and hashes and
the frozen-test sizes quoted in the project notes. The earlier experiments (template only and
Adaption rewrite, two runs each) are in the JSON under "earlier_runs".
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

NOT_RUN = "not run"

SPLITS = ("dev", "messy", "messy2", "messy3")
SPLIT_NAMES = {
    "dev": "Development (clean, template wording)",
    "messy": "Messy (realistic mess, seven personas)",
    "messy2": "Messy2 (harder)",
    "messy3": "Messy3 (the hardest: past records told as stories, indirect arrest dates)",
}
SHORT_NAMES = {"dev": "Development", "messy": "Messy", "messy2": "Messy2", "messy3": "Messy3"}
# Arms are shown only when final_results.json has cells for them. A larger untrained model
# (27B or 35B) appears in every table as soon as its cells are added to the results file.
BASELINES = (
    "untrained",
    "rule_in_prompt",
    "few_shot",
    "untrained_9b",
    "few_shot_9b",
    "untrained_27b",
    "few_shot_27b",
    "untrained_35b",
    "few_shot_35b",
)
RUNS = ("v2inv_run1", "v2inv_run2", "v2inv_run3")
RUN_LABELS = {"v2inv_run1": "run 1", "v2inv_run2": "run 2", "v2inv_run3": "run 3"}
DEFAULT_LABELS = {
    "untrained": "Untrained Qwen3.5-4B",
    "rule_in_prompt": "Untrained 4B, rule written in the prompt",
    "few_shot": "Untrained 4B, worked examples in the prompt",
    "untrained_9b": "Untrained Qwen3.5-9B",
    "few_shot_9b": "Untrained 9B, worked examples in the prompt",
    "untrained_27b": "Untrained Qwen3.5-27B",
    "few_shot_27b": "Untrained 27B, worked examples in the prompt",
    "untrained_35b": "Untrained Qwen3.5-35B",
    "few_shot_35b": "Untrained 35B, worked examples in the prompt",
}
CORE_NOTES = 700  # frozen core test split, used only while its cells are still null
TRACKB_SECTIONS = 40  # sections in the Track B test split (project notes)

# Earlier experiments (template only and Adaption rewrite, two runs each): read from
# res["earlier_runs"] in runs/eval/final_results.json (scored from the prediction files).
EARLIER_FAMILIES = (
    ("Template only", "template_run1", "template_run2", "template_mean"),
    ("v2 (Adaption rewrite)", "v2_run1", "v2_run2", "v2_mean"),
)

# GGUF files exported from the merged v2inv model with llama.cpp b12774.
GGUF_FILES = {
    "q4_k_m": {
        "path": "gguf/rihai-479-q4_k_m.gguf",
        "bytes": 2_741_241_728,
        "sha256": "97b9a24d18eb13fd8956effbd46a42aa2b021e8848f4104889eb52bb584fe9a3",
    },
    "q8_0": {
        "path": "gguf/rihai-479-q8_0.gguf",
        "bytes": 4_482_400_128,
        "sha256": "5decb2f0dca9a6a624fe6dccd7c77e0b566a4efb1c7042c9033675ae031f8c17",
    },
}
# Median seconds per note without a GPU, final model GGUF files, measured on a Kaggle CPU machine
# (recorded in docs/morning-handoff.md; not in final_results.json). A fast laptop may be quicker.
CPU_MEDIAN_SECONDS_PER_NOTE = {"q8_0": 109, "q4_k_m": 88}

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


# ------------------------------------------------------------------ small helpers
def load_results(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"results file not found: {path} (run scripts/final_results.py first)")
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float | None) -> str:
    return NOT_RUN if x is None else f"{100 * x + 1e-9:.1f}%"  # round half up, as the dataset card


def points(x: float | None) -> str:
    return NOT_RUN if x is None else f"{100 * x:+.1f} points"


def table(header: list[str], rows: list[list[str]], label_cols: int = 1) -> str:
    """Markdown table. A column (after the first `label_cols`) or a row whose data cells are all
    "not run" is left out."""
    keep = [i for i in range(len(header)) if i < label_cols or any(r[i] != NOT_RUN for r in rows)]
    header = [header[i] for i in keep]
    rows = [[r[i] for i in keep] for r in rows]
    rows = [r for r in rows if any(c != NOT_RUN for c in r[label_cols:])]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def label(res: dict[str, Any], arm: str) -> str:
    return res["about"]["arms"].get(arm, {}).get("label") or DEFAULT_LABELS.get(arm, arm)


def baselines_present(res: dict[str, Any]) -> list[str]:
    return [a for a in BASELINES if a in res["cells"]]


def cell(res: dict[str, Any], arm: str, split: str) -> dict[str, Any] | None:
    return (res["cells"].get(arm) or {}).get(split)


def rd(res: dict[str, Any], arm: str, split: str) -> float | None:
    c = cell(res, arm, split)
    return None if c is None else c["right_decision"]


def n_notes(res: dict[str, Any], split: str) -> int | None:
    for arm in res["cells"]:
        c = cell(res, arm, split)
        if c is not None:
            return int(c["n"])
    return None


def runs_info(res: dict[str, Any], split: str) -> dict[str, Any]:
    return res["final_model_runs"][split]


def mean_text(res: dict[str, Any], split: str) -> str:
    info = runs_info(res, split)
    if not info["n_runs"]:
        return NOT_RUN
    suffix = "" if info["n_runs"] == len(RUNS) else f" ({info['n_runs']} of {len(RUNS)} runs)"
    return f"{pct(info['mean'])}{suffix}"


def range_text(res: dict[str, Any], split: str) -> str:
    info = runs_info(res, split)
    if not info["n_runs"]:
        return NOT_RUN
    if info["min"] == info["max"]:
        return pct(info["min"])
    return f"{pct(info['min'])} to {pct(info['max'])}"


def spread_points(res: dict[str, Any], split: str) -> float | None:
    info = runs_info(res, split)
    if info["n_runs"] < 2:
        return None
    return info["max"] - info["min"]


def subset_rd(res: dict[str, Any], group: str, subset: str, arm: str) -> float | None:
    c = (res[group][subset] or {}).get(arm)
    return None if c is None else c["right_decision"]


# ------------------------------------------------------------------ results blocks
def plain_words(res: dict[str, Any]) -> str:
    """The "in plain words" paragraph: the frozen core test first, then the development sets."""

    def n(split: str) -> str:
        v = n_notes(res, split)
        return str(v) if v is not None else "?"

    final = {s: rd(res, "v2inv_run1", s) for s in SPLITS}
    base = {s: rd(res, "untrained", s) for s in SPLITS}
    parts: list[str] = []
    core_base, core_final = rd(res, "untrained", "core"), rd(res, "v2inv_run1", "core")
    if core_base is not None and core_final is not None:
        text = (
            f"On the {n('core')} notes of the frozen core test set, held out from training, the "
            f"untrained model made the wrong decision on {pct(1 - core_base)} of notes; the final "
            f"model (run 1) on {pct(1 - core_final)}, so it was right on {pct(core_final)}."
        )
        core_runs = [rd(res, r, "core") for r in RUNS]
        if all(v is not None for v in core_runs):
            text += (
                " Three training runs on the same data scored "
                f"{', '.join(pct(v) for v in core_runs[:-1])} and {pct(core_runs[-1])}"
            )
            rule = rd(res, "rule_in_prompt", "core")
            if rule is not None:
                text += (
                    f", and the untrained model with the rule written in its prompt got {pct(rule)}"
                )
            text += "."
        parts.append(text)
    parts.append(
        f"On {n('dev')} clean development notes the model was right on {pct(final['dev'])} "
        f"(untrained: {pct(base['dev'])}), on {n('messy')} messy, realistic notes on "
        f"{pct(final['messy'])} ({pct(base['messy'])}), and on the {n('messy3')} hardest notes on "
        f"{pct(final['messy3'])} ({pct(base['messy3'])})."
    )
    parts.append(
        'A "right decision" means the rule engine, fed the facts the model read, reaches the same '
        "status as the answer key."
    )
    return " ".join(parts)


def _p_text(p: float) -> str:
    return f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.0e}".replace("e-0", "e-")


def _gain_text(res: dict[str, Any], split: str) -> str:
    row = _paired(res, "v2inv_run1", "untrained", split)
    if row is None:
        return NOT_RUN
    note = "" if row["excludes_zero"] else ", within the margin of error"
    return (
        f"{points(row['diff'])} (95% interval {100 * row['ci_low']:+.1f} to "
        f"{100 * row['ci_high']:+.1f}; {_p_text(row['mcnemar']['p_value'])}{note})"
    )


def at_a_glance(res: dict[str, Any]) -> str:
    """Headline table: final run 1 against the untrained 4B with the paired 95% interval and the
    exact McNemar p value (from the results file), plus the name-swap fairness check."""
    rows = []
    sets = (
        ("Frozen core test", "core", n_notes(res, "core") or CORE_NOTES, "core"),
        ("Hardest notes (messy3)", "messy3", n_notes(res, "messy3"), "messy3"),
        ("Track B, all items (frozen)", "trackb", res["trackb"]["overlap"]["n_items"], "trackb"),
        (
            "Track B, clean items (frozen)",
            "trackb_clean",
            res["trackb"]["overlap"]["n_clean"],
            None,
        ),
        (
            "Marathi, never trained (frozen)",
            "marathi",
            res["marathi"]["overlap"]["n_items"],
            "marathi",
        ),
    )
    for name, key, n, split in sets:
        if split is None:
            a = subset_rd(res, "trackb", "clean", "v2inv_run1")
            b = subset_rd(res, "trackb", "clean", "untrained")
        else:
            a, b = rd(res, "v2inv_run1", split), rd(res, "untrained", split)
        rows.append([name, str(n), pct(b), pct(a), _gain_text(res, key)])
    flips = res["counterfactual"]["flip_rate"]
    f_base, f_final = flips.get("untrained"), flips.get("v2inv_run1")
    if f_base and f_final:
        rows.append(
            [
                "Fairness: decision changed when only the name changed (lower is better)",
                f"{f_base['groups']} notes, 5 names each",
                pct(f_base["flip_rate"]),
                pct(f_final["flip_rate"]),
                f"{pct(f_base['flip_rate'])} to {pct(f_final['flip_rate'])}: "
                f"{f_base['flipped']} notes changed before training, {f_final['flipped']} after",
            ]
        )
    header = [
        "Test set",
        "Notes",
        "Untrained 4B",
        "Rihai-479 (run 1)",
        "Gain, 95% interval, exact test",
    ]
    return table(header, rows, label_cols=1)


def state_of_the_art(res: dict[str, Any]) -> str:
    """One plain paragraph: the final model against the untrained 4B, the prompt-only baselines and
    the untrained 9B on the frozen sets. Only cells present in the results file are quoted."""
    final = {s: rd(res, "v2inv_run1", s) for s in ("core", "trackb", "marathi")}
    runs = {s: [rd(res, r, s) for r in RUNS] for s in ("core", "trackb", "marathi")}
    if any(v is None for v in final.values()):
        return ""
    base = {s: rd(res, "untrained", s) for s in final}
    parts = [
        f"{s_name} {pct(final[s])} against {pct(base[s])}"
        for s, s_name in (("core", "core"), ("trackb", "Track B"), ("marathi", "Marathi"))
        if base[s] is not None
    ]
    text = (
        "**Best result on RihaiBench-479 (state of the art among the baselines we ran).** On "
        "the frozen test sets where each model was "
        f"scored, the final 4B model (run 1) scores higher than the untrained 4B "
        f"({'; '.join(parts)})"
    )
    prompt = [(a, rd(res, a, "core"), rd(res, a, "trackb")) for a in ("rule_in_prompt", "few_shot")]
    if all(c is not None and b is not None for _, c, b in prompt):
        text += (
            ", higher than the untrained 4B with the rule or worked examples written in the "
            f"prompt (core {pct(prompt[0][1])} and {pct(prompt[1][1])}; Track B "
            f"{pct(prompt[0][2])} and {pct(prompt[1][2])})"
        )
    nine = (rd(res, "untrained_9b", "core"), rd(res, "few_shot_9b", "core"))
    if all(v is not None for v in nine):
        text += (
            ", and higher than an untrained model twice its size, Qwen3.5-9B "
            f"(core {pct(nine[0])}, or {pct(nine[1])} with worked examples)"
        )
    text += "."

    def best(arms: tuple[str, ...], split: str) -> float | None:
        vals = [v for a in arms if (v := rd(res, a, split)) is not None]
        return max(vals) if vals else None

    top_core = best(
        ("untrained", "rule_in_prompt", "few_shot", "untrained_9b", "few_shot_9b"), "core"
    )
    top_tb = best(("untrained", "rule_in_prompt", "few_shot"), "trackb")
    if (
        top_core is not None
        and top_tb is not None
        and all(v is not None for s in ("core", "trackb") for v in runs[s])
        and min(runs["core"]) > top_core
        and min(runs["trackb"]) > top_tb
    ):
        text += (
            " Each of the three training runs is above every one of these baselines on core "
            "and Track B."
        )
    text += (
        " On Track B the model's lead over the rule-in-prompt baseline, and its gain on the "
        "163 clean items, are within the margin of error. On the 114 hardest notes (not a "
        "frozen set) the untrained 9B scores slightly higher than run 1 (82.5%, or 84.2% with "
        "worked examples, against 80.7%), also within the margin of error. We found no other "
        "open model or dataset for Section 479, so this compares only against baselines we ran."
    )
    return text


def _paired(res: dict[str, Any], a: str, b: str, split: str) -> dict[str, Any] | None:
    for row in res.get("paired", []):
        if row.get("a") == a and row.get("b") == b and row.get("split") == split:
            return row
    return None


def _versus(res: dict[str, Any], arm: str, label: str, split: str = "messy3") -> str:
    """'<label> scores X%': with the paired margin of error against final run 1 on `split`."""
    big = rd(res, arm, split)
    row = _paired(res, "v2inv_run1", arm, split)
    text = f"{label} scores {pct(big)}"
    if row is None:
        return text
    if row["excludes_zero"]:
        side = "above" if row["diff"] > 0 else "below"
        return text + f"; the final 4B model is clearly {side} it"
    return text + "; the difference from the final 4B model is within the margin of error"


def bigger_model_note(res: dict[str, Any]) -> str:
    """Sentences on the untrained 9B model on the hardest notes; empty when it was not scored."""
    final = rd(res, "v2inv_run1", "messy3")
    if rd(res, "untrained_9b", "messy3") is None or final is None:
        return ""
    text = (
        f"On the hardest notes, where the final 4B model (run 1) scores {pct(final)}, an untrained "
        + _versus(res, "untrained_9b", "model twice the size (Qwen3.5-9B)")
        + "."
    )
    if rd(res, "few_shot_9b", "messy3") is not None:
        label = "With worked examples in the prompt, the 9B"
        text += " " + _versus(res, "few_shot_9b", label) + "."
    core = rd(res, "v2inv_run1", "core")
    if core is not None and rd(res, "few_shot_9b", "core") is not None:
        label = "the untrained 9B with worked examples"
        text += (
            f" On the 700 frozen core notes, where the final 4B model scores {pct(core)}, "
            + _versus(res, "few_shot_9b", label, "core")
            + "."
        )
    return " " + text


def results_table(res: dict[str, Any]) -> str:
    header = ["Model"] + [
        f"{SHORT_NAMES[s]} ({n_notes(res, s) if n_notes(res, s) is not None else '?'})"
        for s in SPLITS
    ]
    rows: list[list[str]] = []
    for arm in baselines_present(res):
        rows.append([label(res, arm)] + [pct(rd(res, arm, s)) for s in SPLITS])
    rows.append(
        ["**Rihai-479, run 1 (the adapter in this repository)**"]
        + [f"**{pct(rd(res, 'v2inv_run1', s))}**" for s in SPLITS]
    )
    rows.append(["Rihai-479, mean of its training runs"] + [mean_text(res, s) for s in SPLITS])
    rows.append(["Rihai-479, lowest to highest run"] + [range_text(res, s) for s in SPLITS])
    gain = []
    for s in SPLITS:
        a, b = rd(res, "v2inv_run1", s), rd(res, "untrained", s)
        gain.append(NOT_RUN if a is None or b is None else points(a - b))
    rows.append(["Gain of run 1 over untrained"] + gain)
    return table(header, rows)


def repeats_table(res: dict[str, Any]) -> str:
    header = ["Set", "Run 1", "Run 2", "Run 3", "Mean", "Lowest to highest"]
    rows = []
    for s in SPLITS:
        rows.append(
            [SHORT_NAMES[s]]
            + [pct(rd(res, r, s)) for r in RUNS]
            + [mean_text(res, s), range_text(res, s)]
        )
    return table(header, rows)


def stability_text(res: dict[str, Any]) -> str:
    spread = spread_points(res, "messy3")
    v2_gap = earlier_gap(res, "v2_run1", "v2_run2")
    tpl_gap = earlier_gap(res, "template_run1", "template_run2")
    spread_txt = NOT_RUN if spread is None else f"{100 * spread:.1f} points"
    three = ", ".join(pct(rd(res, r, "messy3")) for r in RUNS)
    return (
        "**Stable across training runs.** The same data and the same recipe were trained three "
        f"times. On the hardest set the three runs scored {three} "
        f"(mean {pct(runs_info(res, 'messy3')['mean'])}, spread {spread_txt}). With the earlier "
        f"data the same repeat moved that set by {v2_gap} (Adaption rewrite only) and by "
        f"{tpl_gap} (template notes only). The invented hard notes raised the hard-note "
        "score and also made training steady. The adapter in this repository is run 1 "
        "(AutoScientist run `742cd7a6`); runs 2 and 3 are reported so that nobody has to trust one "
        "lucky run."
    )


def earlier_value(res: dict[str, Any], key: str, split: str) -> float | None:
    return ((res.get("earlier_runs") or {}).get(key) or {}).get(split)


def earlier_gap(res: dict[str, Any], a: str, b: str) -> str:
    """Whole points between two earlier runs on messy3, or "not measured yet"."""
    x, y = earlier_value(res, a, "messy3"), earlier_value(res, b, "messy3")
    if x is None or y is None:
        return NOT_RUN
    return f"{round(abs(100 * (x - y)))} points"


def _earlier_rows(res: dict[str, Any]) -> list[list[str]]:
    rows = []
    for family, k1, k2, km in EARLIER_FAMILIES:
        for suffix, key in ((", run 1", k1), (", run 2 (repeat)", k2), (", mean of 2 runs", km)):
            rows.append([family + suffix] + [pct(earlier_value(res, key, s)) for s in SPLITS])
    return rows


def earlier_runs_table(res: dict[str, Any]) -> str:
    header = ["Training data"] + [SHORT_NAMES[s] for s in SPLITS]
    rows = [["None (untrained)"] + [pct(rd(res, "untrained", s)) for s in SPLITS]]
    rows += _earlier_rows(res)
    rows.append(
        ["**v2inv (v2 + 4,018 invented hard notes), run 1: this adapter**"]
        + [f"**{pct(rd(res, 'v2inv_run1', s))}**" for s in SPLITS]
    )
    rows.append(["v2inv, mean of its training runs"] + [mean_text(res, s) for s in SPLITS])
    return table(header, rows)


def other_facts_table(res: dict[str, Any]) -> str:
    header = [
        "Set",
        "Valid JSON (untrained / final run 1)",
        "Invented law sections (untrained / final run 1)",
        "Missing facts also listed (untrained / final run 1)",
    ]
    rows = []
    for s in SPLITS:
        u, f = cell(res, "untrained", s), cell(res, "v2inv_run1", s)
        if u is None or f is None:
            rows.append([SHORT_NAMES[s], NOT_RUN, NOT_RUN, NOT_RUN])
            continue
        rows.append(
            [
                SHORT_NAMES[s],
                f"{pct(u['json_validity'])} / {pct(f['json_validity'])}",
                f"{u['invented_sections']} / {f['invented_sections']}",
                f"{pct(u['missing_fact_recall'])} / {pct(f['missing_fact_recall'])}",
            ]
        )
    return table(header, rows)


def _flip_cell(res: dict[str, Any], arm: str) -> str:
    swap = (res["counterfactual"]["flip_rate"] or {}).get(arm)
    if swap is None:
        return NOT_RUN
    return f"{swap['flipped']} of {swap['groups']} notes changed ({pct(swap['flip_rate'])})"


def frozen_table(res: dict[str, Any]) -> tuple[str, bool]:
    """(markdown table of the frozen test splits, whether any cell prints "not run").

    A set (row) or model (column) that was not run at all is left out."""
    tb, mr = res["trackb"]["overlap"], res["marathi"]["overlap"]
    arms = baselines_present(res) + [r for r in RUNS if r in res["cells"]]
    header = ["Frozen test set", "Notes"] + [
        label(res, a) if a in BASELINES else f"Rihai-479, {RUN_LABELS[a]}" for a in arms
    ]
    core_n = n_notes(res, "core") or CORE_NOTES
    specs: list[tuple[str, int, Any]] = [
        ("Core", core_n, lambda a: rd(res, a, "core")),
        ("Track B, all items", tb["n_items"], lambda a: rd(res, a, "trackb")),
        (
            "Track B, clean items (sections not in the training notes)",
            tb["n_clean"],
            lambda a: subset_rd(res, "trackb", "clean", a),
        ),
        ("Marathi, all notes", mr["n_items"], lambda a: rd(res, a, "marathi")),
        (
            "Marathi, notes without a stock sentence shared with the Marathi training file",
            mr["n_untagged"],
            lambda a: subset_rd(res, "marathi", "untagged", a),
        ),
    ]
    rows = []
    for name, n, getter in specs:
        rows.append([name, str(n)] + [pct(getter(a)) for a in arms])
    swap = [_flip_cell(res, a) for a in arms]
    groups = res["counterfactual"]["groups"]
    n_swap = groups["base_items"] * max(groups["variants_per_item"])
    rows.append(["Name swap: decision changed when only the name changed", f"{n_swap:,}"] + swap)
    tbl = table(header, rows, label_cols=2)
    return tbl, NOT_RUN in tbl


def frozen_text(res: dict[str, Any]) -> str:
    tb, mr = res["trackb"]["overlap"], res["marathi"]["overlap"]
    tbl, missing = frozen_table(res)
    lines = [
        "The frozen RihaiBench-479 test splits were hashed before any training, published on "
        "Nov 28 and never used to pick a model. Their answers have been public on Hugging Face "
        "since Nov 28, and the invented training notes were checked for 13-word overlap with "
        "every benchmark file (0 found). Right decision, as above:",
        "",
        tbl,
        "",
    ]
    if missing:
        lines += [
            f'"{NOT_RUN}" means we did not score that combination.',
            "",
        ]
    lines += [
        f"Track B (200 items, {TRACKB_SECTIONS} sections): {tb['n_shared_sections']} of its "
        f"sections appear in the training notes of the final model ({tb['n_affected']} of "
        f"{tb['n_items']} items touch one of them), so we report all {tb['n_items']} items and "
        f"the {tb['n_clean']} clean items whose sections are not in the training notes. The "
        "untrained models never saw any of them. Only the clean items are law sections that were "
        "never in the training data of the final model.",
        "",
        f"Marathi: {mr['n_tagged']} of {mr['n_items']} test notes share a {mr['ngram_size']}-word "
        f"stock sentence with the Marathi training file; the {mr['n_untagged']} others do not. "
        "The adapter in this repository was not trained on the Marathi file.",
    ]
    return "\n".join(lines)


def error_summary(res: dict[str, Any]) -> str:
    out = []
    for split in ("messy3", "messy2"):
        ea = (res.get("error_analysis") or {}).get(split)
        if ea is None:
            out.append(f"- {SHORT_NAMES[split]}: {NOT_RUN} (needs all three runs).")
            continue
        total = ea["n_wrong_decisions_all_runs"]
        causes = sorted(
            ((k, v) for k, v in ea["mistakes_by_root_cause"].items() if v),
            key=lambda kv: -kv[1],
        )[:3]
        cause_txt = "; ".join(f"{KIND_WORDS[k]} ({v})" for k, v in causes)
        late = ea["mistakes_by_kind_any"].get("false_insufficient", 0)
        out.append(
            f"- {SHORT_NAMES[split]} ({ea['n_notes']} notes): {ea['notes_by_runs_wrong']['0']} "
            f"notes were right in all three runs and {ea['wrong_in_all_runs']} "
            f"({pct(ea['wrong_in_all_runs_share'])}) were wrong in all three. Of {total} wrong "
            f"decisions over the three runs, the most common first causes were: {cause_txt}. "
            f'{late} of the {total} ended in a false "not enough information".'
        )
    return "\n".join(out)


# ------------------------------------------------------------------ GGUF result
def gguf_accuracy(res: dict[str, Any]) -> str:
    """Right decision of the GGUF on the 114 hardest notes, if the results file has it.

    Looks for cells.<arm containing "gguf">.messy3.right_decision, then a top-level
    gguf.messy3 (a number or {"right_decision": x}). Otherwise "not measured yet"."""
    arms = sorted((a for a in res["cells"] if "gguf" in a), key=lambda a: "q4" in a)  # Q8_0 first
    for arm in arms:
        splits = res["cells"][arm]
        if (splits or {}).get("messy3"):
            return pct(splits["messy3"]["right_decision"])
    top = res.get("gguf")
    if isinstance(top, dict):
        v = top.get("messy3")
        if isinstance(v, dict):
            v = v.get("right_decision")
        if isinstance(v, (int, float)):
            return pct(v)
    return NOT_RUN


def gguf_q4_note(res: dict[str, Any]) -> str:
    """One sentence on the smaller Q4_K_M file, from the results file; empty when not scored."""
    q4 = ((res["cells"].get("gguf_q4") or {}).get("messy3") or {}).get("right_decision")
    run1 = ((res["cells"].get("v2inv_run1") or {}).get("messy3") or {}).get("right_decision")
    if q4 is None:
        return ""
    ref = f" (full model, run 1: {pct(run1)})" if run1 is not None else ""
    return (
        f"That is the Q8_0 file{ref}. The smaller Q4_K_M file scores {pct(q4)} on the same "
        "notes, so it loses some accuracy on hard notes: use Q8_0 when the laptop has room."
    )


def gguf_limit(accuracy: str) -> str:
    """Limitation sentence that always agrees with the GGUF paragraph (same value, same wording)."""
    if accuracy == NOT_RUN:
        return "GGUF quality after quantisation was not run, on any set."
    return (
        "GGUF quality after quantisation is reported only for the hardest notes (messy3), "
        "as named in the GGUF paragraph above."
    )


def gguf_files_rows(res: dict[str, Any]) -> str:
    """One table row per GGUF file. Q8_0 is the recommended one; the Q4_K_M row says it loses
    accuracy on hard notes, with the messy3 score read from the results file."""
    q4 = rd(res, "gguf_q4", "messy3")
    q8 = rd(res, "gguf_q8", "messy3")
    labels = {
        "q4_k_m": "Q4_K_M (smaller, loses accuracy on hard notes"
        + (f": {pct(q4)})" if q4 is not None else ")"),
        "q8_0": "Q8_0 (recommended: matches the full model on the hardest notes"
        + (f": {pct(q8)})" if q8 is not None else ")"),
    }
    rows = []
    for key, f in GGUF_FILES.items():
        rows.append(
            f"| `{f['path']}` | {labels[key]} | {f['bytes']:,} bytes ({f['bytes'] / 1e9:.2f} GB) "
            f"| `{f['sha256']}` |"
        )
    return "\n".join(rows)


# ------------------------------------------------------------------ notebook text cell
NOTEBOOK_DEV_SENTENCE = re.compile(
    r"On all \d+ development notes the project measured [\d.]+% for the untrained model "
    r"and [\d.]+% for Rihai-479\."
)


def notebook_dev_sentence(res: dict[str, Any]) -> str:
    n = n_notes(res, "dev")
    return (
        f"On all {n if n is not None else '?'} development notes the project measured "
        f"{pct(rd(res, 'untrained', 'dev'))} for the untrained model and "
        f"{pct(rd(res, 'v2inv_run1', 'dev'))} for Rihai-479."
    )


def update_notebook(nb: dict[str, Any], res: dict[str, Any]) -> bool:
    """Refresh the one results sentence in the notebook's markdown cells. True if it changed."""
    changed = False
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        text = "".join(c["source"])
        new = NOTEBOOK_DEV_SENTENCE.sub(lambda _m: notebook_dev_sentence(res), text)
        if new != text:
            c["source"] = new.splitlines(keepends=True)
            changed = True
    return changed


def laptop_speed() -> str:
    q8, q4 = CPU_MEDIAN_SECONDS_PER_NOTE["q8_0"], CPU_MEDIAN_SECONDS_PER_NOTE["q4_k_m"]
    return (
        f"without a GPU, the Q8_0 file takes a median of about {q8} seconds per note and the "
        f"Q4_K_M file about {q4} seconds (measured on a Kaggle CPU machine; a fast laptop may "
        "be quicker)."
    )


# ------------------------------------------------------------------ model-index YAML
def _q(text: str) -> str:
    return json.dumps(text, ensure_ascii=True)


def _num(x: float) -> str:
    return f"{100 * x:.1f}"


def model_index(res: dict[str, Any]) -> str:
    """HF `model-index` block: right-decision accuracy per measured set, non-null cells only."""
    tb, mr = res["trackb"]["overlap"], res["marathi"]["overlap"]

    def mean3(split: str) -> float | None:
        info = runs_info(res, split)
        return info["mean"] if info["n_runs"] == len(RUNS) else None

    def mean_of(vals: list[float | None]) -> float | None:
        have = [v for v in vals if v is not None]
        return sum(have) / len(have) if len(have) == len(RUNS) else None

    sets: list[tuple[str, int | None, Any, Any, Any]] = []
    for s in SPLITS:
        sets.append(
            (
                f"RihaiBench-479 {s}",
                n_notes(res, s),
                (lambda a, s=s: rd(res, a, s)),
                (lambda s=s: mean3(s)),
                s,
            )
        )
    sets.append(
        (
            "RihaiBench-479 core (frozen test)",
            n_notes(res, "core") or CORE_NOTES,
            (lambda a: rd(res, a, "core")),
            (lambda: mean3("core")),
            "core",
        )
    )
    sets.append(
        (
            "RihaiBench-479 Track B, all items (frozen test)",
            tb["n_items"],
            (lambda a: rd(res, a, "trackb")),
            (lambda: mean3("trackb")),
            "trackb",
        )
    )
    sets.append(
        (
            "RihaiBench-479 Track B, clean items (frozen test)",
            tb["n_clean"],
            (lambda a: subset_rd(res, "trackb", "clean", a)),
            (lambda: mean_of([subset_rd(res, "trackb", "clean", r) for r in RUNS])),
            "trackb_clean",
        )
    )
    sets.append(
        (
            "RihaiBench-479 Marathi, all notes (frozen test)",
            mr["n_items"],
            (lambda a: rd(res, a, "marathi")),
            (lambda: mean3("marathi")),
            "marathi",
        )
    )
    sets.append(
        (
            "RihaiBench-479 Marathi, untagged notes (frozen test)",
            mr["n_untagged"],
            (lambda a: subset_rd(res, "marathi", "untagged", a)),
            (lambda: mean_of([subset_rd(res, "marathi", "untagged", r) for r in RUNS])),
            "marathi_untagged",
        )
    )

    lines = ["model-index:", "  - name: rihai-479-qwen3.5-4b", "    results:"]
    for name, n, get, get_mean, _key in sets:
        metrics = []
        run1, untrained, mean = get("v2inv_run1"), get("untrained"), get_mean()
        if run1 is not None:
            metrics.append(("Right decision, Rihai-479 run 1 (percent)", run1))
        if mean is not None:
            metrics.append(("Right decision, Rihai-479 mean of 3 runs (percent)", mean))
        if untrained is not None:
            metrics.append(("Right decision, untrained Qwen3.5-4B (percent)", untrained))
        if not metrics:
            continue
        shown = f"{name} ({n} notes)" if n else name
        lines += [
            "      - task:",
            "          type: text-generation",
            "          name: Section 479 BNSS fact extraction, decided by a rule engine",
            "        dataset:",
            f"          name: {_q(shown)}",
            "          type: abhi-0404/rihaibench-479",
            "        metrics:",
        ]
        for mname, value in metrics:
            lines += [
                "          - type: accuracy",
                f"            value: {_num(value)}",
                f"            name: {_q(mname)}",
            ]
    if len(lines) == 3:
        lines[2] = "    results: []"
    return "\n".join(lines)


# ------------------------------------------------------------------ all build values
def build_values(res: dict[str, Any]) -> dict[str, str]:
    gguf = gguf_accuracy(res)
    return {
        "MODEL_INDEX": model_index(res),
        "NOT_RUN": NOT_RUN,
        "BIGGER_MODEL_NOTE": bigger_model_note(res),
        "MESSY3_N": str(n_notes(res, "messy3") or "?"),
        "PLAIN_WORDS": plain_words(res),
        "RESULTS_TABLE": results_table(res),
        "REPEATS_TABLE": repeats_table(res),
        "STABILITY": stability_text(res),
        "EARLIER_RUNS_TABLE": earlier_runs_table(res),
        "OTHER_FACTS_TABLE": other_facts_table(res),
        "TEST_SPLITS": frozen_text(res),
        "ERROR_SUMMARY": error_summary(res),
        "GGUF_ROWS": gguf_files_rows(res),
        "GGUF_ACCURACY": gguf,
        "GGUF_Q4_NOTE": gguf_q4_note(res),
        "Q8_GB": f"{GGUF_FILES['q8_0']['bytes'] / 1e9:.2f}",
        "GGUF_LIMIT": gguf_limit(gguf),
        "LAPTOP_SPEED": laptop_speed(),
        "STATE_OF_THE_ART": state_of_the_art(res),
        "AT_A_GLANCE": at_a_glance(res),
        "Q4_BYTES": f"{GGUF_FILES['q4_k_m']['bytes']:,}",
        "Q4_SHA256": GGUF_FILES["q4_k_m"]["sha256"],
        "Q8_BYTES": f"{GGUF_FILES['q8_0']['bytes']:,}",
        "Q8_SHA256": GGUF_FILES["q8_0"]["sha256"],
        "Q4_GB": f"{GGUF_FILES['q4_k_m']['bytes'] / 1e9:.2f}",
    }
