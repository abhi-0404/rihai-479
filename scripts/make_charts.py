"""Results charts for the writeup, the Hackyard submission and the LinkedIn post.

Draws four PNGs into docs/assets/charts/ with Pillow only. Numbers come from the
score files under runs/eval/ (protocol P status accuracy), from the keep-every-fact
table in docs/FIDELITY_REPORT.md and from data/main/build_summary_v2.json. A bar
whose file is missing is left out and reported on stdout.

Run: uv run --offline python scripts/make_charts.py
"""
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "runs" / "eval"
OUT = ROOT / "docs" / "assets" / "charts"

W = 1200
SURFACE, INK, INK2, RULE = "#ffffff", "#191919", "#666666", "#e3e3e3"
ACCENT, CONTEXT = "#257de0", "#b9b9b9"
FONTS = Path(r"C:\Windows\Fonts")
L, R = 80, W - 80


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


TITLE_F = font("seguisb.ttf", 50)
SUB_F = font("segoeui.ttf", 30)
LABEL_F = font("segoeui.ttf", 32)
LABEL_B = font("seguisb.ttf", 32)
VALUE_F = font("seguisb.ttf", 38)
FOOT_F = font("segoeui.ttf", 25)

missing = []


# ---------------------------------------------------------------- data ----
def p_status(rel, n_expected=None):
    """Protocol P status accuracy from a score directory under runs/eval, or None."""
    f = EVAL / rel / "scores.json"
    if not f.exists():
        missing.append(str(f))
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    if n_expected and d["P"]["n"] != n_expected:
        raise SystemExit(f"{f}: n={d['P']['n']}, expected {n_expected}")
    return 100 * d["P"]["status_accuracy"]


def p_by_lang(rel):
    f = EVAL / rel / "scores.json"
    if not f.exists():
        missing.append(str(f))
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    return {k: 100 * v["p_status_accuracy"] for k, v in d["slices"]["lang"].items()}


def keep_rates():
    """V1 and V2 'keep every fact' shares from the table in docs/FIDELITY_REPORT.md."""
    text = (ROOT / "docs" / "FIDELITY_REPORT.md").read_text(encoding="utf-8")
    m = re.search(r"\| Keep every fact \| \d+ \(([\d.]+)%\) \| \d+ \(([\d.]+)%\) \|", text)
    if not m:
        missing.append("docs/FIDELITY_REPORT.md keep-every-fact row")
        return None, None
    return float(m.group(1)), float(m.group(2))


def final_run_keep():
    f = ROOT / "data" / "main" / "build_summary_v2.json"
    if not f.exists():
        missing.append(str(f))
        return None, None, None
    d = json.loads(f.read_text(encoding="utf-8"))
    # Same base as the probes: rewrites that came back changed (unchanged rows are not rewrites).
    changed = d["rewrite_rows_returned"]["rewritten"]
    return 100 * d["rewrites_kept"] / changed, d["rewrites_kept"], changed


# ------------------------------------------------------------- drawing ----
def wrap(draw, text, fnt, width):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and draw.textlength(trial, font=fnt) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def draw_chart(name, title, subtitle, sections, footnote, legend=None, bar_h=52, label_gap=46,
               gap_after=30):
    """sections: list of (heading or None, [(pct, highlight)]). Horizontal bars, 0 to 100%."""
    canvas = Image.new("RGB", (W, 3200), SURFACE)
    d = ImageDraw.Draw(canvas)
    y = 70
    for line in wrap(d, title, TITLE_F, R - L):
        d.text((L, y), line, font=TITLE_F, fill=INK)
        y += 64
    y += 6
    for line in wrap(d, subtitle, SUB_F, R - L):
        d.text((L, y), line, font=SUB_F, fill=INK2)
        y += 42
    y += 24
    if legend:
        x = L
        for text, colour in legend:
            d.rounded_rectangle((x, y + 6, x + 28, y + 34), radius=4, fill=colour)
            d.text((x + 42, y + 20), text, font=LABEL_F, fill=INK, anchor="lm")
            x += 42 + round(d.textlength(text, font=LABEL_F)) + 50
        y += 56
    d.line((L, y, R, y), fill=RULE, width=2)
    y += 36

    max_w = R - L - 130  # room for the value label at 100%
    for heading, bars in sections:
        highlighted = any(hi for _, hi in bars)
        if heading:
            d.text((L, y), heading, font=LABEL_B if highlighted else LABEL_F, fill=INK)
            y += label_gap
        for pct, hi in bars:
            w = round(max_w * pct / 100)
            colour = hi if isinstance(hi, str) else (ACCENT if hi else CONTEXT)
            d.rounded_rectangle((L, y, L + w, y + bar_h), radius=4, fill=colour)
            d.rectangle((L, y, L + 4, y + bar_h), fill=colour)  # flat baseline end
            shown = Decimal(str(round(pct, 6))).quantize(Decimal("0.1"), ROUND_HALF_UP)
            d.text((L + w + 16, y + bar_h / 2), f"{shown}%", font=VALUE_F, fill=INK, anchor="lm")
            y += bar_h + 10
        y += gap_after - 10

    d.line((L, y, R, y), fill=RULE, width=2)
    y += 22
    for line in wrap(d, footnote, FOOT_F, R - L):
        d.text((L, y), line, font=FOOT_F, fill=INK2)
        y += 34
    y += 50

    OUT.mkdir(parents=True, exist_ok=True)
    img = canvas.crop((0, 0, W, y))
    img.save(OUT / name, "PNG", optimize=True)
    print("written", OUT / name, img.size)


def keep_present(rows):
    """rows: (label, pct, highlight); drop the ones with no number."""
    return [r for r in rows if r[1] is not None]


def simple_chart(name, title, subtitle, rows, footnote):
    rows = keep_present(rows)
    draw_chart(name, title, subtitle, [(lab, [(pct, hi)]) for lab, pct, hi in rows], footnote)


# -------------------------------------------------------------- charts ----
def chart_dev():
    # Regex baseline: runs/eval/regex/dev_v3 (rescored, 0.523; HANDOFF "Regex v3").
    # 2B untrained: scores_rescored (HANDOFF "2B base P 0.587"); the older scores dir is stale.
    z = "{}/zero_shot/dev/"
    rows = [
        ("Simple pattern matcher (no AI)", p_status("regex/dev_v3/scores_rescored", 300), False),
        ("2B model, untrained", p_status(z.format("qwen3.5-2b") + "scores_rescored", 300), False),
        ("2B model, trained (v2b2)",
         p_status(z.format("qwen3.5-2b__v2b2") + "predictions_scores", 300), False),
        ("4B model, untrained", p_status(z.format("qwen3.5-4b") + "scores", 300), False),
        ("4B trained on template data",
         p_status(z.format("qwen3.5-4b__template") + "predictions_scores", 300), False),
        ("4B trained on Adaption-rewritten data (v2)",
         p_status(z.format("qwen3.5-4b__v2") + "predictions_scores", 300), True),
        ("4B v2 plus Marathi",
         p_status(z.format("qwen3.5-4b__v2mr") + "predictions_scores", 300), False),
        ("4B v4", p_status(z.format("qwen3.5-4b__v4") + "predictions_scores", 300), False),
        ("9B trained", p_status(z.format("qwen3.5-9b__v2b9") + "predictions_scores", 300), False),
    ]
    simple_chart(
        "dev_models.png",
        "Which model gets the bail status right",
        "Share of 300 unseen dev notes where the final status was correct",
        rows,
        "Test set: 300 unseen dev notes (English, Hindi, Roman Hindi).",
    )


def chart_messy():
    z = "{}/zero_shot/messy/scores"
    rows = [
        ("4B model, untrained", p_status(z.format("qwen3.5-4b"), 240), False),
        ("4B trained on Adaption-rewritten data (v2)", p_status(z.format("qwen3.5-4b__v2"), 240),
         True),
        ("4B v2 plus Marathi (v2mr)", p_status(z.format("qwen3.5-4b__v2mr"), 240), False),
        ("4B v4", p_status(z.format("qwen3.5-4b__v4"), 240), False),
        ("2B model, untrained", p_status(z.format("qwen3.5-2b"), 240), False),
        ("2B model, trained (v2b2)", p_status(z.format("qwen3.5-2b__v2b2"), 240), False),
    ]
    simple_chart(
        "messy_models.png",
        "Models on messy, realistic notes",
        "Share of 240 messy notes where the final status was correct",
        rows,
        "Test set: 240 messy realistic notes (English, Hindi, Roman Hindi, Marathi; 60 each).",
    )


def chart_language():
    base = p_by_lang("qwen3.5-4b/zero_shot/messy/scores")
    v2 = p_by_lang("qwen3.5-4b__v2/zero_shot/messy/scores")
    langs = [("en", "English"), ("hi", "Hindi"), ("hi-Latn", "Roman Hindi"), ("mr", "Marathi")]
    sections = []
    for code, label in langs:
        bars = []
        if code in base:
            bars.append((base[code], False))
        if code in v2:
            bars.append((v2[code], True))
        if bars:
            sections.append((label, bars))
    draw_chart(
        "messy_by_language.png",
        "Training helps in every language",
        "Share of messy notes with the right bail status, by language",
        sections,
        "Test set: 240 messy realistic notes, 60 per language.",
        legend=[("4B untrained", CONTEXT), ("4B trained (v2)", ACCENT)],
        bar_h=44, label_gap=44, gap_after=34,
    )


def load_results():
    f = EVAL / "final_results.json"
    if not f.exists():
        missing.append(str(f))
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def final_mean(split):
    """Mean right decision (percent) of the three final-model runs, or None."""
    res = load_results()
    info = (res or {}).get("final_model_runs", {}).get(split)
    if not info or info.get("n_runs") != 3:
        missing.append(f"final_model_runs/{split}")
        return None
    return 100 * info["mean"]


def chart_hard():
    """messy2 and messy3: template and v2 as the mean of two runs, v2inv as the mean of three."""
    template_colour, invented_colour = "#4a4a4a", "#0f8a5f"
    sets = [("Hard notes (messy2, 240)", "messy2", 240),
            ("Hardest notes (messy3, 114)", "messy3", 114)]
    arms = [(("qwen3.5-4b",), False),
            (("qwen3.5-4b__template", "qwen3.5-4b__rtpl"), template_colour),
            (("qwen3.5-4b__v2", "qwen3.5-4b__rv2"), True),
            ("final_runs", invented_colour)]
    sections = []
    for label, split, n in sets:
        bars = []
        for runs, colour in arms:
            if runs == "final_runs":
                mean = final_mean(split)
                if mean is not None:
                    bars.append((mean, colour))
                continue
            pcts = [p_status(f"{run}/zero_shot/{split}/scores", n) for run in runs]
            if None not in pcts:
                bars.append((sum(pcts) / len(pcts), colour))
        if bars:
            sections.append((label, bars))
    draw_chart(
        "hard_notes.png",
        "Invented hard notes scored best, and held over three runs",
        "Share of notes with the right bail status, 4B model",
        sections,
        "Held-out agent-written notes. Original and rewritten data: mean of two training runs. "
        "v2 + invented: mean of three training runs (messy3 80.7 to 82.5%). "
        "With the earlier data, repeat runs moved messy3 by 11 to 14 points.",
        legend=[("Untrained", CONTEXT), ("Original", template_colour),
                ("Rewritten (v2)", ACCENT), ("v2 + invented", invented_colour)],
        bar_h=44, label_gap=44, gap_after=34,
    )


def chart_fidelity():
    v1, v2 = keep_rates()
    final_pct, kept, rows_total = final_run_keep()
    rows = [
        ("First rewrite instructions (V1)", v1, False),
        ("Revised rewrite instructions (V2)", v2, True),
    ]
    note = "Test set: 500-row probe, same strict fact checker for V1 and V2."
    if final_pct is not None:
        rows.append((f"Final run, stricter filter ({kept:,} of {rows_total:,} rewrites kept)",
                     final_pct, False))
        note = (f"Probe: 500 rows, same strict checker. "
                f"Final run: {kept:,} of {rows_total:,} changed rewrites passed, with an extra "
                f"check for invented 'not mentioned' lines.")
    simple_chart(
        "fidelity.png",
        "How many rewritten notes kept every fact",
        "Share of Adaption AI rewrites that kept every fact from the original note",
        rows,
        note,
    )


def chart_final_repeats():
    """messy2 and messy3: untrained 4B and the three runs of the final model.
    Reads runs/eval/final_results.json (written by scripts/final_results.py); a run with no
    number yet is left out."""
    f = EVAL / "final_results.json"
    if not f.exists():
        missing.append(str(f))
        return
    res = json.loads(f.read_text(encoding="utf-8"))
    run_colour = "#0f8a5f"
    sets = [("Hard notes (messy2, 240)", "messy2"), ("Hardest notes (messy3, 114)", "messy3")]
    arms = [("Untrained 4B", "untrained", CONTEXT),
            ("Final model, run 1", "v2inv_run1", run_colour),
            ("Final model, run 2", "v2inv_run2", run_colour),
            ("Final model, run 3", "v2inv_run3", run_colour)]
    sections = []
    for heading, split in sets:
        bars = []
        for _label, arm, colour in arms:
            cell = res["cells"].get(arm, {}).get(split)
            if cell is not None:
                bars.append((100 * cell["right_decision"], colour))
        if bars:
            sections.append((heading, bars))
    draw_chart(
        "final_repeats.png",
        "Three runs of the final model, same data",
        "Share of notes with the right bail status, 4B model",
        sections,
        "Held-out agent-written notes. The three runs train the same model on the same data. "
        "Numbers from runs/eval/final_results.json.",
        legend=[("Untrained", CONTEXT), ("Final model (3 runs)", run_colour)],
        bar_h=44, label_gap=44, gap_after=34,
    )


def chart_headline():
    """Frozen core test set (700 notes): share of WRONG decisions, untrained vs prompts vs final."""
    res = load_results()
    if res is None:
        return
    arms = [("Untrained 4B", "untrained", CONTEXT),
            ("Untrained 4B, worked examples in the prompt", "few_shot", CONTEXT),
            ("Untrained 4B, rule written in the prompt", "rule_in_prompt", CONTEXT),
            ("Untrained 9B (twice the size), worked examples", "few_shot_9b", CONTEXT),
            ("Untrained 27B (7x the size, 4-bit), rule in the prompt", "rule_in_prompt_27b", CONTEXT),
            ("Rihai-479 (final 4B), run 1", "v2inv_run1", "#0f8a5f"),
            ("Rihai-479, run 2", "v2inv_run2", "#0f8a5f"),
            ("Rihai-479, run 3", "v2inv_run3", "#0f8a5f")]
    sections = []
    for label, arm, colour in arms:
        cell = res["cells"].get(arm, {}).get("core")
        if cell is None:
            missing.append(f"cells/{arm}/core")
            continue
        sections.append((label, [(100 * (1 - cell["right_decision"]), colour)]))
    draw_chart(
        "headline_core.png",
        "Wrong bail decisions fall from 17 in 100 to about 1 in 100",
        "Share of WRONG decisions on 700 frozen test notes (hashed before training). "
        "Lower is better.",
        sections,
        "Same notes for every model. A decision is wrong when the rule engine, fed the facts the "
        "model read, does not reach the answer key's status. Numbers from "
        "runs/eval/final_results.json.",
        bar_h=40, label_gap=42, gap_after=24,
    )


def chart_flow():
    """How it works: note, model, rule engine, person. Mermaid does not render on Kaggle."""
    w, h = 1200, 600
    canvas = Image.new("RGB", (w, h), SURFACE)
    d = ImageDraw.Draw(canvas)
    d.text((L, 60), "How Rihai-479 works", font=TITLE_F, fill=INK)
    d.text((L, 128), "The model only reads facts. Published rules decide. A person checks.",
           font=SUB_F, fill=INK2)
    boxes = [
        ("Case note", "English, Hindi, Roman Hindi, Marathi", CONTEXT),
        ("Rihai-479", "4B model reads the facts, writes JSON", "#0f8a5f"),
        ("Rule engine", "Section 479 BNSS, published code", ACCENT),
        ("A person", "checks and decides", "#4a4a4a"),
    ]
    bw, gap, top, bh = 230, 42, 230, 230
    small = font("segoeui.ttf", 24)
    for i, (name, desc, colour) in enumerate(boxes):
        x = L + i * (bw + gap)
        d.rounded_rectangle((x, top, x + bw, top + bh), radius=14, fill=colour)
        ink = INK if colour == CONTEXT else SURFACE
        d.text((x + bw / 2, top + 50), name, font=LABEL_B, fill=ink, anchor="mm")
        y = top + 100
        for line in wrap(d, desc, small, bw - 30):
            d.text((x + bw / 2, y), line, font=small, fill=ink, anchor="mm")
            y += 32
        if i < len(boxes) - 1:
            ax, ay = x + bw + 6, top + bh / 2
            d.line((ax, ay, ax + gap - 14, ay), fill=INK2, width=4)
            d.polygon([(ax + gap - 6, ay), (ax + gap - 18, ay - 9), (ax + gap - 18, ay + 9)],
                      fill=INK2)
    y = top + bh + 44
    foot = ("Every label in the training data is computed by the same rule engine, never written "
            "by a language model.")
    for line in wrap(d, foot, FOOT_F, R - L):
        d.text((L, y), line, font=FOOT_F, fill=INK2)
        y += 34
    OUT.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT / "flow.png")


if __name__ == "__main__":
    chart_dev()
    chart_messy()
    chart_language()
    chart_hard()
    chart_fidelity()
    chart_final_repeats()
    chart_headline()
    chart_flow()
    if missing:
        print("MISSING (bars left out):")
        for m in missing:
            print("  ", m)
