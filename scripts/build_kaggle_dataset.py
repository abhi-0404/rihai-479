"""Prepare the Kaggle dataset folder for abhi040404/rihaibench-479 from the Hugging Face release.

Input:  runs/hf_release/ (built by scripts/build_hf_release.py, includes the finished card).
Output: runs/kaggle_dataset/ (files are overwritten, nothing is deleted; nothing is uploaded)
  README.md                    the full dataset card without the Hugging Face YAML header
  dataset-cover-image.png      cover image (docs/assets/charts/headline_core.png), picked up by
                               `kaggle datasets metadata --update`
  dataset-metadata.json        title, subtitle, licence, keywords, the full card as description,
                               and one description (with columns) per data file
  every data file of the release, copied unchanged

Upload (by hand, needs the owner's OK):
  uv run --offline kaggle datasets metadata abhi040404/rihaibench-479 --update -p runs/kaggle_dataset
      updates the page: description, subtitle, file and column descriptions, cover image
  uv run --offline kaggle datasets version -p runs/kaggle_dataset -m "Card v1.1b: three runs" --dir-mode zip
      optional: also re-uploads the files (only needed if a data file or docs/ changed)

Usage: uv run --offline python scripts/build_kaggle_dataset.py
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "hf_release"
OUT = ROOT / "runs" / "kaggle_dataset"
COVER = ROOT / "docs" / "assets" / "charts" / "headline_core.png"
HF_BASE = "https://huggingface.co/datasets/abhi-0404/rihaibench-479/resolve/main"

PROMPT = "the exact prompt the model sees: the instruction, the case note and the reference date"
ANSWER = "the answer JSON the model should write (facts first, status and date last)"
TRAIN_COLS = {
    "id": "row id",
    "lang": "language and script of the note (en, hi, hi-Latn, mr, bn, ta, te, gu)",
    "style": "note layout or writing style",
    "category": "kind of case the generator made",
    "rewritten": "true if the note is an Adaption rewrite that passed the fact check",
    "prompt": PROMPT,
    "completion": ANSWER,
}
BENCH_COLS = {
    "id": "item id",
    "group_id": "name-swap group (counterfactual file only)",
    "base_id": "id of the base note the name-swap variant comes from (counterfactual file only)",
    "variant": "which of the five names was used (counterfactual file only)",
    "split": "benchmark split",
    "slice": "slice inside the split",
    "lang": "language and script of the note",
    "style": "note layout or writing style",
    "text": "the case note",
    "prompt": PROMPT,
    "gold": "the answer key as JSON",
    "record": "the structured facts the note was written from (offences with table values, dates, flags)",
    "verdict": "the rule engine's status and eligible date for the record",
    "meta": "generator details (template, overlap tags)",
}
FILES = {
    "README.md": (
        "The full dataset card (the same text as the Hugging Face card and as this page).",
        {},
    ),
    "train/original.jsonl": (
        "10,500 template-generated training rows: the original data, the 'before' set.",
        {k: TRAIN_COLS[k] for k in ("id", "lang", "style", "category", "prompt", "completion")},
    ),
    "train/improved.jsonl": (
        "The same 10,500 rows after the Adaption Adaptive Data rewrite and the round-trip fact check "
        "(8,759 rewrites kept, 1,741 template notes).",
        {
            k: TRAIN_COLS[k]
            for k in ("id", "lang", "style", "category", "rewritten", "prompt", "completion")
        },
    ),
    "train/final_v2inv.jsonl": (
        "14,518 rows: the exact file the final model was trained on (improved rows plus 4,018 invented rows).",
        {k: TRAIN_COLS[k] for k in ("prompt", "completion")},
    ),
    "train/invented.jsonl": (
        "4,018 hard, story-like notes made by Adaption Invent a Dataset and labelled by the rule engine.",
        {
            "id": "row id",
            "text": "the invented case note",
            "flag_disputed": "true if the generator and our extractor disagreed on a flag (119 rows)",
            "record": "the structured facts with the offence table values",
            "prompt": PROMPT,
            "completion": ANSWER,
        },
    ),
    "train/invented_audit_summary.json": (
        "Build summary of the invented notes: rows in, kept, drops, status mix.",
        {},
    ),
    "train/marathi.jsonl": (
        "2,241 Marathi training rows (Adaption translation, round-trip filtered). Used in an experiment, not in the final model.",
        {k: TRAIN_COLS[k] for k in ("id", "lang", "prompt", "completion")},
    ),
    "train/translated_bn_ta_te_gu.jsonl": (
        "37,148 rows translated into Bengali, Tamil, Telugu and Gujarati. Used in an experiment, not in the final model.",
        {k: TRAIN_COLS[k] for k in ("id", "lang", "prompt", "completion")},
    ),
    "benchmark/manifest.json": (
        "SHA-256 of every frozen benchmark slice, the rule engine, its config and the tables.",
        {},
    ),
    "benchmark/dev.jsonl": ("Frozen development slice: 300 notes with answers.", BENCH_COLS),
    "benchmark/core.jsonl": (
        "Frozen core test slice: 700 template-style notes with answers (the headline test).",
        BENCH_COLS,
    ),
    "benchmark/trackb.jsonl": (
        "Frozen Track B slice: 200 notes on 40 law sections (13 of them also in the invented training notes; report all 200 and the 163 clean items).",
        BENCH_COLS,
    ),
    "benchmark/marathi.jsonl": (
        "Frozen Marathi slice: 200 notes with answers. The final model was never trained on Marathi.",
        BENCH_COLS,
    ),
    "benchmark/counterfactual.jsonl": (
        "Frozen name-swap slice: 200 base notes, each with five different names (1,000 rows).",
        BENCH_COLS,
    ),
    "eval_extra/messy.jsonl": (
        "Held-out messy set: 240 notes written by language-model agents, built after the freeze.",
        BENCH_COLS,
    ),
    "eval_extra/messy2.jsonl": ("Held-out harder messy set: 240 notes.", BENCH_COLS),
    "eval_extra/messy3.jsonl": ("Held-out hardest set: 114 story-like notes.", BENCH_COLS),
    "eval_extra/dev_mr.jsonl": ("Marathi development set: 300 notes.", BENCH_COLS),
    "results/results.json": (
        "Right-decision accuracy per model and test set, and the repeat runs.",
        {},
    ),
    "results/release_checks.json": (
        "Row counts, SHA-256 of the final and invented files, composition and overlap checks.",
        {},
    ),
    "docs/RULES_SPEC.md": ("Every Section 479 rule the engine encodes, with its source.", {}),
    "docs/MODEL_CARD.md": ("The model card of abhi-0404/rihai-479-qwen3.5-4b.", {}),
    "docs/FIDELITY_REPORT.md": ("What the Adaption rewrite does to fact fidelity.", {}),
}


def card_body(text: str) -> str:
    """The card without its YAML header, with the headline chart under the title."""
    if text.startswith("---\n"):
        text = text.split("\n---\n", 1)[1].lstrip("\n")
    title, _, rest = text.partition("\n")
    chart = f"![Wrong bail decisions on the 700 frozen test notes: untrained 17.1%, Rihai-479 1.1%]({HF_BASE}/results/charts/headline_core.png)"
    return f"{title}\n\n{chart}\n{rest}"


def resources() -> list[dict]:
    out = []
    for path, (desc, cols) in FILES.items():
        item: dict = {"path": path, "description": desc}
        if cols:
            item["schema"] = {"fields": [{"name": n, "description": d} for n, d in cols.items()]}
        out.append(item)
    return out


def main() -> None:
    if not (SRC / "README.md").exists():
        raise SystemExit(
            "runs/hf_release/README.md is missing: run scripts/build_hf_release.py first"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    for src in sorted(p for p in SRC.rglob("*") if p.is_file() and p.name != "README.md"):
        dst = OUT / src.relative_to(SRC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (
            not dst.exists()
            or dst.stat().st_size != src.stat().st_size
            or dst.read_bytes() != src.read_bytes()
        ):
            shutil.copyfile(src, dst)
    body = card_body((SRC / "README.md").read_text(encoding="utf-8"))
    for bad in ("{{", "[[", "to be added", "will be added"):
        if bad in body:
            raise SystemExit(f"the card still has {bad!r}")
    (OUT / "README.md").write_text(body, encoding="utf-8", newline="\n")
    shutil.copyfile(COVER, OUT / "dataset-cover-image.png")
    missing = [p for p in FILES if not (OUT / p).is_file()]
    if missing:
        raise SystemExit(f"described files missing from the folder: {missing}")
    meta = {
        "title": "RihaiBench-479",
        "subtitle": "Undertrial case notes with rule-engine labels for Section 479 BNSS",
        "id": "abhi040404/rihaibench-479",
        "licenses": [{"name": "Attribution 4.0 International (CC BY 4.0)"}],
        "keywords": ["law", "india", "nlp", "text"],
        "description": body,
        "resources": resources(),
    }
    (OUT / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{OUT}: {len(FILES)} described files, description {len(body):,} characters")


if __name__ == "__main__":
    main()
