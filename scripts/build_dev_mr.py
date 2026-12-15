"""Build the Marathi development slice data/bench_dev/dev_mr.jsonl (not part of the frozen bench).

The frozen dev split has no Marathi items, and the frozen `marathi` test slice must stay untouched
until the final model is chosen. This slice fills that gap: 300 Marathi items rendered with the same
Marathi test templates as the test slice, from their own record stream (seed offset 1002).

Leak checks against every training note we have used (template train file, rewritten v2,
v2+Marathi with the Adaption-translated Marathi rows, v4) and the frozen test slices:
  - an exact duplicate of a training or test note stops the script;
  - a shared 13-word run is allowed but tagged: the row gets meta["train_ngram_overlap"] = True and
    its id is listed in the manifest. (Known case: template T-mr-family-1 ends with the stock
    sentence "convicted before / no other case pending / today's date", which the Adaption
    Marathi translation also produced. Report Marathi scores on all items and on untagged items.)

Run: uv run --offline python scripts/build_dev_mr.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from rihai.bench.build import DEFAULT_SEED, build_slice, mix_summary, slice_seed
from rihai.bench.freeze import write_slice
from rihai.verify.dedup import compare

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "bench_dev"
NGRAM = 13
TRAIN_FILES = [
    "data/gen/train.jsonl",
    "data/main/train_final_v2.jsonl",
    "data/night/train_v2_mr.jsonl",
    "data/night/train_v4.jsonl",
]
TEST_SLICES = ["core", "trackb", "marathi", "counterfactual"]
PROMPT_MARK = "\n\nCase note:\n"


def _note(row: dict) -> str | None:
    """The case note of a training row: `text`, or the note inside `prompt`."""
    if row.get("text"):
        return row["text"]
    prompt = row.get("prompt", "")
    if PROMPT_MARK in prompt:
        return prompt.split(PROMPT_MARK, 1)[1].rsplit("\n\nJSON:", 1)[0]
    return None


def _notes(path: Path) -> list[str]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            note = _note(json.loads(line))
            if note:
                out.append(note)
    return out


def main() -> int:
    rows = build_slice("dev_mr", DEFAULT_SEED)
    texts = [r["text"] for r in rows]
    report: dict = {
        "slice": "dev_mr",
        "split": "dev",
        "rows": len(rows),
        "seed": slice_seed(DEFAULT_SEED, "dev_mr"),
        "note": "Marathi test templates, not native-reviewed. Development only, not frozen.",
        "mix": mix_summary(rows),
        "train_overlap": {},
    }
    exact = 0
    tagged: set[int] = set()
    for rel in TRAIN_FILES:
        path = ROOT / rel
        if not path.is_file():
            print(f"missing training file {rel}", file=sys.stderr)
            return 2
        summary = compare(texts, _notes(path), n=NGRAM).summary()
        tagged.update(summary.pop("flagged_a_indices"))
        report["train_overlap"][rel] = summary
        exact += summary["exact_duplicates"]

    test_texts = []
    for name in TEST_SLICES:
        with (ROOT / "bench_frozen" / f"{name}.jsonl").open(encoding="utf-8") as f:
            test_texts += [json.loads(line)["text"] for line in f]
    test_exact = len(compare(texts, test_texts, n=NGRAM).exact)
    report["test_exact_overlap"] = test_exact

    if exact or test_exact:
        print(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"LEAK: {exact} exact train duplicates, {test_exact} exact test duplicates",
              file=sys.stderr)
        return 1

    for i, row in enumerate(rows):
        row["meta"]["train_ngram_overlap"] = i in tagged
    report["train_ngram_overlap_ids"] = [rows[i]["id"] for i in sorted(tagged)]
    report["clean_rows"] = len(rows) - len(tagged)

    out = OUT_DIR / "dev_mr.jsonl"
    report["sha256"] = write_slice(out, rows)
    report["file_sha256_check"] = hashlib.sha256(out.read_bytes()).hexdigest()
    (OUT_DIR / "dev_mr_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
