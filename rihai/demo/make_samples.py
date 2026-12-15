"""Regenerate rihai/demo/samples/samples.json from the project's own test-style generator.

    uv run --offline python -m rihai.demo.make_samples

Notes come from `make_rows(split="test")` with a fixed seed (the same hand-written test renderers
the benchmark uses, but a different seed and size). A candidate is rejected if its text appears in
bench_frozen/, so no benchmark item is ever shown or shipped with the demo. Each sample keeps its
gold verdict (computed by the engine from the generator's record) for display only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rihai.gen.export import make_rows

ROOT = Path(__file__).resolve().parents[2]
SAMPLES_PATH = Path(__file__).resolve().parent / "samples" / "samples.json"
FROZEN_DIR = ROOT / "bench_frozen"
SEED = 90479
POOL_SIZE = 600

# (status, language) pairs, one sample each, in display order.
WANTED: tuple[tuple[str, str], ...] = (
    ("ELIGIBLE_NOW", "en"),
    ("ELIGIBLE_NOW", "hi"),
    ("ELIGIBLE_ON_DATE", "en"),
    ("ELIGIBLE_ON_DATE", "hi-Latn"),
    ("EXCLUDED_LIFE_OR_DEATH", "en"),
    ("EXCLUDED_LIFE_OR_DEATH", "hi"),
    ("EXCLUDED_MULTIPLE_CASES", "hi-Latn"),
    ("INSUFFICIENT_INFO", "en"),
)


def frozen_texts() -> set[str]:
    """Every case note text in bench_frozen/ (empty set if the folder is absent)."""
    texts: set[str] = set()
    for path in sorted(FROZEN_DIR.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    texts.add(json.loads(line).get("text", ""))
    return texts


def _label(row: dict[str, Any]) -> str:
    verdict = row["verdict"]
    return f"{verdict['status']} ({row['lang']})"


def pick_samples(rows: list[dict[str, Any]], banned: set[str]) -> list[dict[str, Any]]:
    """First usable row for each wanted (status, lang): one offence, no distractor sentences, not a
    benchmark text."""
    picked: list[dict[str, Any]] = []
    for status, lang in WANTED:
        for row in rows:
            if row["verdict"]["status"] != status or row["lang"] != lang:
                continue
            if row["text"] in banned or len(row["record"]["offences"]) != 1:
                continue
            if row["meta"]["distractors"]:
                continue
            picked.append(
                {
                    "id": f"demo-{len(picked) + 1:02d}",
                    "label": _label(row),
                    "lang": row["lang"],
                    "text": row["text"],
                    "gold_status": status,
                    "gold_eligible_from": row["verdict"]["eligible_from"],
                    "record": row["record"],
                }
            )
            break
        else:
            raise RuntimeError(f"no sample found for {status} {lang}")
    return picked


def main() -> None:
    rows = make_rows(POOL_SIZE, "test", SEED)
    samples = pick_samples(rows, frozen_texts())
    SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLES_PATH.write_text(
        json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(samples)} samples to {SAMPLES_PATH}")


if __name__ == "__main__":
    main()
