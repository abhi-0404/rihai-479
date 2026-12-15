"""Turn sampled records into rendered rows and write them to disk.

Row schema (data/gen/<split>.jsonl), one JSON object per line:
  id, split, lang, style, text, prompt, completion, record, verdict, meta
where `prompt` = rihai.gen.prompt.build_prompt(text) and `completion` is the gold ModelOutput JSON.
`meta` carries template_id, track (A closed-book, B open-book), category, stated_max, the
identity tags (for the name-swap test) and `distractors` (the true-but-irrelevant facts written into
the note, see rihai.gen.distractors; an empty list when the row has none). The gold labels never
depend on them.

The Adaption-ready file holds the columns docs/ADAPTION_API.md maps: `prompt` and `completion`
(column_mapping={"prompt": "prompt", "completion": "completion"}), plus `id` as an unmapped join key
(it is not known whether the platform keeps unmapped columns; pass include_id=False for a strict
two-column file).

The test templates are imported lazily and only for split == "test", so a train/dev export never
loads templates_test.
"""

from __future__ import annotations

import csv
import importlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from rihai.gen.distractors import DEFAULT_DISTRACTOR_RATE, sample_distractors
from rihai.gen.names_places import draw_identity, get_pools
from rihai.gen.prompt import build_prompt, gold_completion
from rihai.gen.sampler import Mix, OffencePool, Split, class_of, default_pool, sample_records

DEFAULT_LANGS = ("en", "hi", "hi-Latn")
STYLES = ("fir", "note", "family")
TRAIN_STATED_MAX_SHARE = 0.10


def _renderer(split: str):
    name = "rihai.gen.templates_test" if split == "test" else "rihai.gen.templates_train"
    return importlib.import_module(name)


def make_rows(
    n: int,
    split: Split = "train",
    seed: int = 479,
    mix: Mix | None = None,
    pool: OffencePool | None = None,
    langs: tuple[str, ...] = DEFAULT_LANGS,
    distractor_rate: float = DEFAULT_DISTRACTOR_RATE,
) -> list[dict[str, Any]]:
    """n rendered rows. Deterministic given the arguments.

    `distractor_rate` is the share of rows that get at least one distractor sentence (0 turns them
    off). The distractors come from their own rng stream, so they never change the facts, the
    identity or the template of a row.
    """
    pool = pool or default_pool()
    renderer = _renderer(split)
    if split != "test" and "mr" in langs:
        raise ValueError("Marathi templates exist only for the test split")
    pairs = sample_records(n, split, seed, mix, pool)
    pools = get_pools(split)
    combos = [(lang, style) for lang in langs for style in STYLES]

    rows: list[dict[str, Any]] = []
    for i, (record, verdict) in enumerate(pairs):
        rng = random.Random(f"rihai-gen:{seed}:{split}:render:{i}")
        lang, style = combos[i % len(combos)]
        track = "B" if any(pool.is_trackb(o.code, o.section) for o in record.offences) else "A"
        identity = draw_identity(rng, pools, lang)
        share_roll = rng.random()
        stated_max = track == "B" if split == "test" else share_roll < TRAIN_STATED_MAX_SHARE
        distractors = sample_distractors(
            record,
            random.Random(f"rihai-gen:{seed}:{split}:distract:{i}"),
            pools,
            pool,
            rate=distractor_rate,
            identity=identity,
        )
        rendered = renderer.render(
            record,
            identity,
            lang=lang,
            style=style,
            rng=rng,
            stated_max=stated_max,
            distractors=distractors,
        )
        rows.append(
            {
                "id": f"{split}-{i:06d}",
                "split": split,
                "lang": lang,
                "style": style,
                "text": rendered.text,
                "prompt": build_prompt(rendered.text),
                "completion": gold_completion(record, verdict),
                "record": record.model_dump(mode="json"),
                "verdict": verdict.model_dump(mode="json"),
                "meta": {
                    "template_id": rendered.template_id,
                    "track": track,
                    "category": class_of(record, verdict),
                    "stated_max": stated_max,
                    "identity": identity.as_dict(),
                    "distractors": [d.as_dict() for d in distractors],
                },
            }
        )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def write_adaption(
    rows: list[dict[str, Any]],
    base: Path,
    fmt: str = "both",
    include_id: bool = True,
) -> list[Path]:
    """Write <base>.jsonl and/or <base>.csv with columns [id,] prompt, completion."""
    if fmt not in ("jsonl", "csv", "both"):
        raise ValueError("fmt must be jsonl, csv or both")
    columns = (["id"] if include_id else []) + ["prompt", "completion"]
    base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if fmt in ("jsonl", "both"):
        path = base.with_suffix(".jsonl")
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps({c: row[c] for c in columns}, ensure_ascii=False) + "\n")
        written.append(path)
    if fmt in ("csv", "both"):
        path = base.with_suffix(".csv")
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({c: row[c] for c in columns})
        written.append(path)
    return written


def pick_sample(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """k rows spread evenly across the file (and so across classes, languages and styles)."""
    if k >= len(rows):
        return list(rows)
    step = len(rows) / k
    return [rows[int(i * step)] for i in range(k)]


def distribution(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Counts by class, status, language, style, track and era code."""
    return {
        "class": dict(Counter(r["meta"]["category"] for r in rows)),
        "status": dict(Counter(r["verdict"]["status"] for r in rows)),
        "lang": dict(Counter(r["lang"] for r in rows)),
        "style": dict(Counter(r["style"] for r in rows)),
        "track": dict(Counter(r["meta"]["track"] for r in rows)),
        "code": dict(
            Counter(
                r["record"]["offences"][0]["code"] if r["record"]["offences"] else "none"
                for r in rows
            )
        ),
        "n_offences": dict(Counter(str(len(r["record"]["offences"])) for r in rows)),
    }
