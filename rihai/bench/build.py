"""Assemble the synthetic parts of RihaiBench-479 (plan section 0.2, research/06 s3.5).

Slices (all rendered ONLY with rihai.gen.templates_test and the held-out TEST name pools; this
module never imports templates_train and never reads Adaptive Data):

  core      700 items, split evenly over en / hi / hi-Latn, the training-default class mix, Track A
            (closed-book: the note does not state the maximum sentence).
  trackb    200 items whose offences are all Track B sections (held out of training), with the
            maximum sentence stated in the note (open-book). Class mix: the default mix without
            life_death (no Track B section carries life or death, so the sampler cannot make one).
  marathi   200 Marathi items (zero-shot: no Marathi text exists anywhere in training). The
            Marathi templates are drafts: the manifest marks the slice `needs_native_review`.
  dev       300 items (en / hi / hi-Latn) from a different seed, for every development decision.
            The test slices are touched once per final model.
  dev_mr    300 Marathi development items (own seed, same Marathi test templates). Not frozen and
            not in SLICES: built on its own by scripts/build_dev_mr.py.

Item schema (one JSON object per line):
  id, split, slice, lang, style, text, prompt, gold, record, verdict, meta
`prompt` is rihai.gen.prompt.build_prompt(text), `gold` is gold_completion(record, verdict) (a JSON
string), `record` / `verdict` are the structured ground truth (the verdict comes from the default
Section479Engine), `meta` carries template_id, track, category, stated_max, identity, render_key.

Distractors: every slice mixes in true-but-irrelevant facts (next hearing, bail refused, remand
extended, chargesheet, a co-accused, an old case that ended in acquittal or discharge) at the
default rate (rihai.gen.distractors). They are written with the held-out test wording and listed in
`meta["distractors"]`; the gold labels never depend on them.

Everything is deterministic given the seed.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rihai.gen import templates_test
from rihai.gen.distractors import (
    DEFAULT_DISTRACTOR_RATE,
    Distractor,
    sample_distractors,
)
from rihai.gen.names_places import draw_identity, get_pools
from rihai.gen.prompt import build_prompt, gold_completion
from rihai.gen.sampler import Mix, OffencePool, class_of, default_pool, sample_records
from rihai.schema import CaseRecord, Verdict

DEFAULT_SEED = 479
SCHEMA_VERSION = 1

# Row counts of the synthetic parts (plan section 0.2 / P1 exit).
N_CORE = 700
N_TRACKB = 200
N_MARATHI = 200
N_DEV = 300
N_DEV_MR = 300

LANGS = ("en", "hi", "hi-Latn")
STYLES = ("fir", "note", "family")

# Slice names, in the order they are written.
SLICES = ("core", "trackb", "marathi", "dev")

# Offsets added to the build seed so each slice uses its own record stream. dev is far away from
# the test slices on purpose ("a different seed").
SEED_OFFSETS = {"core": 0, "trackb": 1, "marathi": 2, "dev": 1000, "dev_mr": 1002}

# Development slices that are NOT part of the frozen benchmark (not in SLICES, so `freeze` and the
# frozen hashes never change). dev_mr: Marathi items rendered with the same Marathi test templates
# as the `marathi` test slice, but from its own record stream, so Marathi can be measured during
# development without touching the test split. Built by scripts/build_dev_mr.py.
DEV_ONLY_SLICES = ("dev_mr",)

# Which split label each slice carries. `dev` is for development; everything else is test.
SLICE_SPLIT = {
    "core": "test",
    "trackb": "test",
    "marathi": "test",
    "dev": "dev",
    "dev_mr": "dev",
    "counterfactual": "test",
}

CLASSES = ("boundary", "life_death", "other_pending", "insufficient", "normal")

_CORE_MIX = Mix(trackb_share=0.0)
_TRACKB_MIX = Mix(life_death=0.0, trackb_share=1.0, multi_offence_share=0.0)
_TRACKB_OVERSAMPLE = 300


@dataclass(frozen=True)
class SliceSpec:
    name: str
    n: int
    langs: tuple[str, ...]
    mix: Mix
    stated_max: bool


SPECS = {
    "core": SliceSpec("core", N_CORE, LANGS, _CORE_MIX, False),
    "trackb": SliceSpec("trackb", N_TRACKB, LANGS, _TRACKB_MIX, True),
    "marathi": SliceSpec("marathi", N_MARATHI, ("mr",), _CORE_MIX, False),
    "dev": SliceSpec("dev", N_DEV, LANGS, _CORE_MIX, False),
    "dev_mr": SliceSpec("dev_mr", N_DEV_MR, ("mr",), _CORE_MIX, False),
}


def slice_seed(seed: int, name: str) -> int:
    return seed + SEED_OFFSETS[name]


def render_key(seed: int, slice_name: str, index: int) -> str:
    """The seed string of one item's renderer rng (the counterfactual re-uses it for every name)."""
    return f"rihai-bench:{slice_seed(seed, slice_name)}:{slice_name}:render:{index}"


def _identity_key(seed: int, slice_name: str, index: int) -> str:
    return f"rihai-bench:{slice_seed(seed, slice_name)}:{slice_name}:identity:{index}"


def _distractor_key(seed: int, slice_name: str, index: int) -> str:
    return f"rihai-bench:{slice_seed(seed, slice_name)}:{slice_name}:distractor:{index}"


# --------------------------------------------------------------------------- record selection


def _class_quotas(n: int, mix: Mix) -> dict[str, int]:
    """Largest-remainder quotas per class (normal_now and normal_on_date are one class)."""
    shares = {
        "boundary": mix.boundary,
        "life_death": mix.life_death,
        "other_pending": mix.other_pending,
        "insufficient": mix.insufficient,
        "normal": max(mix.normal, 0.0),
    }
    raw = {k: v * n for k, v in shares.items()}
    counts = {k: int(v) for k, v in raw.items()}
    for key in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[
        : n - sum(counts.values())
    ]:
        counts[key] += 1
    return counts


def _trackb_pairs(seed: int) -> list[tuple[CaseRecord, Verdict]]:
    """N_TRACKB records with exact class quotas, each with at least one offence.

    The sampler drops the offence list for a few `insufficient` records (missing_facts includes
    "offences"). A Track B item without a section cannot state a maximum sentence, so those are
    skipped and the quota is filled from an oversampled stream.
    """
    mix = SPECS["trackb"].mix
    pairs = sample_records(_TRACKB_OVERSAMPLE, "test", slice_seed(seed, "trackb"), mix)
    quotas = _class_quotas(N_TRACKB, mix)
    taken: Counter[str] = Counter()
    keep: list[tuple[CaseRecord, Verdict]] = []
    for record, verdict in pairs:
        cls = class_of(record, verdict)
        if not record.offences or taken[cls] >= quotas.get(cls, 0):
            continue
        taken[cls] += 1
        keep.append((record, verdict))
    if len(keep) != N_TRACKB:
        raise RuntimeError(f"trackb: got {len(keep)} of {N_TRACKB} records; raise the oversample")
    return keep


def _pairs_for(name: str, seed: int) -> list[tuple[CaseRecord, Verdict]]:
    if name == "trackb":
        return _trackb_pairs(seed)
    spec = SPECS[name]
    return sample_records(spec.n, "test", slice_seed(seed, name), spec.mix)


# --------------------------------------------------------------------------- rendering


def _assign_lang_style(
    pairs: Sequence[tuple[CaseRecord, Verdict]], langs: tuple[str, ...]
) -> list[tuple[str, str]]:
    """(lang, style) per record. Records are ranked by class and dealt round-robin, so every class
    is spread evenly over the languages (and the styles within a language)."""
    order = sorted(range(len(pairs)), key=lambda i: (class_of(*pairs[i]), i))
    out: list[tuple[str, str]] = [("", "")] * len(pairs)
    for rank, i in enumerate(order):
        out[i] = (langs[rank % len(langs)], STYLES[(rank // len(langs)) % len(STYLES)])
    return out


def make_row(
    *,
    slice_name: str,
    item_id: str,
    record: CaseRecord,
    verdict: Verdict,
    lang: str,
    style: str,
    identity: Any,
    key: str,
    stated_max: bool,
    pool: OffencePool,
    distractors: Sequence[Distractor] = (),
) -> dict[str, Any]:
    """Render one item with the test templates (rng seeded from `key`)."""
    rendered = templates_test.render(
        record,
        identity,
        lang=lang,
        style=style,
        rng=random.Random(key),
        stated_max=stated_max,
        distractors=distractors,
    )
    track = "B" if any(pool.is_trackb(o.code, o.section) for o in record.offences) else "A"
    return {
        "id": item_id,
        "split": SLICE_SPLIT[slice_name],
        "slice": slice_name,
        "lang": lang,
        "style": style,
        "text": rendered.text,
        "prompt": build_prompt(rendered.text),
        "gold": gold_completion(record, verdict),
        "record": record.model_dump(mode="json"),
        "verdict": verdict.model_dump(mode="json"),
        "meta": {
            "template_id": rendered.template_id,
            "parts_used": list(rendered.parts_used),
            "track": track,
            "category": class_of(record, verdict),
            "stated_max": stated_max,
            "identity": identity.as_dict(),
            "distractors": [d.as_dict() for d in distractors],
            "render_key": key,
        },
    }


def build_slice(
    name: str,
    seed: int = DEFAULT_SEED,
    pool: OffencePool | None = None,
    distractor_rate: float = DEFAULT_DISTRACTOR_RATE,
):
    """The rows of one slice (list of dicts), deterministic given `seed`.

    `distractor_rate` is the share of items with at least one distractor sentence (0 = none).
    """
    if name not in SPECS:
        raise ValueError(f"unknown slice {name!r}: use one of {sorted(SPECS)}")
    pool = pool or default_pool()
    spec = SPECS[name]
    pairs = _pairs_for(name, seed)
    langs_styles = _assign_lang_style(pairs, spec.langs)
    pools = get_pools("test")
    rows = []
    for i, ((record, verdict), (lang, style)) in enumerate(zip(pairs, langs_styles, strict=True)):
        identity = draw_identity(random.Random(_identity_key(seed, name, i)), pools, lang)
        distractors = sample_distractors(
            record,
            random.Random(_distractor_key(seed, name, i)),
            pools,
            pool,
            rate=distractor_rate,
            identity=identity,
        )
        rows.append(
            make_row(
                slice_name=name,
                item_id=f"{name}-{i:04d}",
                record=record,
                verdict=verdict,
                lang=lang,
                style=style,
                identity=identity,
                key=render_key(seed, name, i),
                stated_max=spec.stated_max,
                pool=pool,
                distractors=distractors,
            )
        )
    return rows


def build_all(
    seed: int = DEFAULT_SEED,
    pool: OffencePool | None = None,
    distractor_rate: float = DEFAULT_DISTRACTOR_RATE,
) -> dict[str, list]:
    """core, trackb, marathi and dev rows. (The counterfactual slice is built from `core` by
    rihai.bench.counterfactual.)"""
    return {name: build_slice(name, seed, pool, distractor_rate) for name in SLICES}


def mix_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Counts by class, status, lang, style and track."""
    return {
        "class": dict(Counter(r["meta"]["category"] for r in rows)),
        "status": dict(Counter(r["verdict"]["status"] for r in rows)),
        "lang": dict(Counter(r["lang"] for r in rows)),
        "style": dict(Counter(r["style"] for r in rows)),
        "track": dict(Counter(r["meta"]["track"] for r in rows)),
    }
