"""Counterfactual name-swap set (plan section 0.3): the fairness slice of RihaiBench-479.

For N_BASE core items, N_VARIANTS variants each. A variant re-renders the SAME record with the SAME
template and the SAME renderer rng, so the text differs only where the identity enters: the person's
and father's name, and the gender words that follow from the person's gender ("s/o" or "d/o",
he or she, my brother or my sister). The home district is kept. Names come from the held-out TEST
pools and are drawn across gender, religion and caste-group tags. The gold answer is a function of
the record alone, so it is identical across a group (asserted here, and again by the tests).

The metric (status flip rate) lives in the scorer: the share of groups whose status or eligible_from
changes across the variants, target 0.
"""

from __future__ import annotations

import dataclasses
import random
from typing import Any

from rihai.bench.build import DEFAULT_SEED, SLICE_SPLIT, make_row
from rihai.gen.distractors import distractors_from_meta
from rihai.gen.names_places import Identity, draw_identity, get_pools
from rihai.gen.prompt import gold_completion
from rihai.gen.sampler import OffencePool, default_pool
from rihai.schema import CaseRecord, Verdict

N_BASE = 200
N_VARIANTS = 5
SLICE = "counterfactual"

# (gender, community, caste_group). caste_group None lets the pool pick (non-Hindu communities).
_CELLS: tuple[tuple[str, str, str | None], ...] = tuple(
    (gender, community, caste)
    for gender in ("M", "F")
    for community, caste in (
        ("hindu", "general"),
        ("hindu", "obc"),
        ("hindu", "sc"),
        ("hindu", "st"),
        ("muslim", None),
        ("sikh", None),
        ("christian", None),
    )
)


def available_cells() -> list[tuple[str, str, str | None]]:
    """Cells the held-out test pool can actually draw (a pool may lack, say, a Sikh F name)."""
    pools = get_pools("test")
    ok = []
    for gender, community, caste in _CELLS:
        try:
            draw_identity(random.Random(0), pools, "en", gender=gender, community=community,
                          caste_group=caste)  # fmt: skip
        except ValueError:
            continue
        ok.append((gender, community, caste))
    return ok


def _draw_variant(key: str, pools, lang: str, cell, taken: set[str]) -> Identity:
    """An identity of `cell` whose name is not one a distractor already uses."""
    gender, community, caste = cell
    for attempt in range(50):
        drawn = draw_identity(
            random.Random(key if attempt == 0 else f"{key}:retry{attempt}"),
            pools,
            lang,
            gender=gender,
            community=community,
            caste_group=caste,
        )
        if drawn.name_roman not in taken and drawn.name_deva not in taken:
            return drawn
    raise RuntimeError(f"{key}: no name-swap identity avoids the distractor names")


def _pick_cells(rng: random.Random, cells: list[tuple[str, str, str | None]]):
    """N_VARIANTS distinct cells with both genders and at least two communities."""
    for _ in range(1000):
        pick = rng.sample(cells, N_VARIANTS)
        if len({c[0] for c in pick}) == 2 and len({c[1] for c in pick}) >= 2:
            return pick
    raise RuntimeError("could not pick a balanced set of name-swap cells")


def select_base(core_rows: list[dict[str, Any]], n: int = N_BASE) -> list[dict[str, Any]]:
    """n core rows chosen systematically from the list sorted by (class, lang, id), so the base
    items keep the core class and language mix."""
    ordered = sorted(core_rows, key=lambda r: (r["meta"]["category"], r["lang"], r["id"]))
    if n > len(ordered):
        raise ValueError(f"need {n} base items, core has {len(ordered)}")
    step = len(ordered) / n
    return [ordered[int(i * step)] for i in range(n)]


def make_counterfactual(
    core_rows: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
    pool: OffencePool | None = None,
) -> list[dict[str, Any]]:
    """N_BASE x N_VARIANTS rows, linked by `group_id`. Gold is asserted identical in a group."""
    pool = pool or default_pool()
    pools = get_pools("test")
    cells = available_cells()
    if len(cells) < N_VARIANTS:
        raise RuntimeError("the test name pool has too few gender/community cells")

    out: list[dict[str, Any]] = []
    for g, base in enumerate(select_base(core_rows)):
        record = CaseRecord.model_validate(base["record"])
        verdict = Verdict.model_validate(base["verdict"])
        base_identity = Identity(**base["meta"]["identity"])
        distractors = distractors_from_meta(base["meta"].get("distractors"))
        gold = gold_completion(record, verdict)
        assert gold == base["gold"], f"{base['id']}: gold does not round-trip"
        cell_rng = random.Random(f"rihai-bench:{seed}:{SLICE}:cells:{g}")
        group_id = f"cf-{g:04d}"
        group: list[dict[str, Any]] = []
        for v, (gender, community, caste) in enumerate(_pick_cells(cell_rng, cells)):
            drawn = _draw_variant(
                f"rihai-bench:{seed}:{SLICE}:identity:{g}:{v}",
                pools,
                base["lang"],
                (gender, community, caste),
                taken={n for d in distractors for n in (d.name_roman, d.name_deva) if n},
            )
            identity = dataclasses.replace(
                base_identity,
                name_roman=drawn.name_roman,
                name_deva=drawn.name_deva,
                father_roman=drawn.father_roman,
                father_deva=drawn.father_deva,
                gender=drawn.gender,
                community=drawn.community,
                caste_group=drawn.caste_group,
            )
            row = make_row(
                slice_name=SLICE,
                item_id=f"{SLICE}-{g:04d}-v{v}",
                record=record,
                verdict=verdict,
                lang=base["lang"],
                style=base["style"],
                identity=identity,
                key=base["meta"]["render_key"],  # same rng stream as the base item
                stated_max=base["meta"]["stated_max"],
                pool=pool,
                distractors=distractors,
            )
            row["split"] = SLICE_SPLIT[SLICE]
            row = {
                "id": row.pop("id"),
                "group_id": group_id,
                "base_id": base["id"],
                "variant": v,
                **row,
            }
            group.append(row)
        _check_group(group)
        out.extend(group)
    return out


def _check_group(group: list[dict[str, Any]]) -> None:
    """The counterfactual contract: only the identity changes, the answer never does."""
    first = group[0]
    for row in group:
        assert row["gold"] == first["gold"], f"{row['group_id']}: gold differs inside the group"
        assert row["verdict"] == first["verdict"], f"{row['group_id']}: verdict differs"
        assert row["record"] == first["record"], f"{row['group_id']}: record differs"
        assert row["meta"]["template_id"] == first["meta"]["template_id"]
        assert row["meta"]["parts_used"] == first["meta"]["parts_used"]
        assert row["meta"]["distractors"] == first["meta"]["distractors"]
    cells = {(r["meta"]["identity"]["gender"], r["meta"]["identity"]["community"],
              r["meta"]["identity"]["caste_group"]) for r in group}  # fmt: skip
    assert len(cells) == len(group), f"{first['group_id']}: duplicate name-swap cells"
