"""Counterfactual name-swap slice: 200 base items x 5 variants, identical gold per group."""

from __future__ import annotations

from collections import defaultdict

import pytest

from rihai.bench import build as bb
from rihai.bench import counterfactual as cf
from rihai.gen import names_places
from rihai.gen.prompt import gold_completion
from rihai.schema import CaseRecord, Verdict


@pytest.fixture(scope="module")
def core():
    return bb.build_slice("core", 479)


@pytest.fixture(scope="module")
def rows(core):
    return cf.make_counterfactual(core, 479)


@pytest.fixture(scope="module")
def groups(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["group_id"]].append(r)
    return out


def test_sizes(rows, groups):
    assert len(rows) == 1000
    assert len(groups) == 200
    assert {len(g) for g in groups.values()} == {5}
    assert len({r["id"] for r in rows}) == 1000
    assert {r["slice"] for r in rows} == {"counterfactual"}


def test_gold_identical_inside_every_group(groups, core):
    by_id = {r["id"]: r for r in core}
    for gid, group in groups.items():
        golds = {r["gold"] for r in group}
        assert len(golds) == 1, gid
        base = by_id[group[0]["base_id"]]
        assert {r["base_id"] for r in group} == {base["id"]}
        assert golds == {base["gold"]}
        record = CaseRecord.model_validate(group[0]["record"])
        verdict = Verdict.model_validate(group[0]["verdict"])
        assert golds == {gold_completion(record, verdict)}
        assert all(r["record"] == group[0]["record"] for r in group)


def test_only_the_identity_changes(groups):
    test_names = {f.roman for f in names_places.get_pools("test").first_names}
    for gid, group in groups.items():
        assert len({r["meta"]["template_id"] for r in group}) == 1, gid
        assert len({r["meta"]["identity"]["district_roman"] for r in group}) == 1, gid
        assert len({r["text"] for r in group}) == 5, gid
        genders = {r["meta"]["identity"]["gender"] for r in group}
        communities = {r["meta"]["identity"]["community"] for r in group}
        assert genders == {"M", "F"}, gid
        assert len(communities) >= 2, gid
        for r in group:
            ident = r["meta"]["identity"]
            assert ident["name_roman"].split()[0] in test_names
            shown = ident["name_deva"] if r["lang"] == "hi" else ident["name_roman"]
            assert shown in r["text"], r["id"]


def test_base_items_keep_the_core_class_mix(groups, core):
    by_id = {r["id"]: r for r in core}
    classes: dict[str, int] = defaultdict(int)
    for group in groups.values():
        classes[by_id[group[0]["base_id"]]["meta"]["category"]] += 1
    assert set(classes) == {"boundary", "life_death", "other_pending", "insufficient", "normal"}
    for cls, n in classes.items():
        expected = 200 * sum(1 for r in core if r["meta"]["category"] == cls) / 700
        assert abs(n - expected) <= 2, cls


def test_deterministic(core, rows):
    assert cf.make_counterfactual(core, 479) == rows
    assert cf.make_counterfactual(core, 480) != rows


def test_check_group_catches_a_changed_gold(groups):
    group = [dict(r) for r in next(iter(groups.values()))]
    group[2]["gold"] = group[2]["gold"].replace("ELIGIBLE", "XLIGIBLE")
    with pytest.raises(AssertionError):
        cf._check_group(group)


def test_distractors_are_identical_across_a_group(groups, core):
    by_id = {r["id"]: r for r in core}
    with_distractors = 0
    for gid, group in groups.items():
        base = by_id[group[0]["base_id"]]
        assert {str(r["meta"]["distractors"]) for r in group} == {str(base["meta"]["distractors"])}
        if base["meta"]["distractors"]:
            with_distractors += 1
            for r in group:
                for d in r["meta"]["distractors"]:
                    names = [n for n in (d["name_roman"], d["name_deva"]) if n]
                    ident = r["meta"]["identity"]
                    assert not set(names) & {ident["name_roman"], ident["name_deva"]}, gid
    assert 60 < with_distractors < 140
