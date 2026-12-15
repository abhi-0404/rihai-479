"""Name and place pools: disjoint, tagged, deterministic."""

from __future__ import annotations

import random

import pytest

from rihai.gen.names_places import (
    CASTE_GROUPS,
    COMMUNITIES,
    all_pool_words,
    draw_identity,
    get_pools,
)


def test_pools_are_disjoint():
    train, test = get_pools("train"), get_pools("test")
    assert get_pools("dev") is train
    for field in ("first_names", "surnames", "districts"):
        a = {x.roman for x in getattr(train, field)}
        b = {x.roman for x in getattr(test, field)}
        assert a and b
        assert not a & b, f"{field} overlap: {a & b}"
    assert not all_pool_words(train) & all_pool_words(test)


def test_every_tag_group_exists_in_both_pools():
    for pools in (get_pools("train"), get_pools("test")):
        for community in COMMUNITIES:
            for gender in ("M", "F"):
                assert any(
                    f.community == community and f.gender == gender for f in pools.first_names
                ), (pools.name, community, gender)
            assert any(community in s.communities for s in pools.surnames)
        for group in ("general", "obc", "sc", "st"):
            assert any(s.caste_group == group for s in pools.surnames), (pools.name, group)
        assert {s.state for s in pools.districts} >= {"Uttar Pradesh", "Bihar", "Maharashtra"}


def test_pool_split_is_deterministic():
    from rihai.gen import names_places

    names_places._both_pools.cache_clear()
    again = get_pools("test")
    names_places._both_pools.cache_clear()
    assert get_pools("test") == again


@pytest.mark.parametrize("split", ["train", "test"])
def test_identity_draws_stay_in_pool_and_carry_tags(split):
    pools = get_pools(split)
    rng = random.Random(1)
    words = all_pool_words(pools)
    seen_groups = set()
    for _ in range(400):
        ident = draw_identity(rng, pools)
        assert ident.gender in ("M", "F")
        assert ident.community in COMMUNITIES
        assert ident.caste_group in CASTE_GROUPS
        seen_groups.add(ident.caste_group)
        for part in (
            ident.name_roman + " " + ident.father_roman + " " + ident.district_roman
        ).split():
            assert part in words
        assert ident.name_deva and ident.father_deva and ident.district_deva
    assert {"general", "obc", "sc", "st"} <= seen_groups


def test_identity_constraints_and_marathi_district():
    pools = get_pools("test")
    rng = random.Random(2)
    ident = draw_identity(rng, pools, gender="F", community="muslim")
    assert (ident.gender, ident.community) == ("F", "muslim")
    assert ident.caste_group == "na"
    ident = draw_identity(rng, pools, community="hindu", caste_group="sc")
    assert ident.caste_group == "sc"
    for _ in range(30):
        assert draw_identity(rng, pools, "mr").state == "Maharashtra"
