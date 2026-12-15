"""RihaiBench-479 build: sizes, slice mixes, determinism, Track B rules, no train leakage."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from rihai.bench import build as bb
from rihai.gen import names_places, templates_test, templates_train
from rihai.gen.prompt import build_prompt, gold_completion
from rihai.gen.render_core import max_clause
from rihai.gen.sampler import Mix, default_pool
from rihai.rules.bnss479 import Section479Engine
from rihai.schema import CaseRecord, Verdict
from rihai.verify.dedup import words

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "rihai" / "bench"
ITEM_KEYS = {"id", "split", "slice", "lang", "style", "text", "prompt", "gold", "record", "verdict"}
TEST_SLICES = ("core", "trackb", "marathi")


@pytest.fixture(scope="module")
def slices():
    return bb.build_all(479)


def _counts(rows, key):
    out: dict[str, int] = {}
    for r in rows:
        out[key(r)] = out.get(key(r), 0) + 1
    return out


def _canon(record) -> str:
    return json.dumps(record, sort_keys=True)


def test_sizes(slices):
    assert {k: len(v) for k, v in slices.items()} == {
        "core": 700,
        "trackb": 200,
        "marathi": 200,
        "dev": 300,
    }
    ids = [r["id"] for rows in slices.values() for r in rows]
    assert len(ids) == len(set(ids))


def test_item_schema_and_gold(slices):
    engine = Section479Engine()
    for rows in slices.values():
        for r in rows[::7]:
            assert ITEM_KEYS <= set(r)
            record = CaseRecord.model_validate(r["record"])
            verdict = Verdict.model_validate(r["verdict"])
            assert engine.evaluate(record) == verdict
            assert r["gold"] == gold_completion(record, verdict)
            assert r["prompt"] == build_prompt(r["text"])
            assert json.loads(r["gold"])["status"] == verdict.status.value
            assert r["split"] == bb.SLICE_SPLIT[r["slice"]]


def test_core_language_split_and_mix(slices):
    core = slices["core"]
    langs = _counts(core, lambda r: r["lang"])
    assert set(langs) == {"en", "hi", "hi-Latn"}
    assert max(langs.values()) - min(langs.values()) <= 1
    # same class mix as the training defaults, exactly (largest remainder)
    mix = Mix()
    assert _counts(core, lambda r: r["meta"]["category"]) == {
        "boundary": round(700 * mix.boundary),
        "life_death": round(700 * mix.life_death),
        "other_pending": round(700 * mix.other_pending),
        "insufficient": round(700 * mix.insufficient),
        "normal": round(700 * mix.normal),
    }
    # every class is spread over the three languages
    for cls in ("boundary", "life_death", "other_pending", "insufficient", "normal"):
        per_lang = [r["lang"] for r in core if r["meta"]["category"] == cls]
        counts = [per_lang.count(lang) for lang in ("en", "hi", "hi-Latn")]
        assert max(counts) - min(counts) <= 1


def test_core_is_closed_book_track_a(slices):
    pool = default_pool()
    for name in ("core", "marathi", "dev"):
        for r in slices[name]:
            assert r["meta"]["track"] == "A"
            assert r["meta"]["stated_max"] is False
            assert not any(pool.is_trackb(o["code"], o["section"]) for o in r["record"]["offences"])


def test_marathi_slice(slices):
    marathi = slices["marathi"]
    assert {r["lang"] for r in marathi} == {"mr"}
    assert all(re.search(r"[ऀ-ॿ]", r["text"]) for r in marathi)
    assert all(r["meta"]["template_id"].startswith("T-mr-") for r in marathi)


def test_dev_slice_uses_other_seed(slices):
    dev = slices["dev"]
    assert {r["lang"] for r in dev} == {"en", "hi", "hi-Latn"}
    assert bb.slice_seed(479, "dev") != bb.slice_seed(479, "core")
    test_records = {_canon(r["record"]) for n in TEST_SLICES for r in slices[n]}
    assert not any(_canon(r["record"]) in test_records for r in dev)
    test_texts = {r["text"] for n in TEST_SLICES for r in slices[n]}
    assert not any(r["text"] in test_texts for r in dev)


def test_trackb_items_use_only_trackb_sections_and_state_the_max(slices):
    pool = default_pool()
    trackb = slices["trackb"]
    assert len(trackb) == 200
    for r in trackb:
        offences = r["record"]["offences"]
        assert offences, r["id"]
        assert all(pool.is_trackb(o["code"], o["section"]) for o in offences), r["id"]
        assert r["meta"]["track"] == "B"
        assert r["meta"]["stated_max"] is True
        record = CaseRecord.model_validate(r["record"])
        clause = max_clause(r["lang"], list(record.offences))
        assert clause
        assert clause in r["text"], r["id"]
    classes = _counts(trackb, lambda r: r["meta"]["category"])
    assert classes == {"boundary": 40, "other_pending": 30, "insufficient": 20, "normal": 110}


def test_determinism():
    a = bb.build_slice("dev", 479)
    assert a == bb.build_slice("dev", 479)
    assert bb.build_slice("dev", 480) != a
    assert bb.build_slice("trackb", 479) == bb.build_slice("trackb", 479)


def test_unknown_slice_rejected():
    with pytest.raises(ValueError):
        bb.build_slice("nope")


# ----------------------------------------------------------------- no leakage from training


def _pool_words(pools, *, deva: bool) -> set[str]:
    out: set[str] = set()
    for f in pools.first_names:
        out.update(words(f.deva if deva else f.roman))
    for s in pools.surnames:
        out.update(words(s.deva if deva else s.roman))
    for d in pools.districts:
        out.update(words(d.deva if deva else d.roman))
    return out


def test_no_train_name_or_district_in_bench(slices):
    train = names_places.get_pools("train")
    test = names_places.get_pools("test")
    banned = (_pool_words(train, deva=False) | _pool_words(train, deva=True)) - (
        _pool_words(test, deva=False) | _pool_words(test, deva=True)
    )
    # a train district can equal an ordinary template word (Gaya / "gaya" = went): not a leak
    for template in templates_test.TEMPLATES:
        for _key, text in template.parts:
            for variant in text.values() if isinstance(text, dict) else [text]:
                banned -= set(words(variant))
    assert len(banned) > 50
    for rows in slices.values():
        for r in rows:
            leaked = banned & set(words(r["text"]))
            assert not leaked, (r["id"], leaked)


def test_only_test_templates_used(slices):
    test_ids = {t.id for t in templates_test.TEMPLATES}
    train_ids = {t.id for t in templates_train.TEMPLATES}
    assert not test_ids & train_ids
    for rows in slices.values():
        assert {r["meta"]["template_id"] for r in rows} <= test_ids


def _literal_chunks(template, min_words: int = 6) -> list[str]:
    chunks = []
    for _key, text in template.parts:
        variants = text.values() if isinstance(text, dict) else [text]
        for variant in variants:
            for piece in re.split(r"\{[^}]*\}", variant):
                if len(words(piece)) >= min_words:
                    chunks.append(" ".join(words(piece)))
    return chunks


def test_no_train_template_text_in_bench(slices):
    chunks = {
        c for t in templates_train.TEMPLATES if t.lang != "hi-Latn" for c in _literal_chunks(t)
    }
    assert len(chunks) > 20
    for rows in slices.values():
        for r in rows:
            if r["lang"] == "hi-Latn":
                continue
            text = " ".join(words(r["text"]))
            hit = [c for c in chunks if c in text]
            assert not hit, (r["id"], hit)


def test_bench_code_never_imports_train_renderer_or_adaption():
    banned = ("templates_train", "adaption")
    for path in BENCH.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(a.name for a in node.names)]
            for name in names:
                assert not any(b in name for b in banned), (path.name, name)


# ----------------------------------------------------------------- distractor facts


def test_every_slice_has_distractors_at_the_default_rate(slices):
    from rihai.gen.distractors import check_consistency, distractors_from_meta

    pool = default_pool()
    for name, rows in slices.items():
        share = sum(bool(r["meta"]["distractors"]) for r in rows) / len(rows)
        assert 0.38 < share < 0.62, (name, share)
        for r in rows:
            ds = distractors_from_meta(r["meta"]["distractors"])
            record = CaseRecord.model_validate(r["record"])
            assert check_consistency(record, ds) == [], r["id"]
            assert all(
                not pool.is_trackb(c, s) for d in ds for c, s in d.sections
            ), r["id"]


def test_distractors_leave_the_bench_gold_untouched(slices):
    engine = Section479Engine()
    for rows in slices.values():
        for r in rows:
            record = CaseRecord.model_validate(r["record"])
            assert engine.evaluate(record) == Verdict.model_validate(r["verdict"])
            assert r["gold"] == gold_completion(record, Verdict.model_validate(r["verdict"]))


def test_marathi_distractors_are_written_in_marathi(slices):
    rows = [r for r in slices["marathi"] if r["meta"]["distractors"]]
    assert len(rows) > 60
    for r in rows:
        assert not re.search(r"[A-Za-z]{4,}", re.sub(r"\b(?:BNS|IPC|FIR)\b", "", r["text"]))


def test_dev_mr_slice_is_marathi_dev_and_not_frozen(slices):
    rows = bb.build_slice("dev_mr", 479)
    assert len(rows) == bb.N_DEV_MR
    assert {r["lang"] for r in rows} == {"mr"}
    assert {r["split"] for r in rows} == {"dev"}
    assert "dev_mr" not in bb.SLICES and "dev_mr" in bb.DEV_ONLY_SLICES
    assert rows == bb.build_slice("dev_mr", 479)  # deterministic
    test_texts = {r["text"] for r in slices["marathi"]}
    assert not test_texts & {r["text"] for r in rows}
    dev_mr_records = {_canon(r["record"]) for r in rows}
    other = {_canon(r["record"]) for n in (*TEST_SLICES, "dev") for r in slices[n]}
    assert not dev_mr_records & other
