"""Renderers: every present fact appears, nothing is invented, templates stay separated."""

from __future__ import annotations

import ast
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rihai.gen import templates_test, templates_train
from rihai.gen.names_places import draw_identity, get_pools
from rihai.gen.noise import all_date_variants
from rihai.gen.prompt import INSTRUCTION, build_prompt, gold_completion, gold_output
from rihai.gen.render_core import max_clause, render_template, validate_templates
from rihai.gen.sampler import sample_records
from rihai.rules.bnss479 import Section479Engine
from rihai.schema import CaseRecord, Code, ModelOutput, Offence

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "rihai" / "gen"
STYLES = ("fir", "note", "family")


def _all_rows(pool, split, renderer, langs, n=900, seed=21, stated=False):
    pairs = sample_records(n, split, seed, pool=pool)
    pools = get_pools(split)
    out = []
    for i, (record, verdict) in enumerate(pairs):
        rng = random.Random(f"t:{seed}:{i}")
        lang = langs[i % len(langs)]
        style = STYLES[(i // len(langs)) % 3]
        identity = draw_identity(rng, pools, lang)
        stated_max = stated and bool(record.offences) and rng.random() < 0.5
        rendered = renderer.render(
            record, identity, lang=lang, style=style, rng=rng, stated_max=stated_max
        )
        out.append((record, verdict, rendered))
    return out


def _strip_known(text: str, record: CaseRecord, extras: tuple[str, ...]) -> str:
    for extra in extras:
        text = text.replace(extra, " ")
    for d in (record.custody_start, record.fir_date, record.reference_date):
        if d is not None:
            for variant in all_date_variants(d):
                text = text.replace(variant, " ")
    for o in sorted(record.offences, key=lambda o: -len(o.section)):
        text = text.replace(o.section, " ")
    return text


def _check(record, rendered):
    """Every present fact is written, no digit is left over once known facts are removed."""
    text = rendered.text
    assert "{" not in text and "}" not in text
    for o in record.offences:
        assert o.section in text
        assert o.code.value in text
    for d in (record.custody_start, record.fir_date, record.reference_date):
        if d is not None:
            assert any(v in text for v in all_date_variants(d)), (d, text)
    leftover = _strip_known(text, record, rendered.extras)
    assert not re.search(r"\d", leftover), f"extra number in: {text!r} -> {leftover!r}"
    facts = {
        "fir": record.fir_date,
        "custody": record.custody_start,
        "offences": record.offences or None,
        "first": record.first_time_offender,
        "pending": record.other_pending_cases,
    }
    expected = ["id", "ref", *[k for k, v in facts.items() if v is not None]]
    assert sorted(rendered.parts_used) == sorted(expected)


def test_train_templates_cover_three_languages_and_styles():
    validate_templates(templates_train.TEMPLATES)
    for lang in templates_train.LANGS:
        mine = [t for t in templates_train.TEMPLATES if t.lang == lang]
        assert len(mine) >= 8
        assert {t.style for t in mine} == set(STYLES)
    assert {t.lang for t in templates_train.TEMPLATES} == {"en", "hi", "hi-Latn"}


def test_test_templates_include_marathi_and_all_styles():
    validate_templates(templates_test.TEMPLATES)
    assert {t.lang for t in templates_test.TEMPLATES} == {"en", "hi", "hi-Latn", "mr"}
    for lang in templates_test.LANGS:
        styles = {t.style for t in templates_test.TEMPLATES if t.lang == lang}
        assert styles == set(STYLES)


def test_no_shared_wording_between_train_and_test_templates():
    def pieces(templates):
        out = set()
        for t in templates:
            for _, text in t.parts:
                out.update(text.values() if isinstance(text, dict) else [text])
        return out

    shared = pieces(templates_train.TEMPLATES) & pieces(templates_test.TEMPLATES)
    assert not shared, shared
    train_ids = {t.id for t in templates_train.TEMPLATES}
    assert not train_ids & {t.id for t in templates_test.TEMPLATES}


def test_train_render_every_fact_present_and_nothing_extra(gen_pool):
    rows = _all_rows(gen_pool, "train", templates_train, ("en", "hi", "hi-Latn"), stated=True)
    assert any(r.extras for _, _, r in rows)
    for record, _, rendered in rows:
        _check(record, rendered)


def test_test_render_every_fact_present_and_nothing_extra(gen_pool):
    rows = _all_rows(gen_pool, "test", templates_test, ("en", "hi", "hi-Latn", "mr"), stated=True)
    for record, _, rendered in rows:
        _check(record, rendered)


def test_every_template_renders_a_full_record():
    record = CaseRecord(
        offences=[
            Offence(code=Code.BNS, section="303(2)", max_years=3, life_or_death=False),
            Offence(code=Code.BNS, section="317(2)", max_years=3, life_or_death=False),
        ],
        custody_start="2024-03-14",
        reference_date="2026-12-10",
        first_time_offender=True,
        other_pending_cases=False,
        fir_date="2024-03-10",
    )
    for module, split in ((templates_train, "train"), (templates_test, "test")):
        for template in module.TEMPLATES:
            rng = random.Random(1)
            identity = draw_identity(rng, get_pools(split), template.lang)
            for stated in (False, True):
                rendered = render_template(template, record, identity, rng, stated_max=stated)
                _check(record, rendered)


def test_boolean_facts_change_the_text():
    base = {
        "offences": [Offence(code=Code.BNS, section="303(2)", max_years=3, life_or_death=False)],
        "custody_start": "2024-03-14",
        "reference_date": "2026-12-10",
    }
    for module, split in ((templates_train, "train"), (templates_test, "test")):
        for lang in module.LANGS:
            for style in STYLES:
                outs = {}
                for first in (True, False):
                    for pending in (True, False):
                        rec = CaseRecord(
                            **base, first_time_offender=first, other_pending_cases=pending
                        )
                        ident = draw_identity(random.Random(4), get_pools(split), lang)
                        outs[(first, pending)] = module.render(
                            rec, ident, lang=lang, style=style, rng=random.Random(9)
                        ).text
                assert len(set(outs.values())) == 4, (module.__name__, lang, style)


def test_missing_facts_are_simply_not_mentioned(gen_pool):
    pairs = sample_records(800, "train", 31, pool=gen_pool)
    checked = 0
    for i, (record, _) in enumerate(pairs):
        if record.custody_start is None or record.first_time_offender is None:
            rng = random.Random(i)
            ident = draw_identity(rng, get_pools("train"), "en")
            rendered = templates_train.render(record, ident, lang="en", style="note", rng=rng)
            if record.custody_start is None:
                assert "custody" not in rendered.parts_used
            if record.first_time_offender is None:
                assert "first" not in rendered.parts_used
            _check(record, rendered)
            checked += 1
    assert checked > 50


def test_completion_validates_and_equals_engine(gen_pool):
    engine = Section479Engine()
    for record, verdict in sample_records(800, "train", 41, pool=gen_pool):
        completion = gold_completion(record, verdict)
        out = ModelOutput.model_validate_json(completion)
        assert out == gold_output(record, verdict)
        fresh = engine.evaluate(record)
        assert out.status == fresh.status
        assert out.eligible_from == fresh.eligible_from
        assert out.missing_facts == fresh.missing_facts  # from the verdict, not from the narrative
        assert out.offences == record.offences
        assert out.reference_date == record.reference_date
        assert out.to_record().custody_start == record.custody_start


def test_completion_field_order_follows_the_contract():
    rec = CaseRecord(
        offences=[Offence(code=Code.BNS, section="303(2)", max_years=3.0, life_or_death=False)],
        custody_start="2024-03-14",
        reference_date="2026-12-10",
        first_time_offender=True,
        other_pending_cases=False,
    )
    text = gold_completion(rec, Section479Engine().evaluate(rec))
    assert text.startswith('{"offences":[{"code":"BNS","section":"303(2)","max_years":3,')
    keys = re.findall(r'"(\w+)":', text.split("]", 1)[1])
    assert keys == [
        "custody_start",
        "reference_date",
        "first_time_offender",
        "other_pending_cases",
        "missing_facts",
        "status",
        "eligible_from",
    ]


def test_prompt_wraps_text_with_the_fixed_instruction():
    prompt = build_prompt("some note")
    assert prompt.startswith(INSTRUCTION) and "some note" in prompt


def test_max_clause_states_only_known_sections():
    offs = [
        Offence(code=Code.BNS, section="64(1)", max_years=0, life_or_death=True),
        Offence(code=Code.BNS, section="303(2)", max_years=2.5, life_or_death=False),
    ]
    for lang in ("en", "hi", "hi-Latn", "mr"):
        clause = max_clause(lang, offs)
        assert "64(1)" in clause and "303(2)" in clause and "2.5" in clause


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


@pytest.mark.parametrize(
    "name",
    ["templates_train", "render_core", "sampler", "names_places", "noise", "prompt", "pool_loader"],
)
def test_training_side_modules_never_import_test_templates(name):
    assert not any("templates_test" in i for i in _imports(GEN / f"{name}.py"))


def test_test_templates_do_not_import_train_templates():
    assert not any("templates_train" in i for i in _imports(GEN / "templates_test.py"))


def test_train_export_never_loads_test_templates_at_runtime():
    code = (
        "import sys\n"
        "import rihai.gen.templates_train\n"
        "from rihai.gen.export import make_rows\n"
        "rows = make_rows(12, 'train', 1)\n"
        "assert len(rows) == 12\n"
        "assert 'rihai.gen.templates_test' not in sys.modules, 'test templates were loaded'\n"
        "make_rows(3, 'test', 1)\n"
        "assert 'rihai.gen.templates_test' in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


def test_no_long_dashes_in_generator_sources():
    paths = [
        *GEN.glob("*.py"),
        ROOT / "rihai" / "cli.py",
        *Path(__file__).parent.glob("test_gen_*.py"),
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, path
