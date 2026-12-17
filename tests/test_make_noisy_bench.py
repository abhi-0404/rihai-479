"""Tests for scripts/make_noisy_bench.py: deterministic, digits and protected words untouched."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "make_noisy_bench", ROOT / "scripts/make_noisy_bench.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

NOTES = [
    "As of 09-01-2027, the records of Prayagraj police show the following. Accused person Pankaj "
    "Tripathi, whose father is Sunil Tripathi. The accused faces charges under the BNS, sections "
    "85 and 106(1). He has been held since 8th May 2025. The accused has no earlier conviction "
    "on record. No different case against the accused is pending.",
    "[23-11-2026] legal aid desk\nClient: Samuel D'Souza / Jhansi\nProvisions: sections 310(3) and "
    "104 (BNS)\nFIR: February 17, 2025\nConvicted earlier? No\nSecond case pending? No",
    "अपराध विवरण पत्रक\nआरोपी: ओमप्रकाश जाटव (पुत्र कल्लू जाटव)\nरिपोर्ट की तिथि: १७-०१-२०२७\n"
    "हिरासत में लिया गया: 19 जनवरी 2024\nपूर्व सजा: है\nअन्य विचाराधीन मामले: नहीं हैं",
    "Aaropi ko 12 march 2025 ko giraftaar kiya gaya. Dhara 303(2) BNS lagi hai. Uske khilaf "
    "koi purana mamla nahi hai aur koi dusra case pending nahi hai. Aaj ki tarikh 01-02-2027 hai.",
]


def _row(i: int, text: str) -> dict:
    gold = {"offences": [{"code": "BNS", "section": "85"}]}
    return {"id": f"x-{i}", "text": text, "prompt": f"Case note:\n{text}\n\nJSON:",
            "gold": json.dumps(gold), "meta": {}}


def test_deterministic():
    for i, t in enumerate(NOTES):
        a, sa = mod.make_noisy(t, f"x-{i}")
        b, sb = mod.make_noisy(t, f"x-{i}")
        assert a == b and sa == sb


def test_digits_and_protected_words_preserved():
    changed_any = False
    for i, t in enumerate(NOTES * 25):
        nid = f"n-{i}"
        noisy, _ = mod.make_noisy(t, nid)
        changed_any |= noisy != t
        assert re.findall(r"\d+", noisy) == re.findall(r"\d+", t)
        assert [c for c in noisy.split() if re.search(r"\d", c)] == [
            c for c in t.split() if re.search(r"\d", c)
        ]
        assert re.findall(r"BNS|IPC", noisy) == re.findall(r"BNS|IPC", t)
        assert mod.check_preserved(t, noisy, [{"section": "85"}] if "85" in t else []) is None
    assert changed_any


def test_changed_rate_in_band_on_long_text():
    text = " ".join(["The accused person was arrested near the market yesterday"] * 40)
    _, stats = mod.make_noisy(text, "long-1")
    assert 0.07 <= stats["rate"] <= 0.11


def test_check_catches_damage():
    t = NOTES[0]
    assert mod.check_preserved(t, t.replace("2025", "2026"), []) is not None
    assert mod.check_preserved(t, t.replace("BNS", "BNs"), []) is not None
    assert mod.check_preserved(t, t.replace("May", "Mat"), []) is not None
    assert mod.check_preserved(t, t, [{"section": "999"}]) is not None


def test_build_row_format(tmp_path):
    src = tmp_path / "src.jsonl"
    out = tmp_path / "out.jsonl"
    lines = [json.dumps(_row(i, t)) for i, t in enumerate(NOTES)]
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = mod.build(src, out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert report["kept"] == len(rows) <= len(NOTES)
    for r in rows:
        assert r["id"].endswith("-noisy") and r["text"] in r["prompt"]
        assert r["gold"] == json.dumps({"offences": [{"code": "BNS", "section": "85"}]})
