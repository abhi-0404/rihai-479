"""The real-judgment slice: quoting, anonymising, two-pass agreement, engine gold, manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rihai.bench import real_slice as rs
from rihai.cli import app

ORDER = (
    "IN THE HIGH COURT OF DELHI + BAIL APPLN. 11/2025 RAMESH KUMAR .....Petitioner "
    "versus STATE .....Respondent 1. The petitioner seeks regular bail in FIR No. 5/2023 "
    "for offences under Sections 420/34 of the Indian Penal Code, 1860.   2. It is stated "
    "that Ramesh Kumar was arrested on 01.02.2023 on the complaint of Suresh Verma. "
    "Signature Not Verified Digitally Signed By:CLERK Signing Date:01.02.2025 10:11:12 "
    "3. It is admitted that the petitioner has never been convicted of any offence. "
    "4. No other case is pending against him. 5. Considering Section 479 BNSS, the bail "
    "application is allowed."
)

QUOTES = {
    "offences": ["for offences under Sections 420/34 of the Indian Penal Code, 1860."],
    "custody_start": ["Ramesh Kumar was arrested on 01.02.2023 on the complaint of Suresh Verma."],
    "first_time_offender": ["the petitioner has never been convicted of any offence."],
    "other_pending_cases": ["No other case is pending against him."],
}


def ext(**over) -> dict:
    base = {
        "id": "ORD1",
        "court": "High Court of Delhi",
        "case_no": "BAIL APPLN. 11/2025",
        "order_date": "2025-02-01",
        "source_txt": "txt/b1/ORD1.txt",
        "source_url": "https://example.invalid/ORD1.pdf",
        "offences": [{"code": "IPC", "section": "420"}],
        "special_act_offences": [],
        "custody_start": "2023-02-01",
        "fir_date": None,
        "first_time_offender": True,
        "other_pending_cases": False,
        "outcome": "granted",
        "outcome_ground": "relied_on_479_436A",
        "provenance": {"offences": "stated"},
        "evidence": QUOTES,
        "names": ["Ramesh Kumar", "Ramesh"],
        "other_names": ["Suresh Verma"],
        "notes": "",
    }
    base.update(over)
    return base


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def source() -> str:
    return rs.normalise_source(ORDER)


# ------------------------------------------------------------------ text handling


def test_normalise_drops_signature_blob_and_collapses_whitespace(source):
    assert "Digitally Signed" not in source
    assert "  " not in source
    assert "Sections 420/34 of the Indian Penal Code, 1860. 2. It is stated" in source


def test_anonymise_whole_words_case_insensitive_longest_first():
    text = "Ramesh Kumar and RAMESH met Suresh Verma; Rameshwar stayed."
    out = rs.anonymise(text, ["Ramesh", "Ramesh Kumar"], ["Suresh Verma"])
    assert out == "[ACCUSED] and [ACCUSED] met [OTHER PERSON]; Rameshwar stayed."


def test_quotes_must_be_verbatim(source):
    rs.verify_quotes(source, ["has never been convicted of any offence."])
    with pytest.raises(rs.RealSliceError):
        rs.verify_quotes(source, ["has never been convicted of any crime."])


def test_note_is_quotes_only_in_order_of_appearance_and_anonymised(source):
    quotes = [
        QUOTES["first_time_offender"][0],
        QUOTES["custody_start"][0],
        QUOTES["custody_start"][0],
    ]
    note = rs.build_note(source, quotes, rs.dt.date(2025, 2, 1), ["Ramesh Kumar"], ["Suresh Verma"])
    assert note.startswith("Reference date: 01-02-2025. Extract from the court order: ")
    assert "Ramesh" not in note and "Suresh" not in note
    assert note.count("[ACCUSED]") == 1 and note.count("[OTHER PERSON]") == 1
    assert note.index("arrested on 01.02.2023") < note.index("never been convicted")
    assert "[...]" in note
    assert "allowed" not in note


# ------------------------------------------------------------------ agreement and engine


def test_disagreements_are_field_level_and_order_insensitive():
    a = ext(offences=[{"code": "IPC", "section": "420"}, {"code": "IPC", "section": "120B"}])
    b = ext(offences=[{"code": "ipc", "section": "120 B"}, {"code": "IPC", "section": "420"}])
    assert rs.disagreements(a, b) == []
    c = ext(custody_start="2023-02-02", special_act_offences=["NDPS 20"])
    diffs = {d["field"] for d in rs.disagreements(a, c)}
    assert diffs == {"custody_start", "special_act_in_case", "offences"}


@pytest.mark.parametrize(
    ("outcome", "status", "label"),
    [
        ("granted", rs.Status.ELIGIBLE_NOW, "agree"),
        ("granted", rs.Status.EXCLUDED_LIFE_OR_DEATH, "mismatch_court_granted"),
        ("rejected", rs.Status.ELIGIBLE_ON_DATE, "agree"),
        ("rejected", rs.Status.ELIGIBLE_NOW, "mismatch_court_refused"),
        ("granted", rs.Status.INSUFFICIENT_INFO, "engine_abstains"),
        ("other", rs.Status.ELIGIBLE_NOW, "not_comparable"),
    ],
)
def test_court_vs_engine(outcome, status, label):
    assert rs.court_vs_engine(outcome, status)["label"] == label


def test_build_item_schema_gold_and_privacy(source):
    row = rs.build_item(ext(), source, source_sha256="ab" * 32)
    assert list(row)[:11] == [
        "id", "split", "slice", "lang", "style", "text", "prompt", "gold", "record", "verdict",
        "meta",
    ]  # fmt: skip
    assert row["split"] == "real" and row["slice"] == "real"
    # custody 2023-02-01 + one third of 7 years falls after the order date 2025-02-01
    assert row["verdict"]["status"] == "ELIGIBLE_ON_DATE"
    assert row["verdict"]["fraction"] == "1/3" and row["verdict"]["eligible_from"] > "2025-02-01"
    assert json.loads(row["gold"])["status"] == "ELIGIBLE_ON_DATE"
    assert row["prompt"].endswith("JSON:") and row["text"] in row["prompt"]
    assert "Ramesh" not in row["text"] and "Suresh" not in row["text"]
    assert row["meta"]["outcome"] == "granted"
    assert row["meta"]["engine_vs_court"]["label"] == "mismatch_court_granted"
    assert row["meta"]["source_sha256"] == "ab" * 32


def test_engine_eligible_now_when_period_is_over(source):
    row = rs.build_item(ext(custody_start="2020-01-01"), source)
    assert row["verdict"]["status"] == "ELIGIBLE_NOW"
    assert row["meta"]["engine_vs_court"]["label"] == "agree"


def test_unknown_section_makes_the_engine_abstain(source):
    offences = [{"code": "IPC", "section": "120B"}]
    row = rs.build_item(ext(offences=offences), source)
    assert row["verdict"]["status"] == "INSUFFICIENT_INFO"
    assert row["verdict"]["missing_facts"] == ["max_years"]


def test_bad_outcome_rejected(source):
    with pytest.raises(rs.RealSliceError):
        rs.build_item(ext(outcome="maybe"), source)


# ------------------------------------------------------------------ assembling


@pytest.fixture
def root(tmp_path) -> Path:
    r = tmp_path / "real"
    (r / "txt" / "b1").mkdir(parents=True)
    (r / "raw" / "b1").mkdir(parents=True)
    for oid in ("ORD1", "ORD2", "ORD3", "ORD4"):
        (r / "txt" / "b1" / f"{oid}.txt").write_text(ORDER, encoding="utf-8")
    (r / "raw" / "b1" / "ORD1.pdf").write_bytes(b"%PDF-fake")
    p1 = [
        ext(id=oid, source_txt=f"txt/b1/{oid}.txt", source_url=f"https://example.invalid/{oid}.pdf")
        for oid in ("ORD1", "ORD2", "ORD3")
    ]
    p2 = [dict(p) for p in p1]
    p2[1]["custody_start"] = "2023-03-01"  # ORD2: disagreement
    p1[2]["special_act_offences"] = p2[2]["special_act_offences"] = [
        "NDPS 20"
    ]  # ORD3: out of scope
    p1.append(ext(id="ORD4", source_txt="txt/b1/ORD4.txt"))  # ORD4: only in pass 1
    write_jsonl(r / "extractions" / "pass1.jsonl", p1)
    write_jsonl(r / "extractions" / "pass2.jsonl", p2)
    return r


def test_build_keeps_only_agreed_in_scope_items_and_hashes_them(root):
    result = rs.build_real_slice(root)
    assert [r["id"] for r in result["rows"]] == ["real-ORD1"]
    counts = result["manifest"]["counts"]
    assert counts["dropped"] == {
        "ORD2": "passes disagree on custody_start",
        "ORD3": "special-Act offence charged and the IPC/BNS offences alone do not decide it",
        "ORD4": "missing in one pass",
    }
    data = (root / rs.SLICE_FILE).read_bytes()
    manifest = json.loads((root / rs.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["file"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["status"] == "draft" and manifest["addon"] is True
    assert manifest["file"]["rows"] == 1 and manifest["source"]["licence"] == "CC-BY-4.0"
    assert manifest["rule_engine"]["config_sha256"]
    log = (root / "extractions" / rs.DISAGREEMENTS_FILE).read_text(encoding="utf-8")
    assert json.loads(log.splitlines()[0])["field"] == "custody_start"
    row = json.loads(data.decode("utf-8").splitlines()[0])
    assert row["meta"]["source_sha256"] == hashlib.sha256(b"%PDF-fake").hexdigest()


def test_build_is_deterministic(root):
    rs.build_real_slice(root)
    first = (root / rs.SLICE_FILE).read_bytes()
    rs.build_real_slice(root)
    assert (root / rs.SLICE_FILE).read_bytes() == first


def test_dry_run_writes_nothing(root):
    rs.build_real_slice(root, write=False)
    assert not (root / rs.SLICE_FILE).exists() and not (root / rs.MANIFEST_FILE).exists()


def test_cli_real(root):
    result = CliRunner().invoke(app, ["bench", "real", "--root", str(root)])
    assert result.exit_code == 0, result.output
    assert "kept 1" in result.output and "real_slice.jsonl: 1 rows" in result.output
    bad = CliRunner().invoke(app, ["bench", "real", "--root", str(root / "nowhere")])
    assert bad.exit_code == 1


# ------------------------------------------------------------------ adjudication and special Acts


def ruling(oid, field, value, *quotes):
    return {"id": oid, "field": field, "value": value, "evidence": list(quotes)}


def test_adjudication_keeps_a_disputed_field_only_with_a_verbatim_quote(source):
    a = ext(other_pending_cases=None)
    diffs = rs.disagreements(a, ext(other_pending_cases=False))
    good = [ruling("ORD1", "other_pending_cases", False, "No other case is pending against him.")]
    out, log = rs.adjudicate(a, diffs, good, source)
    assert out["other_pending_cases"] is False and log[0]["kept"] is True
    assert out["provenance"]["other_pending_cases"] == "adjudicated"
    assert out["adjudicated_fields"] == ["other_pending_cases"]
    for bad in (
        [ruling("ORD1", "other_pending_cases", False, "He has no pending case.")],  # not verbatim
        [ruling("ORD1", "other_pending_cases", False)],  # no quote
        [],  # no ruling
    ):
        out, log = rs.adjudicate(a, diffs, bad, source)
        assert out is None and log[0]["kept"] is False


def test_adjudicated_offences_and_special_act_flag(source):
    a = ext()
    b = ext(offences=[{"code": "IPC", "section": "420"}], special_act_offences=["NDPS 20"])
    diffs = rs.disagreements(a, b)
    q = "for offences under Sections 420/34 of the Indian Penal Code, 1860."
    rulings = [
        ruling("ORD1", "special_act_in_case", False, q),
        ruling("ORD1", "offences", [{"code": "IPC", "section": "420"}], q),
    ]
    out, _ = rs.adjudicate(a, diffs, rulings, source)
    assert out["special_act_offences"] == [] and out["offences"] == [
        {"code": "IPC", "section": "420"}
    ]


def test_build_applies_adjudication_files_and_ignores_the_log(root):
    ext_dir = root / "extractions"
    q = "ORD2 never matches"
    write_jsonl(
        ext_dir / "adjudication_1.jsonl",
        [ruling("ORD2", "custody_start", "2023-02-01", "Ramesh Kumar was arrested on 01.02.2023")],
    )
    first = rs.build_real_slice(root)
    assert "real-ORD2" in [r["id"] for r in first["rows"]]
    assert first["manifest"]["counts"]["adjudicated_kept"] == 1
    assert (ext_dir / rs.ADJUDICATION_LOG_FILE).is_file()
    row = next(r for r in first["rows"] if r["id"] == "real-ORD2")
    assert row["meta"]["adjudicated_fields"] == ["custody_start"] and q
    again = rs.build_real_slice(root)  # the log file must not be read back as rulings
    assert [r["id"] for r in again["rows"]] == [r["id"] for r in first["rows"]]


def test_special_act_item_kept_only_when_a_life_offence_decides_it(root):
    ext_dir = root / "extractions"
    p1 = rs.read_jsonl(ext_dir / "pass1.jsonl")
    p2 = rs.read_jsonl(ext_dir / "pass2.jsonl")
    for recs in (p1, p2):
        for r in recs:
            if r["id"] == "ORD3":
                r["offences"] = [{"code": "IPC", "section": "307"}]
    write_jsonl(ext_dir / "pass1.jsonl", p1)
    write_jsonl(ext_dir / "pass2.jsonl", p2)
    result = rs.build_real_slice(root)
    row = next(r for r in result["rows"] if r["id"] == "real-ORD3")
    assert row["verdict"]["status"] == "EXCLUDED_LIFE_OR_DEATH"
    assert row["meta"]["special_act_offences"] == ["NDPS 20"]


def test_item_cap(root, monkeypatch):
    monkeypatch.setattr(rs, "MAX_ITEMS", 0)
    result = rs.build_real_slice(root)
    assert result["rows"] == []
    assert "item cap" in result["manifest"]["counts"]["dropped"]["ORD1"]


def test_ipc_276_row_is_in_the_table():
    from rihai.schema import Code, Offence
    from rihai.tables.load import lookup

    assert lookup(Offence(code=Code.IPC, section="276")) == (0.5, False)
    # variable-term sections stay out of the table on purpose
    for section in ("120B", "201", "471", "506"):
        assert lookup(Offence(code=Code.IPC, section=section)) == (None, None)
