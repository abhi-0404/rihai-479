"""The real-judgment slice of RihaiBench-479: items built from real Indian High Court orders.

This is a SEPARATE add-on. It is never mixed into training data, never sent to Adaption, and it is
hashed in its own manifest (data/real/real_manifest.json, status "draft"). bench_frozen/ and its
manifest are never read for writing or modified here.

Source: Indian High Court Judgments open dataset (AWS Open Data, CC-BY-4.0,
https://registry.opendata.aws/indian-high-court-judgments/). See docs/REAL_SLICE.md.

Layout under the root (default data/real, gitignored with the rest of data/):
  raw/<batch>/*.pdf                downloaded orders (one new directory per download batch)
  txt/<batch>/<stem>.txt           pdftotext output of an order (plain text, untrusted data)
  extractions/pass1.jsonl          extraction pass 1 (facts + verbatim evidence quotes + names)
  extractions/pass2.jsonl          extraction pass 2, made independently from the order text
  extractions/screening.json       stage counts of the candidate search (written by hand/script)
  extractions/disagreements.jsonl  written by build: every field on which the passes differ
  real_slice.jsonl, real_manifest.json   written by build

Pipeline (build_real_slice):
  1. keep orders whose two passes agree on every decision-relevant field (COMPARE_FIELDS);
  2. keep orders with no special-Act offence (NDPS, PMLA, ...): the rule engine and the offence
     tables only know IPC and BNS sections;
  3. render the model input as a faithful excerpt: only verbatim quotes of the order, with
     names replaced by placeholders (the court's outcome is never quoted);
  4. gold = the Section 479 rule engine on the extracted facts (never the court's outcome);
     the court's outcome is kept in `meta` and compared with the engine in the report.

Item schema = the schema of bench_frozen/*.jsonl (rihai.bench.build.make_row) with split "real",
slice "real", lang "en", style "court_order".
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rihai.bench.freeze import rule_engine_info, write_slice
from rihai.gen.prompt import build_prompt, gold_completion
from rihai.rules.bnss479 import Section479Engine
from rihai.schema import CaseRecord, Code, Offence, Status
from rihai.tables.load import lookup, normalize_section

DEFAULT_ROOT = Path("data/real")
SLICE_NAME = "real"
SLICE_FILE = "real_slice.jsonl"
MANIFEST_FILE = "real_manifest.json"
DISAGREEMENTS_FILE = "disagreements.jsonl"
ADJUDICATION_LOG_FILE = "adjudication_log.jsonl"
MAX_ITEMS = 30
STATUS_DRAFT = "draft"

SOURCE = {
    "name": "Indian High Court Judgments (AWS Open Data)",
    "registry": "https://registry.opendata.aws/indian-high-court-judgments/",
    "bucket_url": "https://indian-high-court-judgments.s3.ap-south-1.amazonaws.com/",
    "licence": "CC-BY-4.0",
    "attribution": (
        "Indian High Court Judgments dataset, Dattam Labs, AWS Open Data Registry, CC-BY-4.0; "
        "judgments downloaded from the eCourts website"
    ),
}

OUTCOMES = ("granted", "rejected", "other")
GROUNDS = (
    "relied_on_479_436A",
    "considered_not_applied",
    "cited_with_other_grounds",
    "not_discussed",
)

# Fields on which the two passes must agree for an item to be kept.
COMPARE_FIELDS = (
    "offences",
    "special_act_in_case",
    "custody_start",
    "first_time_offender",
    "other_pending_cases",
    "outcome",
    "outcome_ground",
)

ACCUSED_PLACEHOLDER = "[ACCUSED]"
OTHER_PLACEHOLDER = "[OTHER PERSON]"
ELLIPSIS = " [...] "


class RealSliceError(ValueError):
    """Bad extraction input (unknown field value, quote not found in the order, ...)."""


# --------------------------------------------------------------------------- source text


_SIGNATURE_RE = re.compile(
    r"(Signature Not Verified|This is a digitally signed order\.).{0,400}?"
    r"(\d{2}:\d{2}:\d{2}|QR code shown above\.)",
    re.S,
)


def normalise_source(raw: str) -> str:
    """Order text as quoted from: digital-signature blobs removed, all whitespace collapsed to one
    space. Quotes are verified against this form (verbatim up to whitespace)."""
    text = _SIGNATURE_RE.sub("", raw)
    return re.sub(r"\s+", " ", text).strip()


def read_source(path: Path) -> str:
    return normalise_source(path.read_text(encoding="utf-8", errors="replace"))


def split_sentences(text: str) -> list[str]:
    """Rough sentence split of a normalised order (used by the helper that proposes quotes)."""
    return re.split(r"(?<=[\.\?;]) (?=[A-Z0-9\(])", text)


# --------------------------------------------------------------------------- extraction records


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _section_key(section: str) -> str:
    return normalize_section(str(section))


def comparable(ext: dict[str, Any]) -> dict[str, Any]:
    """The decision-relevant view of one pass, in a form that compares with ==."""
    return {
        "offences": sorted(
            {(str(o["code"]).upper(), _section_key(o["section"])) for o in ext.get("offences", [])}
        ),
        "special_act_in_case": bool(ext.get("special_act_offences")),
        "custody_start": ext.get("custody_start"),
        "first_time_offender": ext.get("first_time_offender"),
        "other_pending_cases": ext.get("other_pending_cases"),
        "outcome": ext.get("outcome"),
        "outcome_ground": ext.get("outcome_ground"),
    }


def disagreements(pass1: dict[str, Any], pass2: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry per COMPARE_FIELDS field on which the two passes differ."""
    a, b = comparable(pass1), comparable(pass2)
    return [
        {"id": pass1["id"], "field": f, "pass1": a[f], "pass2": b[f]}
        for f in COMPARE_FIELDS
        if a[f] != b[f]
    ]


def validate_extraction(ext: dict[str, Any]) -> None:
    if ext.get("outcome") not in OUTCOMES:
        raise RealSliceError(f"{ext.get('id')}: outcome must be one of {OUTCOMES}")
    if ext.get("outcome_ground") not in GROUNDS:
        raise RealSliceError(f"{ext.get('id')}: outcome_ground must be one of {GROUNDS}")
    for o in ext.get("offences", []):
        if str(o.get("code", "")).upper() not in {c.value for c in Code}:
            raise RealSliceError(f"{ext.get('id')}: offence code must be IPC or BNS: {o}")


# --------------------------------------------------------------------------- the model input


def _name_pattern(name: str) -> re.Pattern[str]:
    parts = [re.escape(p) for p in name.split()]
    return re.compile(r"(?<![A-Za-z])" + r"\s+".join(parts) + r"(?![A-Za-z])", re.IGNORECASE)


def anonymise(text: str, accused_names: list[str], other_names: list[str]) -> str:
    """Replace every listed name (case-insensitive, whole words, longest first)."""
    jobs = [(n, ACCUSED_PLACEHOLDER) for n in accused_names if n.strip()]
    jobs += [(n, OTHER_PLACEHOLDER) for n in other_names if n.strip()]
    for name, placeholder in sorted(jobs, key=lambda j: -len(j[0])):
        text = _name_pattern(name).sub(placeholder, text)
    return text


def verify_quotes(source: str, quotes: list[str]) -> None:
    """Every quote must occur verbatim in the normalised order. Nothing else may enter the note."""
    for q in quotes:
        if re.sub(r"\s+", " ", q).strip() not in source:
            raise RealSliceError(f"quote not found verbatim in the order: {q[:80]!r}")


def order_quotes(source: str, quotes: list[str]) -> list[str]:
    """The quotes in the order they appear in the order text, duplicates removed."""
    seen: dict[str, int] = {}
    for q in quotes:
        q = re.sub(r"\s+", " ", q).strip()
        seen.setdefault(q, source.find(q))
    return [q for q, _ in sorted(seen.items(), key=lambda kv: kv[1])]


def build_note(
    source: str,
    quotes: list[str],
    order_date: dt.date,
    accused_names: list[str],
    other_names: list[str],
) -> str:
    """Case note = reference date line + the anonymised verbatim quotes, in order of appearance."""
    verify_quotes(source, quotes)
    body = ELLIPSIS.join(order_quotes(source, quotes))
    body = anonymise(body, accused_names, other_names)
    return (
        f"Reference date: {order_date.strftime('%d-%m-%Y')}. Extract from the court order: {body}"
    )


# --------------------------------------------------------------------------- engine and gold


def default_engine() -> Section479Engine:
    return Section479Engine(max_years_lookup=lookup)


def resolve_offences(ext: dict[str, Any]) -> list[Offence]:
    """Offences as stated in the order, with max_years / life_or_death from the sourced tables
    (None where the section is not in the table: the engine then reports max_years missing)."""
    out = []
    for o in ext["offences"]:
        offence = Offence(code=Code(str(o["code"]).upper()), section=_section_key(o["section"]))
        years, life = lookup(offence)
        out.append(offence.model_copy(update={"max_years": years, "life_or_death": life}))
    return out


def to_record(ext: dict[str, Any]) -> CaseRecord:
    def day(key: str) -> dt.date | None:
        value = ext.get(key)
        return dt.date.fromisoformat(value) if value else None

    return CaseRecord(
        offences=resolve_offences(ext),
        custody_start=day("custody_start"),
        reference_date=dt.date.fromisoformat(ext["order_date"]),
        first_time_offender=ext.get("first_time_offender"),
        other_pending_cases=ext.get("other_pending_cases"),
        fir_date=day("fir_date"),
    )


def court_vs_engine(outcome: str, status: Status) -> dict[str, str]:
    """Compare what the court did with what the rule engine says (reported, never tuned to match).

    agree:        court granted and engine says eligible (now), or court refused and the engine
                  says excluded or not yet eligible.
    engine_abstains: engine status is INSUFFICIENT_INFO (a fact or table row is missing).
    mismatch_*:   the court and the engine point in different directions.
    """
    if status == Status.INSUFFICIENT_INFO:
        return {"label": "engine_abstains", "reason": "a fact or an offence-table row is missing"}
    granted_ok = status == Status.ELIGIBLE_NOW
    if outcome == "granted":
        if granted_ok:
            return {"label": "agree", "reason": "bail granted and the engine says eligible now"}
        return {
            "label": "mismatch_court_granted",
            "reason": f"bail granted but the engine says {status.value} "
            "(court used discretion, another ground, or a reading of 479 the engine lacks)",
        }
    if outcome == "rejected":
        if granted_ok:
            return {
                "label": "mismatch_court_refused",
                "reason": "bail refused although the engine says eligible now "
                "(court used proviso 2 discretion or weighed gravity)",
            }
        return {"label": "agree", "reason": f"bail refused and the engine says {status.value}"}
    return {"label": "not_comparable", "reason": "outcome is neither granted nor rejected"}


def source_url(ext: dict[str, Any]) -> str:
    return ext["source_url"]


def build_item(ext: dict[str, Any], source: str, *, source_sha256: str = "") -> dict[str, Any]:
    """One bench row (schema of bench_frozen/*.jsonl) from an agreed extraction and its order."""
    validate_extraction(ext)
    record = to_record(ext)
    verdict = default_engine().evaluate(record)
    quotes = [q for qs in ext["evidence"].values() for q in qs]
    text = build_note(
        source,
        quotes,
        record.reference_date,
        list(ext.get("names", [])),
        list(ext.get("other_names", [])),
    )
    return {
        "id": f"real-{ext['id']}",
        "split": "real",
        "slice": SLICE_NAME,
        "lang": "en",
        "style": "court_order",
        "text": text,
        "prompt": build_prompt(text),
        "gold": gold_completion(record, verdict),
        "record": record.model_dump(mode="json"),
        "verdict": verdict.model_dump(mode="json"),
        "meta": {
            "template_id": "real-excerpt",
            "parts_used": sorted(ext["evidence"]),
            "track": "real",
            "category": verdict.status.value,
            "stated_max": False,
            "identity": {},
            "distractors": [],
            "render_key": ext["id"],
            "source": SOURCE["name"],
            "licence": SOURCE["licence"],
            "court": ext["court"],
            "case_no": ext["case_no"],
            "order_date": ext["order_date"],
            "source_url": ext["source_url"],
            "source_sha256": source_sha256,
            "outcome": ext["outcome"],
            "outcome_ground": ext["outcome_ground"],
            "provenance": ext["provenance"],
            "extraction_passes_agree": True,
            "engine_vs_court": court_vs_engine(ext["outcome"], verdict.status),
            "special_act_offences": list(ext.get("special_act_offences", [])),
            "adjudicated_fields": list(ext.get("adjudicated_fields", [])),
            "notes": ext.get("notes", ""),
        },
    }


# --------------------------------------------------------------------------- assembling


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _pdf_for(root: Path, ext: dict[str, Any]) -> Path:
    stem = Path(ext["source_txt"]).stem
    for candidate in sorted((root / "raw").glob(f"*/{stem}.pdf")):
        return candidate
    return root / "raw" / "missing" / f"{stem}.pdf"


def load_pass(ext_dir: Path, prefix: str) -> dict[str, dict[str, Any]]:
    """All records of ext_dir/<prefix>*.jsonl keyed by order id (files read in name order)."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(ext_dir.glob(f"{prefix}*.jsonl")):
        for rec in read_jsonl(path):
            out[rec["id"]] = rec
    return out


NOTE_FIELDS = ("offences", "custody_start", "first_time_offender", "other_pending_cases")


def adjudicate(
    ext: dict[str, Any],
    diffs: list[dict[str, Any]],
    rulings: list[dict[str, Any]],
    source: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Resolve the disputed fields with a third read (rows of adjudication*.jsonl).

    A ruling is {"id", "field", "value", "evidence": [verbatim quotes]}. A disputed field is
    resolved only if its ruling has at least one quote found verbatim in the order; otherwise the
    item is not kept. Returns (adjudicated copy of pass 1 or None, log entries).
    """
    by_field = {r["field"]: r for r in rulings if r["id"] == ext["id"]}
    out = json.loads(json.dumps(ext))
    out.setdefault("provenance", {})
    out["adjudicated_fields"] = []
    log: list[dict[str, Any]] = []
    ok = True
    for diff in diffs:
        field = diff["field"]
        ruling = by_field.get(field)
        quotes = [q for q in (ruling or {}).get("evidence", []) if q.strip()]
        backed = bool(ruling) and bool(quotes)
        if backed:
            try:
                verify_quotes(source, quotes)
            except RealSliceError:
                backed = False
        entry = {
            "id": ext["id"],
            "field": field,
            "pass1": diff["pass1"],
            "pass2": diff["pass2"],
            "adjudicated": ruling["value"] if ruling else None,
            "kept": backed,
            "evidence": quotes,
        }
        log.append(entry)
        if not backed:
            ok = False
            continue
        value = ruling["value"]
        if field == "offences":
            out["offences"] = [{"code": o["code"], "section": o["section"]} for o in value]
        elif field == "special_act_in_case":
            out["special_act_offences"] = ["(adjudicated: special Act charged)"] if value else []
        else:
            out[field] = value
        if field in NOTE_FIELDS:
            out["provenance"][field] = "adjudicated"
            if value is not None:
                out.setdefault("evidence", {})[field] = quotes
        out["adjudicated_fields"].append(field)
    return (out if ok else None), log


def build_real_slice(root: Path | str = DEFAULT_ROOT, *, write: bool = True) -> dict[str, Any]:
    """Assemble the slice from root/extractions. Returns {"rows", "manifest", "disagreements"}.

    With write=True also writes real_slice.jsonl, real_manifest.json, disagreements.jsonl and
    adjudication_log.jsonl. Reads pass1*.jsonl, pass2*.jsonl and adjudication*.jsonl.
    """
    root = Path(root)
    ext_dir = root / "extractions"
    pass1 = load_pass(ext_dir, "pass1")
    pass2 = load_pass(ext_dir, "pass2")
    rulings = [
        r for p in sorted(ext_dir.glob("adjudication_[0-9]*.jsonl")) for r in read_jsonl(p)
    ]
    screening_path = ext_dir / "screening.json"
    screening = (
        json.loads(screening_path.read_text(encoding="utf-8")) if screening_path.is_file() else {}
    )

    ids = sorted(set(pass1) | set(pass2))
    all_disagreements: list[dict[str, Any]] = []
    adjudication_log: list[dict[str, Any]] = []
    dropped: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for oid in ids:
        if oid not in pass1 or oid not in pass2:
            dropped[oid] = "missing in one pass"
            continue
        ext = pass1[oid]
        source = read_source(root / ext["source_txt"])
        diffs = disagreements(pass1[oid], pass2[oid])
        if diffs:
            all_disagreements.extend(diffs)
            ext, log = adjudicate(ext, diffs, rulings, source)
            adjudication_log.extend(log)
            if ext is None:
                dropped[oid] = "passes disagree on " + ", ".join(d["field"] for d in diffs)
                continue
        row = build_item(ext, source, source_sha256=_sha256(_pdf_for(root, ext)))
        if (
            ext.get("special_act_offences")
            and row["verdict"]["status"] != Status.EXCLUDED_LIFE_OR_DEATH
        ):
            dropped[oid] = (
                "special-Act offence charged and the IPC/BNS offences alone do not decide it"
            )
            continue
        if len(rows) >= MAX_ITEMS:
            dropped[oid] = f"over the {MAX_ITEMS} item cap"
            continue
        rows.append(row)

    manifest = make_manifest(rows, screening, ids, dropped)
    manifest["counts"]["disagreeing_items"] = len({d["id"] for d in all_disagreements})
    manifest["counts"]["adjudicated_kept"] = sum(1 for e in adjudication_log if e["kept"])
    manifest["counts"]["adjudicated_rejected"] = sum(1 for e in adjudication_log if not e["kept"])
    if write:
        root.mkdir(parents=True, exist_ok=True)
        sha = write_slice(root / SLICE_FILE, rows) if rows else ""
        manifest["file"]["sha256"] = sha
        (root / MANIFEST_FILE).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        for name, entries in (
            (DISAGREEMENTS_FILE, all_disagreements),
            (ADJUDICATION_LOG_FILE, adjudication_log),
        ):
            (ext_dir / name).write_text(
                "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in entries),
                encoding="utf-8",
                newline="\n",
            )
    return {"rows": rows, "manifest": manifest, "disagreements": all_disagreements}


def make_manifest(
    rows: list[dict[str, Any]],
    screening: dict[str, Any],
    extracted_ids: list[str],
    dropped: dict[str, str],
) -> dict[str, Any]:
    status_counts = Counter(r["verdict"]["status"] for r in rows)
    agreement = Counter(r["meta"]["engine_vs_court"]["label"] for r in rows)
    return {
        "benchmark": "RihaiBench-479",
        "slice": SLICE_NAME,
        "addon": True,
        "status": STATUS_DRAFT,
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "description": (
            "real-judgment add-on: excerpts of real High Court bail orders, gold from the "
            "Section 479 rule engine; never part of training, never sent to Adaption"
        ),
        "source": SOURCE,
        "file": {"path": SLICE_FILE, "sha256": "", "rows": len(rows)},
        "rule_engine": rule_engine_info(),
        "counts": {
            "screening": screening,
            "two_pass_extracted": len(extracted_ids),
            "agreed_and_in_scope": len(rows),
            "dropped": dropped,
            "engine_status": dict(status_counts),
            "engine_vs_court": dict(agreement),
        },
        "ids": [r["id"] for r in rows],
        "notes": [
            "status is 'draft': a separate add-on, not part of the synthetic split hashes",
            "the model input is verbatim quotes only, names replaced by placeholders",
            "the court outcome is metadata; the gold label is the rule engine's, never the court's",
        ],
    }
