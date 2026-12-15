"""Demo logic with no UI code: case checking, the facts-only form, CSV batch, plain-English text.

Everything the Gradio app shows is computed here, so it can be tested without a browser or a model.
Two paths lead to a verdict, and both end in the same rule engine:

  note path   case note -> model (any callable `prompt -> raw text`) -> parse -> facts ->
              offence table overrides the model's punishment values -> Section479Engine
  facts path  offences / dates / flags typed into the form (or structured CSV columns) ->
              offence table -> Section479Engine. No model, so it always works.

Numbers and dates shown to the user always come from the engine (never from the model's own
`status` or `eligible_from`), see docs/PROJECT_PLAN.md section 0.5.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rihai.eval.parse import parse_model_output_lenient
from rihai.eval.pipeline import default_engine, table_authoritative
from rihai.eval.predict import BackendError, OpenAICompatBackend
from rihai.gen.prompt import build_prompt
from rihai.rules import bnss479 as rules
from rihai.schema import (
    CaseRecord,
    Code,
    MissingFact,
    ModelOutput,
    Offence,
    Status,
    Verdict,
)
from rihai.tables.load import lookup, normalize_section

SAMPLES_PATH = Path(__file__).resolve().parent / "samples" / "samples.json"

DISCLAIMER = (
    "Screening aid, not legal advice. It reads a case note and applies Section 479 BNSS "
    "arithmetic. It does not know about delay caused by the accused, court discretion, special "
    "statutes (NDPS, UAPA) or anything missing from the note. A lawyer or the District Legal "
    "Services Authority (DLSA) must confirm every result before anyone acts on it."
)

Predictor = Callable[[str], str]

# --------------------------------------------------------------------------- plain-language text

STATUS_TITLE = {
    Status.ELIGIBLE_NOW: "Eligible now",
    Status.ELIGIBLE_ON_DATE: "Eligible on a date",
    Status.EXCLUDED_LIFE_OR_DEATH: "Not covered: life or death offence",
    Status.EXCLUDED_MULTIPLE_CASES: "Not covered: other cases pending",
    Status.INSUFFICIENT_INFO: "Not enough information",
}

STATUS_MEANING = {
    Status.ELIGIBLE_NOW: (
        "On these facts the person has already been in custody for the required part of the "
        "maximum sentence. Section 479 says they should be released on bail. The jail "
        "Superintendent can apply to the court (479(3))."
    ),
    Status.ELIGIBLE_ON_DATE: (
        "Not yet. On these facts the required part of the maximum sentence will be complete on "
        "the date shown. From that date Section 479 says they should be released on bail."
    ),
    Status.EXCLUDED_LIFE_OR_DEATH: (
        "Section 479(1) does not apply to an offence punishable with death or imprisonment for "
        "life. Release is not available under this section."
    ),
    Status.EXCLUDED_MULTIPLE_CASES: (
        "Section 479(2) does not allow release under this section while more than one case "
        "is pending against the person."
    ),
    Status.INSUFFICIENT_INFO: (
        "The facts needed to decide are missing, so no date is given. A wrong guess could "
        "wrongly keep someone in jail or wrongly raise hopes. Fill in what is missing below."
    ),
}

STATUS_COLOR = {  # background, text (contrast checked: all at least 4.5:1)
    Status.ELIGIBLE_NOW: ("#166534", "#ffffff"),
    Status.ELIGIBLE_ON_DATE: ("#1d4ed8", "#ffffff"),
    Status.EXCLUDED_LIFE_OR_DEATH: ("#991b1b", "#ffffff"),
    Status.EXCLUDED_MULTIPLE_CASES: ("#9a3412", "#ffffff"),
    Status.INSUFFICIENT_INFO: ("#854d0e", "#ffffff"),
}

MISSING_TEXT = {
    MissingFact.OFFENCES: "Which offence or section the person is charged with.",
    MissingFact.MAX_YEARS: (
        "The maximum punishment of a charged section (the section is not in the checked offence "
        "table and the note does not give it)."
    ),
    MissingFact.CUSTODY_START: "The date the person was arrested or went into custody.",
    MissingFact.FIRST_TIME_OFFENDER: "Whether the person was ever convicted of an offence before.",
    MissingFact.OTHER_PENDING_CASES: "Whether any other case is pending against the person.",
}

_FRACTION_WORDS = {"1/2": "one half", "1/3": "one third"}


def _years(value: float | None) -> str:
    if value is None:
        return "unknown"
    return f"{value:g} year" + ("" if value == 1 else "s")


def _other_law_text(set_aside: Sequence[Mapping[str, Any]] | None) -> str:
    """Plain sentence for charges under a law outside BNS and IPC, shown as the model wrote them."""
    shown = "; ".join(f"{c.get('code')} {c.get('section')}" for c in set_aside or [])
    if len(set_aside or []) > 1:
        return (
            f"{len(set_aside)} charges are under laws outside BNS and IPC (shown as written: "
            f"{shown}). The tool cannot look up their punishment, so a lawyer should check them "
            "by hand."
        )
    return (
        f"One charge is under a law outside BNS and IPC (shown as written: {shown}). "
        "The tool cannot look up its punishment, so a lawyer should check it by hand."
    )


def explain_reasons(
    verdict: Verdict, set_aside: Sequence[Mapping[str, Any]] | None = None
) -> list[str]:
    """The engine's rule ids as plain English sentences, with the engine's own numbers."""
    out: list[str] = []
    fraction = _FRACTION_WORDS.get(verdict.fraction or "", verdict.fraction or "")
    for rid in verdict.reasons:
        if rid == rules.R0B_LOOKUP:
            out.append("Maximum punishment taken from the checked offence table.")
        elif rid == rules.R0_OUT_OF_SCOPE:
            out.append("This is a pre-July-2024 (IPC era) case, which this tool does not decide.")
        elif rid == rules.R2_LIFE:
            out.append(
                "At least one charged offence is punishable with death or life imprisonment "
                "(Section 479(1) excludes it)."
            )
        elif rid == rules.R2B_LIFE_ALTERNATIVE:
            out.append(
                "Life imprisonment is only one option for the charged offence: it also allows a "
                "fixed term. Courts have applied Section 479 to such charges, so a lawyer should "
                "review this case."
            )
        elif rid == rules.R_OTHER_LAW:
            out.append(_other_law_text(set_aside))
        elif rid == rules.R3_MULTIPLE_CASES:
            out.append("Another case is pending against the person (Section 479(2)).")
        elif rid == rules.R3B_MULTIPLE_OFFENCES:
            out.append("More than one offence is charged (Section 479(2), strict reading).")
        elif rid == rules.R1_MISSING:
            out.append("Some facts the rule needs are missing (listed below).")
        elif rid in (rules.R4_GOVERNING_MAX, rules.R4_GOVERNING_MIN):
            which = "longest" if rid == rules.R4_GOVERNING_MAX else "shortest"
            out.append(
                f"The {which} maximum punishment among the charged offences governs: "
                f"{_years(verdict.governing_max_years)}."
            )
        elif rid == rules.R5_ONE_HALF:
            out.append(
                f"Previously convicted, so the required part is {fraction} of the maximum sentence."
            )
        elif rid == rules.R6_ONE_THIRD:
            out.append(
                f"First-time offender (never convicted), so the required part is {fraction} "
                "of the maximum sentence."
            )
        elif rid in (rules.R6B_ASSUME_NOT_FIRST, rules.R6C_ASSUME_FIRST):
            out.append(f"Prior conviction not stated; assumed for the {fraction} rule.")
        elif rid == rules.R7_ELIGIBLE_NOW and verdict.eligible_from:
            out.append(
                f"Time in custody ({verdict.days_in_custody} days) has reached the required "
                f"{verdict.threshold_days} days (since {verdict.eligible_from:%d %b %Y})."
            )
        elif rid == rules.R8_ELIGIBLE_ON_DATE and verdict.eligible_from:
            out.append(
                f"Time in custody so far is {verdict.days_in_custody} days; "
                f"{verdict.threshold_days} are required, which is reached on "
                f"{verdict.eligible_from:%d %b %Y}."
            )
        else:
            out.append(rid)
    return out


# --------------------------------------------------------------------------- result object


@dataclass
class CaseResult:
    """Everything the UI shows for one case. `ok` False means no verdict (see `error`)."""

    ok: bool
    source: str  # "model" or "form"
    status: Status | None = None
    eligible_from: dt.date | None = None
    title: str = ""
    meaning: str = ""
    facts: list[dict[str, str]] = field(default_factory=list)
    offences: list[dict[str, str]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    model_seconds: float = 0.0
    engine_seconds: float = 0.0
    error: str | None = None
    unreachable: bool = False
    raw: str | None = None

    @property
    def total_seconds(self) -> float:
        return self.model_seconds + self.engine_seconds


def _yes_no(value: bool | None, yes: str = "Yes", no: str = "No") -> str:
    return "Not stated" if value is None else (yes if value else no)


def _date_text(value: dt.date | None) -> str:
    return "Not stated" if value is None else f"{value:%d %b %Y}"


def _offence_rows(model_facts: ModelOutput | CaseRecord) -> list[dict[str, str]]:
    """One row per offence: the table's maximum and life flag, or the model's if the table does
    not know the section."""
    rows = []
    for off in model_facts.offences:
        table_years, table_life = lookup(off)
        in_table = table_years is not None or table_life is not None
        resolved = (
            Offence(
                code=off.code,
                section=off.section,
                max_years=off.max_years if table_years is None else table_years,
                life_or_death=table_life if table_life is not None else off.life_or_death,
            )
            if in_table
            else off
        )
        life = resolved.life_or_death
        rows.append(
            {
                "Offence": f"{off.code.value} {off.section}",
                "Maximum punishment": "life or death" if life else _years(resolved.max_years),
                "Life or death": _yes_no(life),
                "Source": "checked offence table" if in_table else "from the note (not in table)",
            }
        )
    return rows


def _fact_rows(model_facts: ModelOutput | CaseRecord) -> list[dict[str, str]]:
    return [
        {"Fact": "Arrest / custody start date", "Value": _date_text(model_facts.custody_start)},
        {"Fact": "Reference date (today)", "Value": _date_text(model_facts.reference_date)},
        {
            "Fact": "Never convicted before (first-time offender)",
            "Value": _yes_no(model_facts.first_time_offender),
        },
        {
            "Fact": "Other cases pending",
            "Value": _yes_no(model_facts.other_pending_cases),
        },
    ]


def evaluate_facts(
    facts: ModelOutput | CaseRecord,
    source: str,
    model_seconds: float = 0.0,
    raw: str | None = None,
    set_aside: Sequence[Mapping[str, Any]] | None = None,
) -> CaseResult:
    """Run the engine (table wins) on extracted or typed facts and build the display result.
    `set_aside` are charges under a law outside BNS and IPC that the model listed (see
    rules.apply_other_law_charges)."""
    if isinstance(facts, ModelOutput):
        facts = table_authoritative(facts)
        record = facts.to_record()
    else:
        facts = facts.model_copy(update={"offences": table_authoritative_offences(facts.offences)})
        record = facts
    started = time.perf_counter()
    try:
        verdict = default_engine().evaluate(record)
    except ValueError as exc:
        return CaseResult(
            ok=False,
            source=source,
            error=f"These facts cannot be right: {exc}.",
            model_seconds=model_seconds,
            raw=raw,
            facts=_fact_rows(facts),
            offences=_offence_rows(facts),
        )
    verdict = rules.apply_other_law_charges(verdict, set_aside or [])
    engine_seconds = time.perf_counter() - started
    missing = [MISSING_TEXT[m] for m in verdict.missing_facts]
    status = verdict.status
    return CaseResult(
        ok=True,
        source=source,
        status=status,
        eligible_from=verdict.eligible_from,
        title=STATUS_TITLE[status],
        meaning=STATUS_MEANING[status],
        facts=_fact_rows(facts),
        offences=_offence_rows(facts),
        reasons=explain_reasons(verdict, set_aside),
        missing=missing,
        model_seconds=model_seconds,
        engine_seconds=engine_seconds,
        raw=raw,
    )


def table_authoritative_offences(offences: Iterable[Offence]) -> list[Offence]:
    """The same table-wins rule as the pipeline, for typed offences."""
    stub = ModelOutput(
        offences=list(offences), reference_date=dt.date(2000, 1, 1), status=Status.INSUFFICIENT_INFO
    )
    return table_authoritative(stub).offences


# --------------------------------------------------------------------------- note path


UNREACHABLE_MESSAGE = (
    "The model server could not be reached, so the note cannot be read automatically. "
    'Use the "Facts only (no model)" tab: enter the offence and dates by hand and the rule '
    "engine gives the verdict without any model."
)


NO_ENDPOINT_MESSAGE = (
    "No model server is configured (the demo was started without --endpoint), so notes cannot "
    'be read automatically. Use the "Facts only (no model)" tab: enter the offence and dates '
    "by hand and the rule engine gives the verdict without any model."
)


def check_note(note: str, predictor: Predictor | None) -> CaseResult:
    """Model reads the note, the engine decides. Never raises: problems come back in `error`."""
    if not note or not note.strip():
        return CaseResult(ok=False, source="model", error="Paste a case note first.")
    if predictor is None:
        return CaseResult(ok=False, source="model", error=NO_ENDPOINT_MESSAGE, unreachable=True)
    started = time.perf_counter()
    try:
        raw = predictor(build_prompt(note.strip()))
    except (BackendError, urllib.error.URLError, OSError, TimeoutError):
        return CaseResult(
            ok=False,
            source="model",
            error=UNREACHABLE_MESSAGE,
            unreachable=True,
            model_seconds=time.perf_counter() - started,
        )
    model_seconds = time.perf_counter() - started
    output, kind, set_aside = parse_model_output_lenient(raw)
    if output is None:
        return CaseResult(
            ok=False,
            source="model",
            error=(
                "The model answered, but its answer could not be read as case facts "
                f"({kind}). Try again, or use the facts-only tab."
            ),
            model_seconds=model_seconds,
            raw=raw,
        )
    return evaluate_facts(
        output, "model", model_seconds=model_seconds, raw=raw, set_aside=set_aside
    )


def make_predictor(endpoint: str | None, model: str = "default") -> Predictor | None:
    """OpenAI-compatible predictor (the project's own backend), one try, 2 minute timeout.
    None when no endpoint is configured."""
    if not endpoint:
        return None
    backend = OpenAICompatBackend(base_url=endpoint, model=model, retries=1, timeout=120.0)
    return lambda prompt: backend.generate([prompt])[0]


def endpoint_reachable(endpoint: str | None, timeout: float = 2.0) -> bool:
    """Quick check that an OpenAI-compatible server answers GET {endpoint}/models."""
    if not endpoint:
        return False
    url = endpoint.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
            return 200 <= response.status < 300
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


# --------------------------------------------------------------------------- facts path


_OFFENCE_RE = re.compile(
    r"^\s*(?:(BNS|IPC)\s*[:\-]?\s*)?([0-9][0-9A-Za-z]*(?:\s*\(\s*\w+\s*\))*)"
    r"(?:\s*=\s*([0-9]+(?:\.[0-9]+)?))?\s*$",
    re.I,
)


def parse_offences(text: str, default_code: Code = Code.BNS) -> list[Offence]:
    """Parse "BNS 303(2); IPC 379" (separators: newline or semicolon). A section with no code uses
    `default_code`. "BNS 999=5" states a maximum of 5 years (and not life or death), used only if
    the offence table does not know the section. Raises ValueError with a readable message."""
    offences: list[Offence] = []
    for part in re.split(r"[;\n]+", text or ""):
        part = part.strip()
        if not part:
            continue
        match = _OFFENCE_RE.match(part)
        if not match:
            raise ValueError(f'Cannot read the offence "{part}". Write it like "BNS 303(2)".')
        code = Code(match.group(1).upper()) if match.group(1) else default_code
        max_years = float(match.group(3)) if match.group(3) else None
        offences.append(
            Offence(
                code=code,
                section=normalize_section(match.group(2)),
                max_years=max_years,
                life_or_death=False if max_years is not None else None,
            )
        )
    return offences


def parse_date(value: Any, label: str) -> dt.date | None:
    """YYYY-MM-DD or DD/MM/YYYY (also - and .). Empty means not stated."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = str(value).strip()
    if not text:
        return None
    for pattern in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            return dt.datetime.strptime(text, pattern).date()
        except ValueError:
            continue
    raise ValueError(f'{label}: cannot read the date "{text}". Use YYYY-MM-DD.')


def parse_flag(value: Any, label: str) -> bool | None:
    """Yes / No / Not stated (also true, false, 1, 0, y, n, empty)."""
    if isinstance(value, bool):
        return value
    text = str(value if value is not None else "").strip().lower()
    if text in ("", "not stated", "unknown", "none", "na", "n/a", "?"):
        return None
    if text in ("yes", "y", "true", "1", "haan", "ha"):
        return True
    if text in ("no", "n", "false", "0", "nahi"):
        return False
    raise ValueError(f'{label}: "{value}" is not Yes, No or Not stated.')


def check_facts(
    offences: str,
    custody_start: Any,
    reference_date: Any,
    first_time_offender: Any,
    other_pending_cases: Any,
) -> CaseResult:
    """The facts-only form: no model, the engine decides. Never raises."""
    try:
        record = CaseRecord(
            offences=parse_offences(offences),
            custody_start=parse_date(custody_start, "Arrest date"),
            reference_date=parse_date(reference_date, "Reference date") or dt.date.today(),
            first_time_offender=parse_flag(first_time_offender, "First-time offender"),
            other_pending_cases=parse_flag(other_pending_cases, "Other pending cases"),
        )
    except ValueError as exc:
        return CaseResult(ok=False, source="form", error=str(exc))
    return evaluate_facts(record, "form")


# --------------------------------------------------------------------------- samples


def load_samples(path: Path | None = None) -> list[dict[str, Any]]:
    """The demo sample notes (JSON list of {id, label, lang, text, gold_status, ...})."""
    return json.loads((path or SAMPLES_PATH).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- batch

STRUCTURED_COLUMNS = (
    "offences",
    "custody_start",
    "reference_date",
    "first_time_offender",
    "other_pending_cases",
)
BATCH_COLUMNS = [
    "row",
    "mode",
    "status",
    "eligible_from",
    "missing_facts",
    "seconds",
    "error",
]


def read_csv_rows(source: str | Path | io.TextIOBase) -> list[dict[str, str]]:
    """CSV rows as dicts (UTF-8, BOM tolerated). Raises ValueError if the file has neither a
    `note` column nor the structured columns."""
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8-sig")
    else:
        text = source.read()
    reader = csv.DictReader(io.StringIO(text))
    names = {(n or "").strip().lower() for n in (reader.fieldnames or [])}
    if "note" not in names and not {"offences", "custody_start"} <= names:
        raise ValueError(
            "The CSV needs a `note` column (case notes read by the model) or the columns "
            + ", ".join(STRUCTURED_COLUMNS)
            + " (decided by the engine alone)."
        )
    return [{(k or "").strip().lower(): (v or "") for k, v in row.items()} for row in reader]


def run_batch_row(row: dict[str, str], index: int, predictor: Predictor | None) -> dict[str, Any]:
    """One CSV row to one output row. A `note` is read by the model; otherwise the structured
    columns go straight to the engine (instant, no model)."""
    note = row.get("note", "").strip()
    if note:
        mode, result = "model", check_note(note, predictor)
    else:
        mode = "engine only"
        result = check_facts(
            row.get("offences", ""),
            row.get("custody_start", ""),
            row.get("reference_date", ""),
            row.get("first_time_offender", ""),
            row.get("other_pending_cases", ""),
        )
    out: dict[str, Any] = {
        "row": index,
        "mode": mode,
        "status": result.status.value if result.status else "",
        "eligible_from": result.eligible_from.isoformat() if result.eligible_from else "",
        "missing_facts": "; ".join(result.missing),
        "seconds": f"{result.total_seconds:.3f}",
        "error": result.error or "",
    }
    return out


def run_batch(
    rows: list[dict[str, str]],
    predictor: Predictor | None,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """All rows in order. If the model server is unreachable, rows that need it say so in
    `error`; structured rows still get their verdict."""
    results = []
    for i, row in enumerate(rows, start=1):
        results.append(run_batch_row(row, i, predictor))
        if progress:
            progress(i, len(rows))
    return results


def results_to_csv(results: list[dict[str, Any]], path: str | Path) -> Path:
    """Write batch results (UTF-8 with BOM so Excel shows Hindi and accents correctly)."""
    path = Path(path)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BATCH_COLUMNS)
        writer.writeheader()
        writer.writerows(results)
    return path


def batch_summary(results: list[dict[str, Any]]) -> str:
    """One line: counts and the measured time (a measurement on this machine, not a claim)."""
    if not results:
        return "No rows."
    total = sum(float(r["seconds"]) for r in results)
    model_rows = [float(r["seconds"]) for r in results if r["mode"] == "model" and not r["error"]]
    parts = [f"{len(results)} rows, {sum(1 for r in results if r['error'])} with errors"]
    if model_rows:
        parts.append(
            f"model rows: {len(model_rows)}, measured {sum(model_rows) / len(model_rows):.2f} s "
            "per case on this machine"
        )
    engine_rows = [r for r in results if r["mode"] == "engine only"]
    if engine_rows:
        parts.append(f"engine-only rows: {len(engine_rows)} (no model, near instant)")
    parts.append(f"total {total:.2f} s")
    return "; ".join(parts) + "."
