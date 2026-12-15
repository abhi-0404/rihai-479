"""Credit ledger: one CSV row per Adaption platform call.

The CSV (runs/credits.csv) is the evidence for the credit-accounting story. Columns:
timestamp, operation, run_id, estimate_credits, actual_credits, tokens, balance_after, note.

A second, optional JSONL file (runs/adaption_calls.jsonl) keeps the redacted request and a
response summary for each call. Neither file ever contains the API key.
"""

from __future__ import annotations

import csv
import json
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "runs" / "credits.csv"
DEFAULT_JSONL = PROJECT_ROOT / "runs" / "adaption_calls.jsonl"

FIELDS = (
    "timestamp",
    "operation",
    "run_id",
    "estimate_credits",
    "actual_credits",
    "tokens",
    "balance_after",
    "note",
)

# Adaption keys look like "pt_live_..." (docs example). Be generous with the pattern.
_KEY_PATTERN = re.compile(r"\bpt_[A-Za-z0-9]+_[A-Za-z0-9_\-]{4,}")
_SECRET_FIELD = re.compile(r"(api[_-]?key|authorization|token_secret|password|secret)", re.I)
_MAX_STR = 2000


def redact(text: str, secret: str | None = None) -> str:
    """Remove the API key (exact value and key-shaped strings) from `text`."""
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return _KEY_PATTERN.sub("[REDACTED]", text)


def sanitize(value: Any, secret: str | None = None, _depth: int = 0) -> Any:
    """Make `value` JSON-safe, redacted and bounded in size."""
    if _depth > 8:
        return "<max depth>"
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        value = redact(value, secret)
        return value if len(value) <= _MAX_STR else value[:_MAX_STR] + "...<truncated>"
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k)
            if _SECRET_FIELD.search(key):
                out[key] = "[REDACTED]"
            else:
                out[key] = sanitize(v, secret, _depth + 1)
        return out
    if isinstance(value, list | tuple | set | frozenset):
        return [sanitize(v, secret, _depth + 1) for v in list(value)[:200]]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return sanitize(to_dict(), secret, _depth + 1)
        except Exception:  # noqa: BLE001 - best effort summary only
            pass
    return redact(repr(value), secret)[:_MAX_STR]


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


@dataclass(frozen=True)
class LedgerRow:
    timestamp: str
    operation: str
    run_id: str
    estimate_credits: str
    actual_credits: str
    tokens: str
    balance_after: str
    note: str


class Ledger:
    """Append-only CSV ledger (thread safe, header written on first use)."""

    def __init__(
        self,
        csv_path: Path | str | None = None,
        jsonl_path: Path | str | None = None,
        secret: str | None = None,
    ) -> None:
        self.csv_path = Path(csv_path) if csv_path is not None else DEFAULT_CSV
        if jsonl_path is not None:
            self.jsonl_path: Path | None = Path(jsonl_path)
        elif csv_path is None:
            self.jsonl_path = DEFAULT_JSONL
        else:
            self.jsonl_path = self.csv_path.with_name("adaption_calls.jsonl")
        self._secret = secret
        self._lock = threading.Lock()

    def set_secret(self, secret: str | None) -> None:
        """Register the API key so it is scrubbed from everything written."""
        self._secret = secret

    def record(
        self,
        operation: str,
        *,
        run_id: str | None = None,
        estimate_credits: float | None = None,
        actual_credits: float | None = None,
        tokens: int | None = None,
        balance_after: float | None = None,
        note: str = "",
    ) -> LedgerRow:
        row = LedgerRow(
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
            operation=redact(operation, self._secret),
            run_id=redact(run_id or "", self._secret),
            estimate_credits=_fmt(estimate_credits),
            actual_credits=_fmt(actual_credits),
            tokens=_fmt(tokens),
            balance_after=_fmt(balance_after),
            note=redact(note or "", self._secret),
        )
        with self._lock:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            needs_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                if needs_header:
                    writer.writerow(FIELDS)
                writer.writerow(
                    [
                        row.timestamp,
                        row.operation,
                        row.run_id,
                        row.estimate_credits,
                        row.actual_credits,
                        row.tokens,
                        row.balance_after,
                        row.note,
                    ]
                )
        return row

    def record_payload(
        self,
        operation: str,
        request: Any,
        response: Any = None,
        error: str | None = None,
        dry_run: bool = False,
    ) -> None:
        """Append the redacted request and response summary to the JSONL log."""
        if self.jsonl_path is None:
            return
        entry = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "operation": operation,
            "dry_run": dry_run,
            "request": sanitize(request, self._secret),
            "response": sanitize(response, self._secret),
            "error": redact(error, self._secret) if error else None,
        }
        with self._lock:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def rows(self) -> list[dict[str, str]]:
        if not self.csv_path.exists():
            return []
        with self.csv_path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def last_balance(self) -> float | None:
        for row in reversed(self.rows()):
            if row["balance_after"]:
                return float(row["balance_after"])
        return None

    def totals(self) -> dict[str, float]:
        """Sum estimates (non-dry-run estimate rows excluded from spend) and actuals."""
        est = act = tokens = 0.0
        for row in self.rows():
            if "dry_run" in row["note"]:
                continue
            if row["actual_credits"]:
                act += float(row["actual_credits"])
            if row["tokens"]:
                tokens += float(row["tokens"])
            if row["estimate_credits"] and not row["operation"].endswith("_estimate"):
                est += float(row["estimate_credits"])
        return {"estimated_spend": est, "actual_credits": act, "tokens": tokens}
