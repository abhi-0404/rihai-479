"""Thin wrapper around the official `adaption` Python SDK (PyPI `adaption`).

Responsibilities:
  - read ADAPTION_API_KEY from the environment (a project-root .env is loaded manually, never
    overriding real environment variables); the key is never printed, logged or written;
  - retry transient failures with exponential backoff, reusing one idempotency key per logical
    call so a retried POST can never start (and bill) a second run;
  - an `estimate` helper that prices a call with estimate=True before it is run;
  - every call is appended to runs/credits.csv through `ledger.Ledger`;
  - `dry_run=True` records the request and sends nothing (no SDK client is even created).

See docs/ADAPTION_API.md for the verified SDK surface.
"""

from __future__ import annotations

import logging
import os
import random
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rihai.adaption.ledger import PROJECT_ROOT, Ledger, redact

log = logging.getLogger("rihai.adaption")

ENV_KEY = "ADAPTION_API_KEY"
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

# Operations that start billable work and accept an idempotency key.
_IDEMPOTENT_TOP_LEVEL = {"augment", "translate", "localize", "invent", "autoscientist_create"}


class MissingApiKeyError(RuntimeError):
    """ADAPTION_API_KEY is not set and the call is not a dry run."""


def load_env_file(path: Path | str | None = None) -> dict[str, str]:
    """Load KEY=VALUE pairs from a .env file into os.environ without overriding.

    Returns the names (not values) that were newly set, as a name -> "set" map, so callers can
    log what happened without exposing secrets.
    """
    env_path = Path(path) if path is not None else PROJECT_ROOT / ".env"
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and value and name not in os.environ:
            os.environ[name] = value
            loaded[name] = "set"
    return loaded


@dataclass
class DryRunResult:
    """Returned instead of an SDK response when dry_run is on. Nothing was sent."""

    operation: str
    request: dict[str, Any]
    dry_run: bool = True
    estimated_credits_consumed: float | None = None
    run_id: str | None = None
    dataset_id: str | None = None
    id: str | None = None
    status: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _get(obj: Any, *names: str) -> Any:
    for name in names:
        if isinstance(obj, Mapping) and name in obj:
            return obj[name]
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return None


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


class AdaptionClient:
    """Ledgered, retrying, dry-run-capable facade over `adaption.Adaption`."""

    def __init__(
        self,
        *,
        dry_run: bool = False,
        ledger: Ledger | None = None,
        sdk: Any | None = None,
        api_key: str | None = None,
        env_path: Path | str | None = None,
        max_attempts: int = 4,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float | None = None,
    ) -> None:
        load_env_file(env_path)
        self.dry_run = dry_run
        self.max_attempts = max(1, max_attempts)
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self._timeout = timeout
        self._key = api_key if api_key is not None else os.environ.get(ENV_KEY, "") or None
        self.ledger = ledger or Ledger()
        self.ledger.set_secret(self._key)
        self._sdk = sdk

    def __repr__(self) -> str:
        return f"AdaptionClient(dry_run={self.dry_run}, key={'set' if self._key else 'missing'})"

    # ------------------------------------------------------------------ plumbing

    @property
    def sdk(self) -> Any:
        """The underlying `adaption.Adaption` client, created lazily (never in dry run)."""
        if self._sdk is None:
            if not self._key:
                raise MissingApiKeyError(
                    f"{ENV_KEY} is not set (put it in .env or the environment)"
                )
            from adaption import Adaption  # imported late so dry runs and tests need no SDK

            kwargs: dict[str, Any] = {"api_key": self._key, "max_retries": 0}
            if self._timeout is not None:
                kwargs["timeout"] = self._timeout
            self._sdk = Adaption(**kwargs)
        return self._sdk

    def _is_retryable(self, exc: BaseException) -> bool:
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            return status in RETRYABLE_STATUS
        try:
            from adaption import APIConnectionError, APITimeoutError

            if isinstance(exc, APIConnectionError | APITimeoutError):
                return True
        except ImportError:  # pragma: no cover
            pass
        return isinstance(exc, ConnectionError | TimeoutError)

    def _delay(self, attempt: int, exc: BaseException) -> float:
        delay = min(self.max_delay, self.base_delay * (2**attempt))
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        retry_after = headers.get("retry-after") if headers is not None else None
        if retry_after:
            try:
                delay = max(delay, min(float(retry_after), self.max_delay))
            except ValueError:
                pass
        return delay + random.uniform(0, delay * 0.1)

    def _with_retry(self, operation: str, fn: Callable[[], Any]) -> tuple[Any, int]:
        attempt = 0
        while True:
            try:
                return fn(), attempt + 1
            except Exception as exc:  # noqa: BLE001 - classified below, always re-raised
                attempt += 1
                if attempt >= self.max_attempts or not self._is_retryable(exc):
                    raise
                delay = self._delay(attempt - 1, exc)
                log.warning(
                    "%s failed (%s), retry %d/%d in %.1fs",
                    operation,
                    redact(type(exc).__name__, self._key),
                    attempt,
                    self.max_attempts - 1,
                    delay,
                )
                self._sleep(delay)

    def _call(
        self,
        operation: str,
        method: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        *,
        estimate: bool = False,
        note: str = "",
        resolve: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Run `sdk.<method>(*args, **kwargs)` with ledgering, retry and dry-run handling.

        `method` is a dotted path, e.g. "datasets.adapt" or "autoscientist.create".
        """
        kwargs = dict(kwargs or {})
        kwargs = self._with_idempotency(operation, kwargs, estimate)
        ledger_op = f"{operation}_estimate" if estimate else operation
        request = {"method": method, "args": list(args), "kwargs": kwargs}

        if self.dry_run:
            result = DryRunResult(operation=ledger_op, request=request)
            self.ledger.record(ledger_op, note=_join_note("dry_run, nothing sent", note))
            self.ledger.record_payload(ledger_op, request, None, dry_run=True)
            log.info("dry_run %s recorded, nothing sent", ledger_op)
            return result

        def send() -> Any:
            target: Any = self.sdk
            for part in method.split("."):
                target = getattr(target, part)
            return target(*args, **kwargs)

        try:
            response, attempts = self._with_retry(ledger_op, send)
        except Exception as exc:
            self.ledger.record(
                ledger_op,
                note=_join_note(f"FAILED {type(exc).__name__}: {str(exc)[:200]}", note),
            )
            self.ledger.record_payload(
                ledger_op, request, None, error=f"{type(exc).__name__}: {exc}"
            )
            raise

        if resolve is not None:
            response = resolve(response)
        info = self._extract(response)
        if info["run_id"] is None and args and isinstance(args[0], str):
            info["run_id"] = args[0]  # estimates have no run id: log the dataset id instead
        extra = f"attempts={attempts}" if attempts > 1 else ""
        self.ledger.record(
            ledger_op,
            run_id=info["run_id"],
            estimate_credits=info["estimate"],
            actual_credits=info["actual"],
            tokens=info["tokens"],
            balance_after=info["balance"],
            note=_join_note(extra, note),
        )
        self.ledger.record_payload(ledger_op, request, response)
        return response

    @staticmethod
    def _with_idempotency(operation: str, kwargs: dict[str, Any], estimate: bool) -> dict[str, Any]:
        """Add one idempotency key per logical call so retries cannot double-bill."""
        if estimate:
            return kwargs
        if operation in _IDEMPOTENT_TOP_LEVEL:
            kwargs.setdefault("idempotency_key", uuid.uuid4().hex)
        elif operation == "adapt":
            job = dict(kwargs.get("job_specification") or {})
            job.setdefault("idempotency_key", uuid.uuid4().hex)
            kwargs["job_specification"] = job
        return kwargs

    @staticmethod
    def _extract(response: Any) -> dict[str, Any]:
        """Pull credit, token, balance and id fields out of any SDK response."""
        usage = _get(response, "usage")
        tokens = _num(_get(usage, "total_tokens")) if usage is not None else None
        run_id = _get(response, "run_id", "dataset_id", "id", "experiment_id")
        return {
            "run_id": str(run_id) if run_id is not None else None,
            "estimate": _num(
                _get(response, "estimated_credits_consumed", "estimated_credits", "extraction_cost")
            ),
            "actual": _num(_get(response, "credits_escrowed")),
            "tokens": int(tokens) if tokens is not None else None,
            "balance": _num(_get(response, "available_credits", "availableCredits")),
        }

    # ------------------------------------------------------------------ estimate

    def estimate(self, operation: str, *args: Any, **kwargs: Any) -> float | None:
        """Price a call without running it. Returns credits (None in dry run).

        `operation` is one of: adapt, augment, translate, localize, invent. The request is
        sent with estimate=True and logged as `<operation>_estimate`.
        """
        methods = {
            "adapt": "datasets.adapt",
            "augment": "datasets.augment",
            "translate": "datasets.translate",
            "localize": "datasets.localize",
            "invent": "datasets.invent",
        }
        if operation not in methods:
            raise ValueError(f"cannot estimate {operation!r}; choose from {sorted(methods)}")
        kwargs["estimate"] = True
        response = self._call(operation, methods[operation], args, kwargs, estimate=True)
        return self._extract(response)["estimate"] if not self.dry_run else None

    # ------------------------------------------------------------------ datasets

    def create_dataset(self, source: Mapping[str, Any], note: str = "") -> Any:
        return self._call(
            "dataset_create", "datasets.create", (), {"source": dict(source)}, note=note
        )

    def upload_file(self, path: str | os.PathLike[str], **kwargs: Any) -> Any:
        return self._call(
            "dataset_upload",
            "datasets.upload_file",
            (os.fspath(path),),
            kwargs,
            note=Path(path).name,
        )

    def get_status(self, dataset_id: str) -> Any:
        return self._call("dataset_status", "datasets.get_status", (dataset_id,))

    def wait_for_dataset(self, dataset_id: str, *, timeout: float = 3600.0) -> Any:
        return self._call(
            "dataset_wait",
            "datasets.wait_for_completion",
            (dataset_id,),
            {"timeout": timeout},
            note=dataset_id,
        )

    def get_dataset(self, dataset_id: str) -> Any:
        return self._call("dataset_get", "datasets.get", (dataset_id,))

    def get_evaluation(self, dataset_id: str) -> Any:
        return self._call("dataset_evaluation", "datasets.get_evaluation", (dataset_id,))

    def adapt(
        self, dataset_id: str, *, estimate: bool = False, note: str = "", **kwargs: Any
    ) -> Any:
        """datasets.adapt. With estimate=True nothing runs and nothing is billed."""
        if estimate:
            kwargs["estimate"] = True
        return self._call(
            "adapt", "datasets.adapt", (dataset_id,), kwargs, estimate=estimate, note=note
        )

    def augment(
        self, dataset_id: str, *, estimate: bool = False, note: str = "", **kwargs: Any
    ) -> Any:
        if estimate:
            kwargs["estimate"] = True
        return self._call(
            "augment", "datasets.augment", (dataset_id,), kwargs, estimate=estimate, note=note
        )

    def translate(
        self, dataset_id: str, *, estimate: bool = False, note: str = "", **kwargs: Any
    ) -> Any:
        if estimate:
            kwargs["estimate"] = True
        return self._call(
            "translate", "datasets.translate", (dataset_id,), kwargs, estimate=estimate, note=note
        )

    def localize(
        self, dataset_id: str, *, estimate: bool = False, note: str = "", **kwargs: Any
    ) -> Any:
        if estimate:
            kwargs["estimate"] = True
        return self._call(
            "localize", "datasets.localize", (dataset_id,), kwargs, estimate=estimate, note=note
        )

    def invent(self, *, estimate: bool = False, note: str = "", **kwargs: Any) -> Any:
        if estimate:
            kwargs["estimate"] = True
        return self._call("invent", "datasets.invent", (), kwargs, estimate=estimate, note=note)

    def get_preprocessing_credits(self, dataset_id: str, **kwargs: Any) -> Any:
        """Forge-style document extraction quote (also reports the team's available credits)."""
        return self._call(
            "preprocessing_quote", "datasets.get_preprocessing_credits", (dataset_id,), kwargs
        )

    def launch_preprocessing(self, dataset_id: str, **kwargs: Any) -> Any:
        return self._call(
            "preprocessing_launch", "datasets.launch_preprocessing", (dataset_id,), kwargs
        )

    def download_dataset(
        self, dataset_id: str, dest: str | os.PathLike[str], file_format: str = "jsonl"
    ) -> Path:
        """Download processed rows to `dest` (jsonl by default). Costs no credits."""
        out = Path(dest)
        if self.dry_run:
            self._call(
                "dataset_download", "datasets.download", (dataset_id,), {"file_format": file_format}
            )
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        response = self._call(
            "dataset_download",
            "datasets.download",
            (dataset_id,),
            {"file_format": file_format},
            note=f"-> {out.name}",
        )
        response.write_to_file(out)
        return out

    # ------------------------------------------------------------------ autoscientist

    def list_models(self) -> Any:
        return self._call("autoscientist_models", "autoscientist.list_models")

    def recommend_hyperparams(self, dataset_id: str, **kwargs: Any) -> Any:
        return self._call(
            "autoscientist_recommend",
            "autoscientist.recommend_hyperparams",
            (),
            {"dataset_id": dataset_id, **kwargs},
        )

    def autoscientist_create(self, dataset_id: str, note: str = "", **kwargs: Any) -> Any:
        """Start an AutoScientist run. There is no estimate flag: see docs/ADAPTION_API.md."""
        return self._call(
            "autoscientist_create",
            "autoscientist.create",
            (),
            {"dataset_id": dataset_id, **kwargs},
            note=note,
        )

    def autoscientist_get(self, run_id: str) -> Any:
        return self._call("autoscientist_get", "autoscientist.get", (run_id,))

    def autoscientist_wait(self, run_id: str, *, timeout: float = 14400.0) -> Any:
        return self._call(
            "autoscientist_wait",
            "autoscientist.wait_for_completion",
            (run_id,),
            {"timeout": timeout},
        )

    def autoscientist_cancel(self, run_id: str) -> Any:
        return self._call("autoscientist_cancel", "autoscientist.cancel", (run_id,))

    def autoscientist_download(self, run_id: str, dest: str | os.PathLike[str]) -> Path:
        """Stream the best checkpoint (.tgz) to `dest`. Costs no credits."""
        out = Path(dest)
        if self.dry_run:
            self._call("autoscientist_download", "autoscientist.download", (run_id,))
            return out
        out.parent.mkdir(parents=True, exist_ok=True)

        def send() -> None:
            with self.sdk.autoscientist.with_streaming_response.download(run_id) as response:
                response.stream_to_file(out)

        request = {"method": "autoscientist.with_streaming_response.download", "args": [run_id]}
        try:
            _, attempts = self._with_retry("autoscientist_download", send)
        except Exception as exc:
            self.ledger.record(
                "autoscientist_download",
                run_id=run_id,
                note=f"FAILED {type(exc).__name__}: {str(exc)[:200]}",
            )
            self.ledger.record_payload("autoscientist_download", request, None, error=str(exc))
            raise
        self.ledger.record(
            "autoscientist_download",
            run_id=run_id,
            note=_join_note(f"-> {out.name}", f"attempts={attempts}" if attempts > 1 else ""),
        )
        self.ledger.record_payload("autoscientist_download", request, {"path": str(out)})
        return out

    # ------------------------------------------------------------------ balance

    def snapshot_balance(self, dataset_id: str, note: str = "") -> float | None:
        """Record the team's available credits in the ledger and return them.

        Uses datasets.get_preprocessing_credits, the only documented read of the balance for a
        non-invent call (UNVERIFIED for non-document datasets). Actual spend of a step is the
        difference between two consecutive snapshots.
        """
        response = self._call(
            "balance_snapshot",
            "datasets.get_preprocessing_credits",
            (dataset_id,),
            note=note,
        )
        if self.dry_run:
            return None
        return self._extract(response)["balance"]


def _join_note(*parts: str) -> str:
    return "; ".join(p for p in parts if p)
