"""Tests for rihai.adaption (client + ledger). No network, no real SDK client is ever created."""

from __future__ import annotations

import csv
import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from rihai.adaption.client import AdaptionClient, DryRunResult, MissingApiKeyError, load_env_file
from rihai.adaption.ledger import FIELDS, Ledger, redact

FAKE_KEY = "pt_live_SUPERSECRETKEY1234567890"


class StatusError(Exception):
    def __init__(self, status_code: int, message: str = "boom") -> None:
        super().__init__(message)
        self.status_code = status_code


class FakeSDK:
    """Records calls; `datasets.adapt` etc. are scripted per test."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.script: dict[str, list[Any]] = {}
        self.datasets = SimpleNamespace(
            adapt=self._make("datasets.adapt"),
            augment=self._make("datasets.augment"),
            translate=self._make("datasets.translate"),
            invent=self._make("datasets.invent"),
            get_preprocessing_credits=self._make("datasets.get_preprocessing_credits"),
        )
        self.autoscientist = SimpleNamespace(create=self._make("autoscientist.create"))

    def _make(self, name: str):
        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args, kwargs))
            queue = self.script.get(name)
            if not queue:
                return SimpleNamespace()
            item = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(item, Exception):
                raise item
            return item

        return call


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "credits.csv")


@pytest.fixture
def sdk():
    return FakeSDK()


def make_client(ledger, sdk=None, **kw):
    kw.setdefault("api_key", FAKE_KEY)
    kw.setdefault("env_path", ledger.csv_path.parent / "no.env")
    kw.setdefault("sleep", lambda _s: None)
    return AdaptionClient(ledger=ledger, sdk=sdk, **kw)


def read_rows(ledger):
    with ledger.csv_path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- ledger


def test_ledger_writes_header_and_rows(ledger):
    ledger.record(
        "adapt", run_id="r1", estimate_credits=12.5, tokens=900, balance_after=1237.5, note="x"
    )
    ledger.record("adapt", run_id="r2", actual_credits=3)
    raw = ledger.csv_path.read_text(encoding="utf-8").splitlines()
    assert raw[0] == ",".join(FIELDS)
    rows = read_rows(ledger)
    assert len(rows) == 2
    assert rows[0]["operation"] == "adapt"
    assert rows[0]["run_id"] == "r1"
    assert rows[0]["estimate_credits"] == "12.5"
    assert rows[0]["tokens"] == "900"
    assert rows[0]["balance_after"] == "1237.5"
    assert rows[0]["actual_credits"] == ""
    assert rows[1]["actual_credits"] == "3"
    assert rows[0]["timestamp"].endswith("+00:00")


def test_ledger_header_written_once_and_appends(tmp_path):
    path = tmp_path / "sub" / "credits.csv"
    Ledger(path).record("a")
    Ledger(path).record("b")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines.count(",".join(FIELDS)) == 1
    assert len(lines) == 3


def test_ledger_scrubs_key_from_note(ledger):
    ledger.set_secret(FAKE_KEY)
    ledger.record("adapt", note=f"header Bearer {FAKE_KEY} leaked")
    ledger.record("adapt", note="other pt_live_ANOTHERKEYVALUE99")
    text = ledger.csv_path.read_text(encoding="utf-8")
    assert FAKE_KEY not in text
    assert "ANOTHERKEYVALUE99" not in text
    assert "[REDACTED]" in text


def test_ledger_last_balance_and_totals(ledger):
    ledger.record("adapt_estimate", estimate_credits=50)
    ledger.record("adapt", estimate_credits=50, actual_credits=48, balance_after=1200)
    ledger.record("balance_snapshot", balance_after=1150)
    assert ledger.last_balance() == 1150
    totals = ledger.totals()
    assert totals["estimated_spend"] == 50
    assert totals["actual_credits"] == 48


# ---------------------------------------------------------------- client: ledger rows


def test_estimate_helper_logs_row_and_returns_credits(ledger, sdk):
    sdk.script["datasets.adapt"] = [
        SimpleNamespace(estimated_credits_consumed=42.0, estimated_minutes=5.0, run_id=None)
    ]
    client = make_client(ledger, sdk)
    credits = client.estimate("adapt", "ds_1", column_mapping={"prompt": "p", "completion": "c"})
    assert credits == 42.0
    name, args, kwargs = sdk.calls[0]
    assert (name, args) == ("datasets.adapt", ("ds_1",))
    assert kwargs["estimate"] is True
    assert "idempotency_key" not in kwargs.get("job_specification", {})
    row = read_rows(ledger)[0]
    assert row["operation"] == "adapt_estimate"
    assert row["estimate_credits"] == "42"
    assert row["run_id"] == "ds_1"  # estimates have no run id, dataset id is logged instead


def test_real_adapt_injects_idempotency_key_and_logs_run(ledger, sdk):
    sdk.script["datasets.adapt"] = [
        SimpleNamespace(run_id="run_9", estimated_credits_consumed=10.0)
    ]
    client = make_client(ledger, sdk)
    client.adapt("ds_1", column_mapping={"prompt": "p"}, job_specification={"max_rows": 500})
    kwargs = sdk.calls[0][2]
    assert kwargs["job_specification"]["max_rows"] == 500
    assert len(kwargs["job_specification"]["idempotency_key"]) == 32
    row = read_rows(ledger)[0]
    assert row["operation"] == "adapt"
    assert row["run_id"] == "run_9"
    assert row["estimate_credits"] == "10"


def test_tokens_and_balance_captured_when_present(ledger, sdk):
    sdk.script["datasets.invent"] = [
        SimpleNamespace(
            id="ds_inv",
            estimated_credits=30.0,
            available_credits=1000.0,
            usage=SimpleNamespace(total_tokens=1234),
        )
    ]
    client = make_client(ledger, sdk)
    client.invent(dataset_prompt="x", rows=200)
    row = read_rows(ledger)[0]
    assert row["tokens"] == "1234"
    assert row["balance_after"] == "1000"
    assert row["run_id"] == "ds_inv"


def test_failed_call_is_logged_and_reraised(ledger, sdk):
    sdk.script["datasets.translate"] = [StatusError(400, "bad language")]
    client = make_client(ledger, sdk)
    with pytest.raises(StatusError):
        client.translate("ds_1", sample_rate=0.5, languages=["xx"])
    assert len(sdk.calls) == 1  # 400 is not retried
    row = read_rows(ledger)[0]
    assert row["operation"] == "translate"
    assert "FAILED" in row["note"]


# ---------------------------------------------------------------- retries


def test_retries_transient_errors_then_succeeds_with_same_idempotency_key(ledger, sdk):
    sleeps: list[float] = []
    sdk.script["datasets.augment"] = [
        StatusError(503),
        StatusError(429),
        SimpleNamespace(dataset_id="ds_aug", estimated_credits_consumed=7.0),
    ]
    client = make_client(ledger, sdk, sleep=sleeps.append, base_delay=1.0)
    client.augment("ds_1", domain_rows=100)
    assert len(sdk.calls) == 3
    keys = {c[2]["idempotency_key"] for c in sdk.calls}
    assert len(keys) == 1  # the same key on every attempt, so a retry cannot double bill
    assert len(sleeps) == 2
    assert sleeps[0] >= 1.0 and sleeps[1] >= 2.0  # exponential backoff
    row = read_rows(ledger)[0]
    assert "attempts=3" in row["note"]
    assert row["run_id"] == "ds_aug"


def test_gives_up_after_max_attempts(ledger, sdk):
    sdk.script["datasets.augment"] = [StatusError(500)]
    client = make_client(ledger, sdk, max_attempts=3)
    with pytest.raises(StatusError):
        client.augment("ds_1", domain_rows=1)
    assert len(sdk.calls) == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_does_not_retry_client_errors(ledger, sdk, status):
    sdk.script["datasets.adapt"] = [StatusError(status)]
    client = make_client(ledger, sdk)
    with pytest.raises(StatusError):
        client.adapt("ds_1", estimate=True)
    assert len(sdk.calls) == 1


def test_retries_connection_errors(ledger, sdk):
    sdk.script["datasets.adapt"] = [
        ConnectionError("reset"),
        SimpleNamespace(estimated_credits_consumed=1.0),
    ]
    client = make_client(ledger, sdk)
    client.adapt("ds_1", estimate=True)
    assert len(sdk.calls) == 2


# ---------------------------------------------------------------- dry run


def test_dry_run_sends_nothing_and_records_request(ledger, sdk):
    client = make_client(ledger, sdk, dry_run=True)
    result = client.adapt("ds_1", column_mapping={"prompt": "p"}, job_specification={"max_rows": 5})
    assert isinstance(result, DryRunResult)
    assert result.dry_run is True
    assert sdk.calls == []
    row = read_rows(ledger)[0]
    assert row["operation"] == "adapt"
    assert "dry_run" in row["note"]
    payload = json.loads(ledger.jsonl_path.read_text(encoding="utf-8").splitlines()[0])
    assert payload["dry_run"] is True
    assert payload["request"]["kwargs"]["column_mapping"] == {"prompt": "p"}


def test_dry_run_needs_no_key_and_never_builds_sdk(tmp_path, monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    ledger = Ledger(tmp_path / "c.csv")
    client = AdaptionClient(dry_run=True, ledger=ledger, env_path=tmp_path / "none.env")
    assert client.estimate("translate", "ds_1", sample_rate=0.1, languages=["hi"]) is None
    client.autoscientist_create("ds_1", model="m", max_iterations=2)
    client.invent(dataset_prompt="d", rows=200, estimate=True)
    ops = [r["operation"] for r in read_rows(ledger)]
    assert ops == ["translate_estimate", "autoscientist_create", "invent_estimate"]
    assert client._sdk is None


def test_dry_run_download_writes_no_file(ledger, sdk, tmp_path):
    client = make_client(ledger, sdk, dry_run=True)
    out = client.download_dataset("ds_1", tmp_path / "x" / "out.jsonl")
    assert not out.exists()
    assert sdk.calls == []


def test_missing_key_raises_without_network(tmp_path, monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    client = AdaptionClient(ledger=Ledger(tmp_path / "c.csv"), env_path=tmp_path / "none.env")
    with pytest.raises(MissingApiKeyError):
        client.adapt("ds_1", estimate=True)


# ---------------------------------------------------------------- key hygiene


def test_key_never_in_logs_csv_jsonl_or_repr(ledger, sdk, caplog):
    sdk.script["datasets.adapt"] = [
        StatusError(503, f"upstream said Authorization: Bearer {FAKE_KEY}"),
        SimpleNamespace(run_id="r1", estimated_credits_consumed=2.0),
    ]
    client = make_client(ledger, sdk)
    with caplog.at_level(logging.DEBUG, logger="rihai.adaption"):
        client.adapt(
            "ds_1", note=f"note carrying {FAKE_KEY}", brand_controls={"blueprint": f"x {FAKE_KEY}"}
        )
    with pytest.raises(StatusError):
        sdk.script["datasets.adapt"] = [StatusError(400, f"echo {FAKE_KEY}")]
        client.adapt("ds_1")
    blob = "\n".join(
        [
            ledger.csv_path.read_text(encoding="utf-8"),
            ledger.jsonl_path.read_text(encoding="utf-8"),
            caplog.text,
            repr(client),
            str(client),
        ]
    )
    assert FAKE_KEY not in blob
    assert "SUPERSECRETKEY" not in blob


def test_sanitize_redacts_secret_named_fields(ledger):
    ledger.set_secret(FAKE_KEY)
    ledger.record_payload("x", {"api_key": "abc", "nested": {"Authorization": "z", "ok": 1}})
    entry = json.loads(ledger.jsonl_path.read_text(encoding="utf-8"))
    assert entry["request"]["api_key"] == "[REDACTED]"
    assert entry["request"]["nested"]["Authorization"] == "[REDACTED]"
    assert entry["request"]["nested"]["ok"] == 1


def test_redact_helper():
    assert FAKE_KEY not in redact(f"a {FAKE_KEY} b", FAKE_KEY)
    assert redact("pt_test_abcdefgh1234") == "[REDACTED]"
    assert redact("plain text") == "plain text"


# ---------------------------------------------------------------- .env loading


def test_env_file_loaded_without_overriding(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\nADAPTION_API_KEY=pt_live_fromfile123456\nexport OTHER_X='quoted'\nEMPTY=\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    monkeypatch.delenv("OTHER_X", raising=False)
    loaded = load_env_file(env)
    assert set(loaded) == {"ADAPTION_API_KEY", "OTHER_X"}
    assert all(v == "set" for v in loaded.values())  # values are never returned
    import os

    assert os.environ["OTHER_X"] == "quoted"
    monkeypatch.setenv("ADAPTION_API_KEY", "already")
    load_env_file(env)
    assert os.environ["ADAPTION_API_KEY"] == "already"
    monkeypatch.delenv("OTHER_X", raising=False)
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
