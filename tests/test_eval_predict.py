"""rihai.eval.predict: backends, runner, decoding config, prompts, regex baseline, CLI."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from typer.testing import CliRunner

from rihai.cli import app
from rihai.eval import predict, prompts
from rihai.eval.parse import parse_model_output
from rihai.eval.regex_baseline import classify_dates, extract_output, run_regex_baseline
from rihai.eval.score import read_jsonl, score_rows, write_jsonl
from rihai.gen.prompt import INSTRUCTION
from tests.eval_fixtures import bench_rows, gold_preds

# --------------------------------------------------------------------------- decoding config


def test_decoding_yaml_is_fixed_as_specified():
    d = predict.load_decoding()
    assert d["temperature"] == 0.0 and d["max_tokens"] == 400 and d["enable_thinking"] is False


def test_decoding_falls_back_when_file_missing(tmp_path):
    d = predict.load_decoding(tmp_path / "nope.yaml")
    assert d == {"temperature": 0.0, "max_tokens": 400, "enable_thinking": False}


# --------------------------------------------------------------------------- test backends


def test_echo_backend_through_runner_scores_100(tmp_path):
    rows = bench_rows(40, 11)
    out = tmp_path / "pred.jsonl"
    preds = predict.run_predictions(rows, predict.EchoGoldBackend(rows), out, batch_size=7)
    assert preds == gold_preds(rows) and read_jsonl(out) == preds
    summary, _ = score_rows(rows, preds)
    assert summary["R"]["status_accuracy"] == 1.0


def test_runner_resumes_and_limits(tmp_path):
    rows = bench_rows(20, 11)
    out = tmp_path / "pred.jsonl"
    calls: list[int] = []

    class Counting:
        def generate(self, prompts_):
            calls.append(len(prompts_))
            return ["x"] * len(prompts_)

    predict.run_predictions(rows, Counting(), out, batch_size=5, limit=10)
    assert sum(calls) == 10 and len(read_jsonl(out)) == 10
    predict.run_predictions(rows, Counting(), out, batch_size=5)
    assert sum(calls) == 20  # only the 10 missing ids were generated
    assert len(read_jsonl(out)) == 20


def test_runner_rejects_wrong_output_count():
    class Short:
        def generate(self, prompts_):
            return []

    with pytest.raises(predict.BackendError):
        predict.run_predictions(bench_rows(3, 11), Short())


def test_random_backend_is_seeded_and_mixes_valid_and_invalid():
    prompts_ = ["p"] * 60
    a = predict.RandomBackend(1).generate(prompts_)
    assert a == predict.RandomBackend(1).generate(prompts_)
    assert a != predict.RandomBackend(2).generate(prompts_)
    parsed = [parse_model_output(raw) for raw in a]
    assert any(out is not None for out, _ in parsed)
    assert any(err is not None for _, err in parsed)
    assert isinstance(predict.RandomBackend(), predict.Backend)


# --------------------------------------------------------------------------- HTTP backend


class _Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(
            {"path": self.path, "body": body, "auth": self.headers.get("Authorization")}
        )
        if self.path.endswith("/responses"):
            reply = {
                "output": [{"content": [{"type": "output_text", "text": "R:" + body["input"]}]}]
            }
        else:
            reply = {"choices": [{"message": {"content": "C:" + body["messages"][0]["content"]}}]}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    _Handler.seen = []
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def test_openai_compat_chat_payload_and_parallel_order(server):
    backend = predict.OpenAICompatBackend(base_url=server, model="m", api_key="k", workers=3)
    out = backend.generate([f"prompt {i}" for i in range(6)])
    assert out == [f"C:prompt {i}" for i in range(6)]
    sent = _Handler.seen[0]
    assert sent["path"] == "/v1/chat/completions" and sent["auth"] == "Bearer k"
    body = sent["body"]
    assert body["temperature"] == 0.0 and body["max_tokens"] == 400
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0]["role"] == "user" and body["model"] == "m"


def test_openai_compat_responses_api(server):
    backend = predict.OpenAICompatBackend(base_url=server, api="responses")
    assert backend.generate(["hello"]) == ["R:hello"]
    body = _Handler.seen[0]["body"]
    assert _Handler.seen[0]["path"] == "/v1/responses"
    assert body["input"] == "hello" and body["max_output_tokens"] == 400


def test_openai_compat_failure_raises_backend_error(monkeypatch):
    monkeypatch.setattr(predict.time, "sleep", lambda s: None)
    backend = predict.OpenAICompatBackend(base_url="http://127.0.0.1:9/v1", retries=2, timeout=2)
    with pytest.raises(predict.BackendError):
        backend.generate(["x"])


def test_bad_api_name():
    with pytest.raises(ValueError):
        predict.OpenAICompatBackend(api="nope").generate(["x"])


# --------------------------------------------------------------------------- prompts


def test_prompt_arms():
    note = "Arrested 1 Jan 2025 under BNS 303(2)."
    zero = prompts.zero_shot(note)
    few = prompts.few_shot(note)
    rule = prompts.rule_in_prompt(note)
    for text in (zero, few, rule):
        assert text.startswith(INSTRUCTION) and text.rstrip().endswith("JSON:")
        assert f"Case note:\n{note}" in text
    assert few.count("Case note:") == 6 and few.count('"status"') >= 5
    assert "one-third" in rule and "BNS maximum imprisonment" in rule and "303(2)=3" in rule
    assert prompts.build_arm_prompt("zero_shot", note) == zero
    with pytest.raises(ValueError):
        prompts.build_arm_prompt("nope", note)


def test_fewshot_examples_cover_all_classes_and_are_valid_gold():
    shots = prompts.fewshot_examples()
    assert len(shots) == 5
    assert {s["status"] for s in shots} == {
        "ELIGIBLE_NOW",
        "ELIGIBLE_ON_DATE",
        "EXCLUDED_LIFE_OR_DEATH",
        "EXCLUDED_MULTIPLE_CASES",
        "INSUFFICIENT_INFO",
    }
    for s in shots:
        out, err = parse_model_output(s["completion"])
        assert err is None and str(out.status) == s["status"]
    ids = {s["id"] for s in shots}
    assert all(i.startswith("train-") for i in ids)


# --------------------------------------------------------------------------- regex baseline


def test_regex_baseline_reads_a_plain_english_note():
    note = (
        "- Prisoner: Rajesh Ahirwar, s/o Raju Ahirwar, Agra\n- Arrested: 24th October 2020\n"
        "- Charge: IPC section 506(2)\n- First-time offender\n- No other case pending\n"
        "- FIR: 9th October 2020\n- Date today: 12/11/2026"
    )
    roles = classify_dates(note)
    assert str(roles["custody"]) == "2020-10-24"
    assert str(roles["fir"]) == "2020-10-09" and str(roles["today"]) == "2026-11-12"
    out = extract_output(note)
    assert out is not None
    assert str(out.custody_start) == "2020-10-24" and str(out.reference_date) == "2026-11-12"
    assert [(str(o.code), o.section) for o in out.offences] == [("IPC", "506(2)")]
    assert out.first_time_offender is True and out.other_pending_cases is False
    assert str(out.status) in ("ELIGIBLE_NOW", "ELIGIBLE_ON_DATE")


def test_regex_baseline_without_a_date_is_invalid():
    assert extract_output("Prisoner is in jail, no other facts.") is None


def test_regex_baseline_scores_well_on_clean_templates_and_is_not_the_gold():
    rows = bench_rows(150, 11, distractor_rate=0.0)
    preds = run_regex_baseline(rows)
    summary, _ = score_rows(rows, preds)
    assert summary["R"]["status_accuracy"] > 0.85 and summary["R"]["status_accuracy"] < 1.0
    assert summary["R"]["status_accuracy"] == summary["P"]["status_accuracy"]
    assert summary["E"]["micro_f1"] > 0.9


def test_distractor_facts_make_the_regex_baseline_worse():
    clean = bench_rows(300, 11, distractor_rate=0.0)
    hard = bench_rows(300, 11, distractor_rate=1.0)
    assert [r["record"] for r in clean] == [r["record"] for r in hard]  # same facts, same gold
    assert [r["completion"] for r in clean] == [r["completion"] for r in hard]
    acc_clean = score_rows(clean, run_regex_baseline(clean))[0]["R"]["status_accuracy"]
    acc_hard = score_rows(hard, run_regex_baseline(hard))[0]["R"]["status_accuracy"]
    assert acc_hard < acc_clean - 0.05


# --------------------------------------------------------------------------- CLI


def test_cli_score_compare_regex(tmp_path):
    rows = bench_rows(60, 11)
    bench = write_jsonl(tmp_path / "bench.jsonl", rows)
    good = write_jsonl(tmp_path / "good.jsonl", gold_preds(rows))
    runner = CliRunner()

    res = runner.invoke(app, ["eval", "score", "--bench", str(bench), "--pred", str(good)])
    assert res.exit_code == 0, res.output
    assert "status_acc=1.000" in res.output
    assert (tmp_path / "good_scores" / "scores.json").exists()
    assert (tmp_path / "good_scores" / "per_item.jsonl").exists()

    regex = tmp_path / "regex.jsonl"
    res = runner.invoke(app, ["eval", "regex", "--bench", str(bench), "--out", str(regex)])
    assert res.exit_code == 0, res.output
    assert len(read_jsonl(regex)) == 60

    res = runner.invoke(
        app,
        ["eval", "compare", str(good), str(regex), "--bench", str(bench), "--protocol", "R",
         "--n-boot", "300"],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "McNemar" in res.output and "95% CI" in res.output
