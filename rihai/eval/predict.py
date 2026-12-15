"""Backend-agnostic prediction runner.

A `Backend` turns prompts into raw completions. The runner feeds a bench file through a backend
and writes `{id, raw}` rows for rihai.eval.score. Backends here need no torch:

  EchoGoldBackend      returns the gold completion for a known prompt (scorer tests, 100% by design)
  RandomBackend        seeded noise: valid-looking, wrong, truncated and think-wrapped outputs
  OpenAICompatBackend  any OpenAI-compatible server (llama.cpp server, vLLM, Adaption) over stdlib
                       urllib, fixed decoding from configs/eval/decoding.yaml

The Hugging Face transformers backend lives only in notebooks/kaggle_01_baselines.py (no torch on
the laptop).
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml

from rihai.eval.score import read_jsonl, write_jsonl

DEFAULT_DECODING_PATH = Path(__file__).resolve().parents[2] / "configs" / "eval" / "decoding.yaml"
_FALLBACK_DECODING = {"temperature": 0.0, "max_tokens": 400, "enable_thinking": False}


def load_decoding(path: str | Path | None = None) -> dict[str, Any]:
    """Decoding settings from configs/eval/decoding.yaml (defaults if the file is absent)."""
    source = Path(path) if path is not None else DEFAULT_DECODING_PATH
    if not source.exists():
        return dict(_FALLBACK_DECODING)
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    return {**_FALLBACK_DECODING, **data}


@runtime_checkable
class Backend(Protocol):
    def generate(self, prompts: Sequence[str]) -> list[str]:
        """One raw completion per prompt, in order."""
        ...


# --------------------------------------------------------------------------- test backends


class EchoGoldBackend:
    """Returns the gold completion of each bench row, looked up by prompt."""

    def __init__(self, bench_rows: Sequence[dict[str, Any]]):
        self._by_prompt = {row["prompt"]: row["completion"] for row in bench_rows}

    def generate(self, prompts: Sequence[str]) -> list[str]:
        return [self._by_prompt[p] for p in prompts]


class RandomBackend:
    """Seeded garbage for tests and smoke runs: a random mix of valid-shaped but random JSON,
    think-wrapped JSON, code-fenced JSON, truncated JSON and prose."""

    STATUSES = (
        "ELIGIBLE_NOW",
        "ELIGIBLE_ON_DATE",
        "EXCLUDED_LIFE_OR_DEATH",
        "EXCLUDED_MULTIPLE_CASES",
        "INSUFFICIENT_INFO",
    )

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def _json(self) -> str:
        rng = self._rng
        status = rng.choice(self.STATUSES)
        eligible = status in ("ELIGIBLE_NOW", "ELIGIBLE_ON_DATE")
        data = {
            "offences": [
                {
                    "code": rng.choice(["BNS", "IPC"]),
                    "section": str(rng.randint(100, 400)),
                    "max_years": rng.choice([1, 3, 5, 7, 10]),
                    "life_or_death": False,
                }
            ],
            "custody_start": (
                f"20{rng.randint(20, 26)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            ),
            "reference_date": "2026-12-10",
            "first_time_offender": rng.choice([True, False, None]),
            "other_pending_cases": rng.choice([True, False, None]),
            "missing_facts": [],
            "status": status,
            "eligible_from": "2026-01-01" if eligible else None,
        }
        return json.dumps(data)

    def generate(self, prompts: Sequence[str]) -> list[str]:
        outputs = []
        for _ in prompts:
            kind = self._rng.choice(["plain", "think", "fence", "truncated", "prose"])
            body = self._json()
            if kind == "think":
                body = f"<think>\nreasoning here\n</think>\n\n{body}"
            elif kind == "fence":
                body = f"```json\n{body}\n```"
            elif kind == "truncated":
                body = body[: self._rng.randint(5, max(6, len(body) - 5))]
            elif kind == "prose":
                body = "I cannot determine this from the note."
            outputs.append(body)
        return outputs


# --------------------------------------------------------------------------- HTTP backend


class BackendError(RuntimeError):
    pass


@dataclass
class OpenAICompatBackend:
    """OpenAI-compatible endpoint over stdlib urllib.

    api="chat"       POST {base_url}/chat/completions (llama.cpp server, vLLM, most hosts). Thinking
                     is switched off with chat_template_kwargs={"enable_thinking": false}.
    api="responses"  POST {base_url}/responses (OpenAI Responses API shape).
    Decoding comes from configs/eval/decoding.yaml. Failed requests are retried with backoff; a
    prompt that still fails raises BackendError (the run stops instead of scoring blanks as model
    errors).
    """

    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "default"
    api: str = "chat"
    api_key: str | None = None
    decoding: dict[str, Any] = field(default_factory=load_decoding)
    timeout: float = 300.0
    retries: int = 3
    workers: int = 1
    extra_body: dict[str, Any] = field(default_factory=dict)

    def _payload(self, prompt: str) -> tuple[str, dict[str, Any]]:
        d = self.decoding
        if self.api == "chat":
            body: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": d["temperature"],
                "max_tokens": d["max_tokens"],
                "chat_template_kwargs": {"enable_thinking": bool(d["enable_thinking"])},
            }
            if "seed" in d:
                body["seed"] = d["seed"]
            path = "/chat/completions"
        elif self.api == "responses":
            body = {
                "model": self.model,
                "input": prompt,
                "temperature": d["temperature"],
                "max_output_tokens": d["max_tokens"],
            }
            path = "/responses"
        else:
            raise ValueError("api must be 'chat' or 'responses'")
        body.update(self.extra_body)
        return self.base_url.rstrip("/") + path, body

    @staticmethod
    def _text_of(api: str, reply: dict[str, Any]) -> str:
        if api == "chat":
            return reply["choices"][0]["message"].get("content") or ""
        if isinstance(reply.get("output_text"), str):
            return reply["output_text"]
        parts = []
        for item in reply.get("output", []):
            for chunk in item.get("content", []):
                if chunk.get("type") in ("output_text", "text"):
                    parts.append(chunk.get("text", ""))
        return "".join(parts)

    def _one(self, prompt: str) -> str:
        url, body = self._payload(prompt)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode("utf-8")
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                request = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return self._text_of(self.api, json.loads(response.read().decode("utf-8")))
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
                last = exc
                time.sleep(min(2.0**attempt, 10.0))
        raise BackendError(f"request to {url} failed after {self.retries} tries: {last}")

    def generate(self, prompts: Sequence[str]) -> list[str]:
        if self.workers <= 1:
            return [self._one(p) for p in prompts]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._one, prompts))


# --------------------------------------------------------------------------- runner


def run_predictions(
    bench_rows: Sequence[dict[str, Any]],
    backend: Backend,
    out_path: str | Path | None = None,
    batch_size: int = 8,
    prompt_fn: Callable[[dict[str, Any]], str] | None = None,
    resume: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Run `backend` over bench rows and return (and optionally write) `{id, raw}` rows.

    prompt_fn maps a bench row to the model input (default: the row's own `prompt`). With resume,
    ids already present in out_path are kept and not regenerated, so an interrupted run continues.
    """
    rows = list(bench_rows)[:limit] if limit else list(bench_rows)
    done: dict[str, str] = {}
    if resume and out_path is not None and Path(out_path).exists():
        done = {r["id"]: r["raw"] for r in read_jsonl(out_path)}
    get_prompt = prompt_fn or (lambda row: row["prompt"])
    todo = [row for row in rows if row["id"] not in done]
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        raws = backend.generate([get_prompt(row) for row in batch])
        if len(raws) != len(batch):
            raise BackendError(f"backend returned {len(raws)} outputs for {len(batch)} prompts")
        for row, raw in zip(batch, raws, strict=True):
            done[row["id"]] = raw
        if out_path is not None:
            write_jsonl(
                out_path, ({"id": r["id"], "raw": done[r["id"]]} for r in rows if r["id"] in done)
            )
    results = [{"id": r["id"], "raw": done[r["id"]]} for r in rows]
    if out_path is not None:
        write_jsonl(out_path, results)
    return results
