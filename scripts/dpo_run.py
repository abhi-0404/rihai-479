"""DPO run on Adaption (owner approved 2026-11-27): upload the preference pairs, launch, wait.

Steps (`uv run --offline python scripts/dpo_run.py <step>`; state in runs/dpo_run_state.json, so a
step can be resumed and nothing is uploaded or launched twice):
  upload   free: raw upload of data/dpo/dpo_adaption.jsonl (prompt, chosen, rejected)
  launch   AutoScientist alignment run on Qwen3.5-4B (SFT on chosen, then DPO; not billed now)
  status   print the run status (free)
  wait     wait for the run, check it really trained as alignment, download the best adapter to
           runs/autoscientist/dpo_qwen35_4b/best.tgz
  upload_rpo / launch_rpo / status_rpo / wait_rpo
           a second alignment run on the same dataset with rpo_alpha (DPO loss plus the
           likelihood of the chosen JSON), added 2026-11-28 after the first run's iteration 1
           showed win rate 0.04 with alignment_dpo_fraction 1. Adapter to
           runs/autoscientist/dpo_rpo_qwen35_4b/best.tgz; state keys rpo_*.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rihai.adaption.client import AdaptionClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dpo" / "dpo_adaption.jsonl"
STATE = ROOT / "runs" / "dpo_run_state.json"
OUT = ROOT / "runs" / "autoscientist" / "dpo_qwen35_4b"
MODEL = "Qwen/Qwen3.5-4B"
MAX_ITERATIONS = 3
OUT_RPO = ROOT / "runs" / "autoscientist" / "dpo_rpo_qwen35_4b"
RPO_HYPERPARAMS = {"rpo_alpha": 1.0, "dpo_beta": 0.1}
MAPPING = {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"}


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def _save(**kw) -> None:
    s = _state()
    s.update(kw)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")


def _attr(obj, *names):
    for n in names:
        v = obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)
        if v is not None:
            return v
    return None


def upload(ac: AdaptionClient) -> None:
    if _state().get("dataset_id"):
        print("already uploaded:", _state()["dataset_id"])
        return
    up = ac.upload_file(DATA, name="rihai-dpo-pairs-22k", processing_mode="raw",
                        column_mapping=MAPPING)
    ds = _attr(up, "dataset_id", "id")
    _save(dataset_id=ds)
    st = ac.wait_for_dataset(ds, timeout=1800)
    _save(dataset_status=_attr(st, "status"), dataset_rows=_attr(st, "row_count"))
    print("dataset", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))


def launch(ac: AdaptionClient) -> None:
    s = _state()
    if s.get("run_id"):
        raise SystemExit(f"already launched: {s['run_id']}")
    run = ac.autoscientist_create(
        s["dataset_id"], model=MODEL, training_method="alignment",
        max_iterations=MAX_ITERATIONS, note="DPO on 22k rule-built pairs, Qwen3.5-4B",
    )
    run_id = _attr(run, "id", "run_id")
    _save(run_id=run_id, launched_method=_attr(run, "training_method"))
    print("launched", run_id, "status:", _attr(run, "status"),
          "training_method:", _attr(run, "training_method"))


def status(ac: AdaptionClient) -> None:
    r = ac.autoscientist_get(_state()["run_id"])
    print(_attr(r, "status"), "method:", _attr(r, "training_method"),
          "iterations:", _attr(r, "iterations_completed"),
          "best win rate:", _attr(r, "best_win_rate"), "error:", _attr(r, "error"))


def wait(ac: AdaptionClient) -> None:
    run_id = _state()["run_id"]
    final = ac.autoscientist_wait(run_id, timeout=24 * 3600)
    method = _attr(final, "training_method")
    _save(final_status=_attr(final, "status"), final_method=method,
          best_win_rate=_attr(final, "best_win_rate"))
    print("final:", _attr(final, "status"), "method:", method,
          "best win rate:", _attr(final, "best_win_rate"), "error:", _attr(final, "error"))
    if _attr(final, "status") != "succeeded":
        raise SystemExit("run did not succeed")
    path = ac.autoscientist_download(run_id, OUT / "best.tgz")
    _save(adapter=str(path))
    print("downloaded:", path)


def upload_rpo(ac: AdaptionClient) -> None:
    """A second copy of the same file: the platform allows one training run per dataset."""
    if _state().get("rpo_dataset_id"):
        print("already uploaded:", _state()["rpo_dataset_id"])
        return
    up = ac.upload_file(DATA, name="rihai-dpo-pairs-22k-rpo", processing_mode="raw",
                        column_mapping=MAPPING)
    ds = _attr(up, "dataset_id", "id")
    _save(rpo_dataset_id=ds)
    st = ac.wait_for_dataset(ds, timeout=1800)
    print("dataset", ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))


def launch_rpo(ac: AdaptionClient) -> None:
    s = _state()
    if s.get("rpo_run_id"):
        raise SystemExit(f"already launched: {s['rpo_run_id']}")
    run = ac.autoscientist_create(
        s["rpo_dataset_id"], model=MODEL, training_method="alignment", max_iterations=2,
        hyperparams=RPO_HYPERPARAMS, note="DPO + RPO (rpo_alpha 1.0) on 22k pairs, Qwen3.5-4B",
    )
    run_id = _attr(run, "id", "run_id")
    _save(rpo_run_id=run_id, rpo_launched_method=_attr(run, "training_method"))
    print("launched", run_id, "status:", _attr(run, "status"),
          "training_method:", _attr(run, "training_method"))


def status_rpo(ac: AdaptionClient) -> None:
    r = ac.autoscientist_get(_state()["rpo_run_id"])
    print(_attr(r, "status"), "method:", _attr(r, "training_method"),
          "iterations:", _attr(r, "iterations_completed"),
          "best win rate:", _attr(r, "best_win_rate"), "error:", _attr(r, "error"))


def wait_rpo(ac: AdaptionClient) -> None:
    run_id = _state()["rpo_run_id"]
    final = ac.autoscientist_wait(run_id, timeout=24 * 3600)
    _save(rpo_final_status=_attr(final, "status"), rpo_best_win_rate=_attr(final, "best_win_rate"))
    print("final:", _attr(final, "status"), "method:", _attr(final, "training_method"),
          "best win rate:", _attr(final, "best_win_rate"), "error:", _attr(final, "error"))
    if _attr(final, "status") != "succeeded":
        raise SystemExit("run did not succeed")
    path = ac.autoscientist_download(run_id, OUT_RPO / "best.tgz")
    _save(rpo_adapter=str(path))
    print("downloaded:", path)


def main() -> None:
    steps = {"upload": upload, "launch": launch, "status": status, "wait": wait,
             "upload_rpo": upload_rpo, "launch_rpo": launch_rpo, "status_rpo": status_rpo,
             "wait_rpo": wait_rpo}
    cmd = (sys.argv[1:] or [""])[0]
    if cmd not in steps:
        raise SystemExit(f"unknown step {cmd!r}; one of {list(steps)}")
    steps[cmd](AdaptionClient())


if __name__ == "__main__":
    main()
