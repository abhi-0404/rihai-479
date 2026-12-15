"""Week 1 AutoScientist smoke test preparation (free steps only unless `launch` is used).

Usage:
  uv run --offline python scripts/week1_train_probe.py upload      # raw-mode upload, free
  uv run --offline python scripts/week1_train_probe.py recommend   # recommended hyperparams, free
  uv run --offline python scripts/week1_train_probe.py launch      # BILLABLE: owner approval needed

The file is data/gen/train_adaption.jsonl (prompt = instruction + case note, completion = gold
JSON from the rule engine). Raw mode keeps the completion byte-identical (no Adaptive Data pass).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rihai.adaption.client import AdaptionClient

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "gen" / "train_adaption.jsonl"
STATE = ROOT / "runs" / "train_probe_state.json"
MODEL = "Qwen/Qwen3.5-2B"


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def _save(**kw) -> None:
    s = _state()
    s.update(kw)
    STATE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def upload(ac: AdaptionClient) -> None:
    up = ac.upload_file(
        TRAIN,
        name="rihai-train1k-raw",
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    ds = getattr(up, "dataset_id", None) or getattr(up, "id", None)
    _save(train_dataset_id=ds)
    st = ac.wait_for_dataset(ds, timeout=900)
    print("dataset_id:", ds, "status:", getattr(st, "status", None))
    print("rows:", getattr(st, "row_count", None))


def recommend(ac: AdaptionClient) -> None:
    ds = _state()["train_dataset_id"]
    hp = ac.recommend_hyperparams(ds, model=MODEL)
    print(hp)


def launch(ac: AdaptionClient) -> None:
    ds = _state()["train_dataset_id"]
    run = ac.autoscientist_create(
        ds,
        model=MODEL,
        training_method="instruction",
        max_iterations=1,
        note="week1 smoke run Qwen3.5-2B 1k template rows (cost + export test)",
    )
    run_id = getattr(run, "id", None)
    _save(smoke_run_id=run_id)
    print("run:", run)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "upload"
    ac = AdaptionClient()
    {"upload": upload, "recommend": recommend, "launch": launch}[cmd](ac)


if __name__ == "__main__":
    main()
