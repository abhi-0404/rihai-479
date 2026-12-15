"""Week 2 AutoScientist runs (Nov 29 - Dec 5). AutoScientist costs no credits at present.

Every run answers a question the entry needs:
  repeat_v2        v2 data, recipe pinned, again: is the messy3 gap run-to-run noise?
  repeat_template  template data, recipe pinned, again: the other half of that check
  narr_search      narrative data (scripts/narr_run.py), free AutoScientist search, 5 iterations:
                   the best model the narrative data can give
  narr_2b          narrative data, Qwen3.5-2B (edge model), free search

(The clean narrative comparison, recipe pinned, is `narr_run.py launch`.)

Usage: uv run --offline python scripts/week2_runs.py <launch|wait|status> [key]
State: runs/week2_state.json. A key never launches twice. One training run per dataset at a time
(409 TRAINING_LAUNCH_IN_FLIGHT), so the narrative variants upload their own copy of the file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import main_run as mr_main  # noqa: E402
from narr_run import TRAIN_NARR  # noqa: E402
from night_run import V2_RECIPE  # noqa: E402

from rihai.adaption.client import AdaptionClient  # noqa: E402

STATE = ROOT / "runs" / "week2_state.json"
ADAPTERS = ROOT / "runs" / "autoscientist"
_attr = mr_main._attr

# key -> (model, dataset source, pinned?, max iterations, adapter folder, note)
RUNS = {
    "repeat_v2": ("Qwen/Qwen3.5-4B", "main:final_v2_dataset_id", True, 1, "v2_repeat_qwen35_4b",
                  "repeat of v2 with the recipe pinned (noise check for the messy3 gap)"),
    "repeat_template": ("Qwen/Qwen3.5-4B", "main:template_dataset_id", True, 1,
                        "template_repeat_qwen35_4b",
                        "repeat of the template-only arm with the recipe pinned (noise check)"),
    "narr_search": ("Qwen/Qwen3.5-4B", "upload:narr_search", False, 5, "narr_search_qwen35_4b",
                    "narrative-direction rewrite data, free AutoScientist search"),
    "narr_2b": ("Qwen/Qwen3.5-2B", "upload:narr_2b", False, 5, "narr_qwen35_2b",
                "narrative-direction rewrite data, Qwen3.5-2B edge model"),
    "multi4": ("Qwen/Qwen3.5-4B", "file:multi4:data/week2/train_multi4.jsonl", True, 1,
               "multi4_qwen35_4b",
               "v2 data + 10,000 Adaption translations (bn, ta, te, gu), recipe pinned"),
    "v2inv": ("Qwen/Qwen3.5-4B", "file:v2inv:data/week2/train_v2inv.jsonl", True, 1,
              "v2inv_qwen35_4b", "v2 data + 4,018 Adaption-invented hard notes, recipe pinned"),
    # Repeats of v2inv (same file, own upload, recipe pinned): run-to-run noise check before
    # v2inv becomes the released model (messy3 moved 11-14 points between earlier repeats).
    "v2inv_r2": ("Qwen/Qwen3.5-4B", "file:v2inv_r2:data/week2/train_v2inv.jsonl", True, 1,
                 "v2inv_r2_qwen35_4b", "repeat 2 of v2inv, recipe pinned (noise check)"),
    "v2inv_r3": ("Qwen/Qwen3.5-4B", "file:v2inv_r3:data/week2/train_v2inv.jsonl", True, 1,
                 "v2inv_r3_qwen35_4b", "repeat 3 of v2inv, recipe pinned (noise check)"),
}


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def _save(**kw) -> None:
    STATE.write_text(json.dumps({**_state(), **kw}, indent=2), encoding="utf-8")


def _dataset(ac: AdaptionClient, source: str) -> str:
    kind, name = source.split(":", 1)
    if kind == "main":
        return json.loads((ROOT / "runs/main_run_state.json").read_text(encoding="utf-8-sig"))[name]
    key = f"{name}_dataset_id"
    if _state().get(key):
        return _state()[key]
    path = TRAIN_NARR
    if kind == "file":
        name, rel = name.split(":", 1)
        key, path = f"{name}_dataset_id", ROOT / rel
        if _state().get(key):
            return _state()[key]
    if not path.exists():
        raise SystemExit(f"{path} missing: build it first")
    up = ac.upload_file(path, name=f"rihai-train-{name}", processing_mode="raw",
                        column_mapping={"prompt": "prompt", "completion": "completion"})
    ds = _attr(up, "dataset_id", "id")
    _save(**{key: ds})
    st = ac.wait_for_dataset(ds, timeout=1800)
    print(key, ds, "status:", _attr(st, "status"), "rows:", _attr(st, "row_count"))
    return ds


def launch(ac: AdaptionClient, key: str) -> None:
    if _state().get(key):
        raise SystemExit(f"{key} already launched: {_state()[key]}")
    model, source, pinned, iters, _, note = RUNS[key]
    kw = {"model": model, "training_method": "instruction", "max_iterations": iters}
    if pinned:
        kw["hyperparams"] = V2_RECIPE
    run = ac.autoscientist_create(_dataset(ac, source), note=note, **kw)
    _save(**{key: _attr(run, "id", "run_id")})
    print(key, "launched:", _attr(run, "id", "run_id"), _attr(run, "status"))


def wait(ac: AdaptionClient, key: str) -> None:
    final = ac.autoscientist_wait(_state()[key], timeout=24 * 3600)
    print("final:", final)
    out = ADAPTERS / RUNS[key][4]
    out.mkdir(parents=True, exist_ok=True)
    path = ac.autoscientist_download(_state()[key], out / "best.tgz")
    _save(**{f"adapter_{key}": str(path), f"winrate_{key}": _attr(final, "best_win_rate")})
    print("downloaded:", path)


def status(ac: AdaptionClient) -> None:
    for key in RUNS:
        if _state().get(key):
            r = ac.autoscientist_get(_state()[key])
            print(key, _attr(r, "status"), "iterations:", _attr(r, "iterations_completed"),
                  "best win rate:", _attr(r, "best_win_rate"))


def main() -> None:
    cmd, *rest = sys.argv[1:] or [""]
    ac = AdaptionClient()
    if cmd == "status":
        status(ac)
    elif cmd in ("launch", "wait") and rest and rest[0] in RUNS:
        (launch if cmd == "launch" else wait)(ac, rest[0])
    else:
        raise SystemExit(f"usage: launch|wait <{'|'.join(RUNS)}> or status")


if __name__ == "__main__":
    main()
