"""Kaggle baselines: base Qwen3.5 models, zero-shot, 5-shot and rule-in-prompt, on a bench split.

Plain script so a notebook cell can run it:  exec(open("kaggle_01_baselines.py").read())
Needs torch + transformers (Kaggle T4 image has them). Not run on the laptop (no torch there).

Setup before running (a notebook cell, not this file):
  1. Add the repo as a Kaggle dataset (or git clone it) and set RIHAI_REPO below, or the env var.
  2. `pip install -e <repo>` is not needed: this script puts RIHAI_REPO on sys.path. The repo's own
     dependencies used here are pydantic, pyyaml, python-dateutil (all present on Kaggle).
  3. Put the bench jsonl (dev or test split from bench_frozen/) at BENCH_PATH.

What it does, per model in MODELS and arm in ARMS:
  builds the prompt (rihai.eval.prompts), applies the chat template with enable_thinking=False
  (Qwen3.5 thinks by default; decoding is fixed in configs/eval/decoding.yaml: greedy, 400 tokens),
  generates, strips nothing (the scorer strips <think> blocks), and writes
  OUT_DIR/<model>__<arm>.jsonl with {id, raw} rows. Resumable: ids already in the file are kept.
Score afterwards (laptop or notebook):
  python -m rihai.cli eval score --bench <bench.jsonl> --pred OUT_DIR/<model>__<arm>.jsonl

Qwen3.5-4B is the main model, Qwen3.5-2B the small one. T4 has no bf16, so weights load in fp16.
"""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

# ----------------------------------------------------------------------------- settings

RIHAI_REPO = os.environ.get("RIHAI_REPO", "/kaggle/input/rihai-479")
BENCH_PATH = os.environ.get("RIHAI_BENCH", "/kaggle/input/rihai-bench/dev.jsonl")
OUT_DIR = os.environ.get("RIHAI_OUT", "/kaggle/working/predictions")
MODELS = ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B"]
ARMS = ["zero_shot", "few_shot", "rule_in_prompt"]
BATCH_BY_ARM = {"zero_shot": 8, "few_shot": 4, "rule_in_prompt": 2}  # longer prompt, smaller batch
LIMIT = int(os.environ.get("RIHAI_LIMIT", "0")) or None  # set a small number for a smoke run

if RIHAI_REPO not in sys.path:
    sys.path.insert(0, RIHAI_REPO)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from rihai.eval.predict import load_decoding, run_predictions  # noqa: E402
from rihai.eval.prompts import build_arm_prompt  # noqa: E402
from rihai.eval.score import note_of, read_jsonl  # noqa: E402

# ----------------------------------------------------------------------------- HF backend


class HFBackend:
    """Backend (rihai.eval.predict.Backend) over a transformers causal LM, greedy decoding."""

    def __init__(self, model_id: str, decoding: dict):
        self.decoding = decoding
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto"
        )
        self.model.eval()

    def _chat(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(self.decoding["enable_thinking"]),
        )

    def generate(self, prompts: list[str]) -> list[str]:
        texts = [self._chat(p) for p in prompts]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=int(self.decoding["max_tokens"]),
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

    def close(self) -> None:
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- run


def main() -> None:
    decoding = load_decoding()
    bench = read_jsonl(BENCH_PATH)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    for model_id in MODELS:
        backend = HFBackend(model_id, decoding)
        try:
            for arm in ARMS:
                out_path = Path(OUT_DIR) / f"{model_id.split('/')[-1]}__{arm}.jsonl"
                print(f"[{model_id}] {arm} -> {out_path}", flush=True)
                run_predictions(
                    bench,
                    backend,
                    out_path=out_path,
                    batch_size=BATCH_BY_ARM[arm],
                    prompt_fn=lambda row, arm=arm: build_arm_prompt(arm, note_of(row)),
                    limit=LIMIT,
                )
        finally:
            backend.close()
    print("done", flush=True)


main()
