"""Baseline prompts for the untrained arms (plan section 0.2): zero-shot, 5-shot, rule-in-prompt.

All three keep the instruction block of rihai.gen.prompt.INSTRUCTION so a base model and a
fine-tuned model are asked the same thing; the arms differ only in what is added around the note.

  zero_shot      the plain build_prompt (what the fine-tuned model sees at train and test time)
  few_shot       five worked examples (one per status class, three scripts) from the TRAIN split
                 (fewshot_5.jsonl), then the note
  rule_in_prompt the Section 479 text with the screening steps (rule_479.txt) and the offence
                 tables (BNS and IPC maximum terms from rihai/tables), then the note

The files live next to this module so the Kaggle notebook only needs the rihai package.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from rihai.gen.prompt import INSTRUCTION, build_prompt
from rihai.tables.load import load_bns, load_ipc

PROMPTS_DIR = Path(__file__).resolve().parent
ARMS = ("zero_shot", "few_shot", "rule_in_prompt")


@lru_cache(maxsize=1)
def fewshot_examples() -> tuple[dict[str, str], ...]:
    path = PROMPTS_DIR / "fewshot_5.jsonl"
    with path.open(encoding="utf-8") as handle:
        return tuple(json.loads(line) for line in handle if line.strip())


@lru_cache(maxsize=1)
def rule_text() -> str:
    return (PROMPTS_DIR / "rule_479.txt").read_text(encoding="utf-8").strip()


def _term(row: dict[str, str]) -> str:
    if row["life_or_death"].strip().lower() == "true":
        return "life/death"
    years = float(row["max_years"])
    return f"{int(years)}" if years.is_integer() else f"{years:g}"


@lru_cache(maxsize=1)
def offence_table_text() -> str:
    """Compact table: 'section=max years' (or life/death), one line per code."""
    lines = []
    for code, table in (("BNS", load_bns()), ("IPC", load_ipc())):
        cells = "; ".join(f"{section}={_term(row)}" for section, row in table.items())
        lines.append(f"{code} maximum imprisonment in years by section:\n{cells}")
    return "\n\n".join(lines)


def zero_shot(text: str) -> str:
    return build_prompt(text)


def few_shot(text: str, k: int = 5) -> str:
    shots = fewshot_examples()[:k]
    blocks = [f"Case note:\n{ex['text']}\n\nJSON:\n{ex['completion']}" for ex in shots]
    examples = "\n\n".join(blocks)
    return (
        f"{INSTRUCTION}\n\nExamples:\n\n{examples}\n\nNow the real case.\n\n"
        f"Case note:\n{text}\n\nJSON:"
    )


def rule_in_prompt(text: str) -> str:
    return (
        f"{INSTRUCTION}\n\nReference material.\n\n{rule_text()}\n\n{offence_table_text()}\n\n"
        f"Case note:\n{text}\n\nJSON:"
    )


def build_arm_prompt(arm: str, text: str) -> str:
    if arm == "zero_shot":
        return zero_shot(text)
    if arm == "few_shot":
        return few_shot(text)
    if arm == "rule_in_prompt":
        return rule_in_prompt(text)
    raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
