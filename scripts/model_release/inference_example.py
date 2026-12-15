"""Run Rihai-479 on one case note: the model reads the note, the rule engine decides.

    pip install "transformers==5.20.2" "peft==0.21.2" accelerate pydantic python-dateutil pyyaml
    python inference_example.py                      # built-in Roman Hindi sample note
    python inference_example.py --note-file note.txt
    python inference_example.py --note "Accused ... BNS 303(2) ... custody 14-03-2024 ..."

Steps: load Qwen/Qwen3.5-4B, attach the LoRA adapter in this folder (or --adapter <repo id>),
build the exact project prompt, generate greedily with thinking off, parse the JSON, run the
published rule engine (rihai_rules/) and print the decision, the date and the reason in words.
The model's own `status` and `eligible_from` are ignored: the engine decides.
A GPU with 12 GB or more is advised (the 4B model is about 9 GB in 16-bit); CPU works but is slow.
Screening aid, not legal advice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "rihai_rules"))

from plain_language import DISCLAIMER, summary_lines  # noqa: E402

from rihai.eval.parse import parse_model_output  # noqa: E402
from rihai.eval.pipeline import run_pipeline  # noqa: E402
from rihai.gen.prompt import build_prompt  # noqa: E402

BASE_MODEL = "Qwen/Qwen3.5-4B"
SAMPLE_NOTE = (
    "[22/03/2027] vidhik sahayata desk\nClient: Zainab Ansari / Salim Ansari / Moradabad\n"
    "Provision: dhara 351(2) (BNS)\nfir: 21-2-2026\nGirftari tarikh: 23.03.2026\n"
    "Pehle saja hui? Ha\nDoosra muqadma pending? Nahi"
)


def decide(raw: str) -> tuple[dict | None, list[str]]:
    """Raw model text -> (facts as a dict or None, printable decision lines).

    The engine is fed the model's facts only (protocol P in the project docs)."""
    output, error = parse_model_output(raw)
    if output is None:
        return None, [f"The model answer could not be read as case facts ({error})."]
    result = run_pipeline(output)
    if result.verdict is None:
        return output.model_dump(mode="json"), [
            f"The extracted facts cannot be right ({result.error}); check the dates in the note."
        ]
    return output.model_dump(mode="json"), summary_lines(result.verdict)


def load(adapter: str, base: str, dtype_name: str):
    """Base model plus LoRA adapter, with a check that the adapter weights really attached."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    name = dtype_name if dtype_name != "auto" else ("float16" if cuda else "float32")
    dtype = getattr(torch, name)
    kwargs = {"device_map": {"": 0}} if cuda else {}
    try:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, **kwargs)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, **kwargs)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    total = sum(
        float(p.detach().float().abs().sum()) for n, p in model.named_parameters() if "lora_B" in n
    )
    if total == 0.0:
        raise RuntimeError("adapter did not load: every lora_B weight is zero")
    tok = AutoTokenizer.from_pretrained(base)
    return model, tok


def generate(model, tok, note: str, max_new_tokens: int = 400) -> str:
    """Greedy decoding of the project prompt with the chat template, thinking off."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": build_prompt(note)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tok(text, return_tensors="pt").to(next(model.parameters()).device)
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id
    )
    return tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapter", default=str(HERE), help="adapter folder or Hub repo id")
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--note", help="the case note text")
    src.add_argument("--note-file", help="UTF-8 text file with the case note")
    args = ap.parse_args()

    if args.note_file:
        note = Path(args.note_file).read_text(encoding="utf-8")
    else:
        note = args.note or SAMPLE_NOTE
    print("Case note:\n" + note + "\n")
    model, tok = load(args.adapter, args.base, args.dtype)
    raw = generate(model, tok, note)
    facts, lines = decide(raw)
    print("Facts read by the model:")
    print(json.dumps(facts, ensure_ascii=False, indent=2) if facts else raw)
    print()
    print("\n".join(lines))
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
