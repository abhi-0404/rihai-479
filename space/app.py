"""Rihai-479 demo Space (Gradio, free CPU hardware).

Three tabs:
  1. Check the facts: type the facts of a case, the rule engine decides at once (no model).
  2. Worked examples: real notes with the facts the model read and the engine decision.
  3. Read a note with the model: optional and slow, loads the 8-bit GGUF on first click.

The model only reads a note and writes facts. The decision, the date and the reasons always come
from the rule engine in rihai_rules/ (a copy of the released rule engine, see README.md).

Everything that is not a screen is a plain function at module level, so tests can call it without
gradio installed. gradio is imported inside build_ui() only.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RULES_HOME = HERE / "rihai_rules"
if str(RULES_HOME) not in sys.path:
    sys.path.insert(0, str(RULES_HOME))

from plain_language import (  # noqa: E402
    DISCLAIMER,
    MISSING_TEXT,
    STATUS_TITLE,
    reasons_in_words,
)

from rihai.eval.parse import parse_model_output_lenient  # noqa: E402
from rihai.eval.pipeline import run_pipeline  # noqa: E402
from rihai.gen.prompt import build_prompt  # noqa: E402
from rihai.rules.bnss479 import R2B_LIFE_ALTERNATIVE, apply_other_law_charges  # noqa: E402
from rihai.schema import Code, ModelOutput, Offence, Status  # noqa: E402
from rihai.tables.load import lookup, normalize_section  # noqa: E402

EXAMPLES_PATH = HERE / "examples.json"

# The 8-bit file (Q8_0, 4.5 GB) matches the full model on the hardest notes (80.7%); the 4-bit file
# is smaller but drops to 74.6% there. A free CPU Space has 16 GB of memory, so Q8_0 fits.
GGUF_REPO = os.environ.get("RIHAI_GGUF_REPO", "abhi-0404/rihai-479-qwen3.5-4b")
GGUF_FILE = os.environ.get("RIHAI_GGUF_FILE", "gguf/rihai-479-q8_0.gguf")
# Optional: a GGUF already on disk (local testing); skips the download.
GGUF_PATH = os.environ.get("RIHAI_GGUF_PATH", "")
MAX_NOTE_CHARS = 6000

YES_NO_CHOICES = [
    ("Not known", "unknown"),
    ("Yes", "yes"),
    ("No", "no"),
]
_TRI = {"yes": True, "no": False, "unknown": None}


# --------------------------------------------------------------------------- small helpers


def parse_date(text: str | None, label: str) -> dt.date | None:
    """Read a date typed as 2026-03-23 or 23-03-2026 (also 23/03/2026 and 23.03.2026).
    Empty text means 'not known' and gives None."""
    value = (text or "").strip()
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y"):
        try:
            return dt.datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError(
        f"I could not read the {label} '{value}'. Please write it as day-month-year, "
        "for example 23-03-2026."
    )


def to_bool(value: str | bool | None) -> bool | None:
    """'yes' / 'no' / 'unknown' (from the form) to True / False / None."""
    if isinstance(value, bool) or value is None:
        return value
    return _TRI.get(str(value).strip().lower())


_OFFENCE_LINE = re.compile(
    r"^(?P<code>BNS|IPC)\s*[:\-]?\s*(?:section\s+|s\.\s*)?"
    r"(?P<section>\d+[A-Za-z]{0,2}(?:\s*\(\s*[0-9A-Za-z]+\s*\))*)"
    r"\s*(?:,\s*(?P<extra>.+))?$",
    re.IGNORECASE,
)


def parse_offences(text: str | None) -> tuple[list[Offence], list[str]]:
    """Offences typed one per line (or split with ;), for example

        BNS 351(2)
        IPC 379
        BNS 999, 7        (a section the table does not know: the maximum years after a comma)
        BNS 998, life     (a section punishable with death or life imprisonment)

    Returns the offences and a list of friendly error messages for lines it could not read."""
    offences: list[Offence] = []
    errors: list[str] = []
    for raw in re.split(r"[\n;]+", text or ""):
        line = raw.strip()
        if not line:
            continue
        match = _OFFENCE_LINE.match(line)
        if not match:
            errors.append(
                f"I could not read the offence line '{line}'. Write the law and the section, "
                "for example BNS 351(2) or IPC 379."
            )
            continue
        code = Code(match.group("code").upper())
        section = normalize_section(match.group("section"))
        extra = (match.group("extra") or "").strip().lower()
        max_years: float | None = None
        life: bool | None = None
        if extra:
            if extra in {"life", "death", "life or death"}:
                max_years, life = 0.0, True
            else:
                try:
                    max_years = float(extra.replace("years", "").replace("year", "").strip())
                except ValueError:
                    errors.append(
                        f"I could not read '{extra}' after the section in '{line}'. "
                        "Give the maximum punishment in years (a number) or the word life."
                    )
                    continue
                if max_years < 0:
                    errors.append(f"The maximum punishment in '{line}' cannot be negative.")
                    continue
                life = False
        offences.append(
            Offence(code=code, section=section, max_years=max_years, life_or_death=life)
        )
    return offences, errors


def _offence_label(offence: Offence) -> str:
    return f"{offence.code.value} {offence.section}"


def offence_notes(offences: list[Offence]) -> list[str]:
    """Plain sentences saying where each maximum punishment comes from."""
    notes: list[str] = []
    for offence in offences:
        years, life = lookup(offence)
        label = _offence_label(offence)
        if life:
            notes.append(f"{label}: punishable with death or life imprisonment (checked table).")
        elif years is not None:
            shown = f"{years:g} year" + ("" if years == 1 else "s")
            notes.append(f"{label}: maximum punishment {shown} (checked table).")
        elif offence.max_years is not None and offence.life_or_death is not None:
            if offence.life_or_death:
                notes.append(f"{label}: not in the table; you said death or life imprisonment.")
            else:
                notes.append(
                    f"{label}: not in the table; using the {offence.max_years:g} years you gave."
                )
        else:
            notes.append(
                f"{label}: not in the checked table and no maximum was given, so the engine "
                "cannot decide. Add the maximum years after a comma, for example "
                f"{label}, 7."
            )
    return notes


# --------------------------------------------------------------------------- the rule engine


def describe_verdict(verdict, set_aside: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """A rule-engine verdict as plain text and simple values. `set_aside` are charges under a law
    outside BNS and IPC (named in the plain sentence for that reason).
    'review' is the lawyer-review sentence when the engine added its advice-only reason (life
    imprisonment is only one option and a fixed term is also allowed); the status is unchanged."""
    review = None
    if R2B_LIFE_ALTERNATIVE in verdict.reasons:
        review = reasons_in_words(verdict.model_copy(update={"reasons": [R2B_LIFE_ALTERNATIVE]}))[0]
    return {
        "review": review,
        "status": verdict.status.value,
        "title": STATUS_TITLE[verdict.status],
        "eligible_from": str(verdict.eligible_from) if verdict.eligible_from else None,
        "eligible_from_text": f"{verdict.eligible_from:%d %b %Y}"
        if verdict.eligible_from
        else None,
        "reasons": [
            text
            for rid, text in zip(verdict.reasons, reasons_in_words(verdict, set_aside), strict=True)
            if rid != R2B_LIFE_ALTERNATIVE
        ],
        "missing": [MISSING_TEXT[m] for m in verdict.missing_facts],
        "days_in_custody": verdict.days_in_custody,
        "days_required": verdict.threshold_days,
    }


def decide(
    offences: list[Offence],
    custody_start: dt.date | None,
    reference_date: dt.date,
    first_time_offender: bool | None,
    other_pending_cases: bool | None,
    set_aside: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the rule engine on facts. Returns describe_verdict(...) plus 'error' (None when fine).
    The offence table decides the maximum punishment of every section it knows. `set_aside` are
    charges under a law outside BNS and IPC (model tab only), see apply_other_law_charges."""
    if custody_start is not None and custody_start > reference_date:
        return {
            "error": "The custody start date is after the reference date, so one of the two "
            "dates must be wrong. Please check them."
        }
    output = ModelOutput(
        offences=offences,
        custody_start=custody_start,
        reference_date=reference_date,
        first_time_offender=first_time_offender,
        other_pending_cases=other_pending_cases,
        status=Status.INSUFFICIENT_INFO,  # placeholder: the engine ignores the model's own status
    )
    result = run_pipeline(output)
    if result.verdict is None:
        return {"error": "The rule engine could not use these facts. Please check the dates."}
    verdict = apply_other_law_charges(result.verdict, set_aside or [])
    out = describe_verdict(verdict, set_aside)
    out["error"] = None
    return out


def check_facts(
    offences_text: str,
    custody_text: str,
    reference_text: str,
    first_time: str,
    other_cases: str,
    today: dt.date | None = None,
) -> dict[str, Any]:
    """Tab 1 without the screen: form text in, decision out (also 'error' and 'offence_notes')."""
    try:
        custody = parse_date(custody_text, "custody start date")
        reference = parse_date(reference_text, "reference date") or (today or dt.date.today())
    except ValueError as exc:
        return {"error": str(exc), "offence_notes": []}
    offences, problems = parse_offences(offences_text)
    if problems:
        return {"error": " ".join(problems), "offence_notes": []}
    out = decide(offences, custody, reference, to_bool(first_time), to_bool(other_cases))
    out["offence_notes"] = offence_notes(offences)
    out["reference_date"] = str(reference)
    return out


def render_decision(out: dict[str, Any], heading: str = "###", with_disclaimer: bool = True) -> str:
    """The decision as Markdown text."""
    if out.get("error"):
        return f"{heading} Something needs fixing\n\n{out['error']}"
    lines = [f"{heading} {out['title']}"]
    if out.get("eligible_from_text"):
        lines.append(f"**Date eligible from:** {out['eligible_from_text']}")
    if out.get("review"):
        lines += ["", f"> **A lawyer should review this case.** {out['review']}"]
    if out["reasons"]:
        lines += ["", "**Why**"] + [f"- {r}" for r in out["reasons"]]
    if out["missing"]:
        lines += ["", "**What is missing**"] + [f"- {m}" for m in out["missing"]]
    if out.get("offence_notes"):
        lines += ["", "**Offences used**"] + [f"- {n}" for n in out["offence_notes"]]
    if with_disclaimer:
        lines += ["", f"_{DISCLAIMER}_"]
    return "\n".join(lines)


def check_facts_markdown(*args: str) -> str:
    return render_decision(check_facts(*args))


# --------------------------------------------------------------------------- worked examples

_TRI_WORDS = {True: "Yes", False: "No", None: "Not stated"}
_FACT_WORDS = {
    "offences": "offence",
    "max_years": "maximum punishment",
    "custody_start": "date of arrest",
    "first_time_offender": "earlier convictions",
    "other_pending_cases": "other pending cases",
}


def load_examples(path: Path = EXAMPLES_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)["examples"]


def load_examples_about(path: Path = EXAMPLES_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f).get("about", {})


def facts_to_output(facts: dict[str, Any]) -> ModelOutput:
    """The facts stored in examples.json (or read by the model) as a ModelOutput."""
    offences = [
        Offence(
            code=Code(o["code"]),
            section=o["section"],
            max_years=o.get("max_years"),
            life_or_death=o.get("life_or_death"),
        )
        for o in facts.get("offences", [])
    ]
    return ModelOutput(
        offences=offences,
        custody_start=facts.get("custody_start"),
        reference_date=facts["reference_date"],
        first_time_offender=facts.get("first_time_offender"),
        other_pending_cases=facts.get("other_pending_cases"),
        missing_facts=facts.get("missing_facts", []),
        status=Status.INSUFFICIENT_INFO,
    )


def decide_facts(
    facts: dict[str, Any], set_aside: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Rule-engine decision for a facts dict (used by the examples and the model tab)."""
    output = facts_to_output(facts)
    return decide(
        list(output.offences),
        output.custody_start,
        output.reference_date,
        output.first_time_offender,
        output.other_pending_cases,
        set_aside,
    )


def example_labels(examples: list[dict[str, Any]]) -> list[str]:
    return [f"{i + 1}. {ex['title']}" for i, ex in enumerate(examples)]


def facts_table(facts: dict[str, Any]) -> str:
    offences = ", ".join(f"{o['code']} {o['section']}" for o in facts.get("offences", []))
    missing = ", ".join(_FACT_WORDS.get(m, m) for m in facts.get("missing_facts") or []) or "none"
    rows = [
        ("Offences", offences or "none found"),
        ("Custody start", facts.get("custody_start") or "not found"),
        ("Reference date (date of the note)", facts.get("reference_date")),
        ("First-time offender", _TRI_WORDS[facts.get("first_time_offender")]),
        ("Other cases pending", _TRI_WORDS[facts.get("other_pending_cases")]),
        ("Facts the model says are missing", missing),
    ]
    return "| What the model read | Value |\n|---|---|\n" + "\n".join(
        f"| {k} | {v} |" for k, v in rows
    )


def example_view(ex: dict[str, Any]) -> tuple[str, str]:
    """(note text, explanation Markdown) for one worked example."""
    decision = ex["decision"]
    key = ex["answer_key"]
    key_line = f"**{key['title']}**"
    if key.get("eligible_from"):
        key_line += f", date eligible from {key['eligible_from_text']}"
    verdict = (
        "The model and the engine reached the same answer as the answer key."
        if ex["matches"]
        else "This one does NOT match the answer key. " + ex.get("comment", "")
    )
    parts = [
        f"**{ex['title']}**",
        f"Language: {ex['language']}. Source: {ex['source_text']}",
        "",
        "#### 1. The facts the model read from the note",
        facts_table(ex["facts"]),
        "",
        "#### 2. What the rule engine decided from those facts",
        render_decision(
            {**decision, "error": None, "offence_notes": []}, heading="#####", with_disclaimer=False
        ),
        "",
        "#### 3. The answer key",
        key_line,
        "",
        f"**Result:** {verdict}",
    ]
    if ex["matches"] and ex.get("comment"):
        parts += ["", ex["comment"]]
    return ex["note"], "\n".join(parts)


def show_example(label: str, examples: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    examples = examples if examples is not None else load_examples()
    labels = example_labels(examples)
    if label not in labels:
        return "", "Pick an example from the list."
    return example_view(examples[labels.index(label)])


# --------------------------------------------------------------------------- the model tab

_LLM: Any = None
_LLM_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()


def chat_prompt(note: str) -> str:
    """The project prompt in the model's chat format with thinking switched off, the same text
    the chat template of the model builds (empty think block after the assistant tag)."""
    return (
        f"<|im_start|>user\n{build_prompt(note)}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def get_llm() -> Any:
    """Download (first time only) and load the 8-bit model. Slow, and raises if it cannot."""
    global _LLM
    with _LLM_LOCK:
        if _LLM is None:
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama  # import first: no 4.5 GB download if it is missing

            path = GGUF_PATH or hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE)
            _LLM = Llama(model_path=path, n_ctx=4096, n_threads=os.cpu_count() or 2, verbose=False)
        return _LLM


def generate_raw(note: str) -> str:
    llm = get_llm()
    out = llm.create_completion(
        prompt=chat_prompt(note), max_tokens=400, temperature=0.0, stop=["<|im_end|>"]
    )
    return out["choices"][0]["text"]


def model_unavailable(exc: BaseException) -> str:
    """The friendly message for a model that cannot load or run."""
    return (
        "### The model could not be started here\n\n"
        "The reading model is not available right now. The most common reasons are that the "
        "model files are not public yet, the free machine ran out of memory, or the download "
        "did not finish. Nothing is wrong with your note.\n\n"
        "You can still use the other two tabs: **Check the facts** works instantly without the "
        "model, and **Worked examples** shows real model outputs.\n\n"
        f"(Technical detail for the owner: {type(exc).__name__}: {str(exc)[:200]})"
    )


def interpret_model_text(raw: str) -> str:
    """Raw model text to Markdown: the facts it read, then the engine decision."""
    facts_out, error, set_aside = parse_model_output_lenient(raw)
    if facts_out is None:
        return (
            "### The model answer could not be read\n\n"
            "The model did not write facts in the expected form, so no decision was made. "
            "Try the note again or enter the facts by hand in the first tab."
        )
    facts = {
        "offences": [
            {
                "code": o.code.value,
                "section": o.section,
                "max_years": o.max_years,
                "life_or_death": o.life_or_death,
            }
            for o in facts_out.offences
        ],
        "custody_start": str(facts_out.custody_start) if facts_out.custody_start else None,
        "reference_date": str(facts_out.reference_date),
        "first_time_offender": facts_out.first_time_offender,
        "other_pending_cases": facts_out.other_pending_cases,
        "missing_facts": [m.value for m in facts_out.missing_facts],
    }
    decision = decide_facts(facts, set_aside)
    decision["offence_notes"] = offence_notes(list(facts_to_output(facts).offences))
    return "\n".join(
        [
            "#### The facts the model read",
            facts_table(facts),
            "",
            "#### What the rule engine decided from those facts",
            render_decision(decision),
            "",
            "Check the facts above against the note. If one is wrong, fix it in the first tab "
            "to see the decision change.",
        ]
    )


def read_note_with_model(note: str, understood: bool) -> tuple[str, str]:
    """Tab 3 without the screen: (Markdown answer, raw model text). Never raises."""
    text = (note or "").strip()
    if not text:
        return "Paste a case note first.", ""
    if not understood:
        return "Tick the box to confirm you are happy to wait a few minutes.", ""
    if len(text) > MAX_NOTE_CHARS:
        text = text[:MAX_NOTE_CHARS]
    if not _RUN_LOCK.acquire(blocking=False):
        return "The model is busy reading another note. Please try again in a few minutes.", ""
    try:
        raw = generate_raw(text)
        return interpret_model_text(raw), raw
    except Exception as exc:  # the app must never crash because the model cannot load
        return model_unavailable(exc), ""
    finally:
        _RUN_LOCK.release()


# --------------------------------------------------------------------------- the screen

INTRO = (
    "Rihai-479 reads the case note of a person held while their trial is pending and writes "
    "down the facts. A fixed rule engine then works out whether Section 479 of the Bharatiya "
    "Nagarik Suraksha Sanhita lets the person ask for release on bail, and from which date. "
    "The model never decides on its own."
)

CHECK_HELP = (
    "Type the facts and press the button. This tab does not use the model, so the answer is "
    "instant. Write the offences one per line, like `BNS 351(2)` or `IPC 379`. If a section is "
    "not in the checked table, add its maximum years after a comma, like `BNS 999, 7`."
)

MODEL_WARNING = (
    "**Please read first.** This tab runs the 8-bit model (Q8_0, as accurate as the full "
    "model on our hardest notes) on a free shared processor. Reading one note takes about "
    "**2 to 3 minutes**, and the very first click also downloads the model (about 4.5 GB), "
    "which can take a few minutes more. Always check the facts it reads against the note."
)

EXAMPLE_NOTE_SAMPLE = (
    "27/11/2026 को मैं जेल के गेट पर गया था। उन्होंने मेरी माँ सावित्री लोधी (पुत्री ब्रजेश लोधी, "
    "रोहतक) को बंद कर रखा है। इल्ज़ाम BNS, धारा 331(1) का है। उन्हें 26-11-2025 को अंदर लिया गया। "
    "एफ़आईआर 22-11-2025 से है। इससे पहले वे एक बार दोषी पाए गए थे। उन पर और कोई फ़ाइल खुली नहीं है।"
)


def build_ui():
    """The Gradio screen. gradio is imported here so the rest of this file works without it."""
    import gradio as gr

    examples = load_examples()
    about = load_examples_about()

    with gr.Blocks(title="Rihai-479") as demo:
        gr.Markdown("# Rihai-479\n" + INTRO)
        gr.Markdown(f"**{DISCLAIMER}**")

        with gr.Tab("Check the facts"):
            gr.Markdown(CHECK_HELP)
            offences_in = gr.Textbox(label="Offences (one per line)", lines=3, value="BNS 351(2)")
            with gr.Row():
                custody_in = gr.Textbox(
                    label="Date the person was taken into custody",
                    info="Day-month-year, for example 23-03-2026. Leave empty if not known.",
                    value="23-03-2026",
                )
                reference_in = gr.Textbox(
                    label="Date to check against (today if left empty)",
                    info="Day-month-year, for example 22-03-2027.",
                    value="22-03-2027",
                )
            with gr.Row():
                first_in = gr.Radio(
                    YES_NO_CHOICES,
                    value="no",
                    label="Is this the person's first offence (never convicted before)?",
                )
                other_in = gr.Radio(
                    YES_NO_CHOICES, value="no", label="Is any other case pending against them?"
                )
            check_btn = gr.Button("Check", variant="primary")
            check_out = gr.Markdown()
            check_btn.click(
                check_facts_markdown,
                [offences_in, custody_in, reference_in, first_in, other_in],
                check_out,
            )
            gr.Examples(
                examples=[
                    ["BNS 351(2)", "23-03-2026", "22-03-2027", "no", "no"],
                    ["BNS 103(1)", "17-12-2024", "23-01-2027", "no", "no"],
                    ["BNS 275", "01-09-2024", "31-12-2026", "no", "yes"],
                    ["BNS 248(b)", "", "11-12-2026", "no", "no"],
                    ["BNS 105", "01-01-2025", "11-12-2026", "yes", "no"],
                ],
                inputs=[offences_in, custody_in, reference_in, first_in, other_in],
                label="Try a sample case",
            )

        with gr.Tab("Worked examples"):
            gr.Markdown(
                "Real notes, the facts the model read from them, the rule engine decision and "
                "the answer key. These are saved results, so this tab is instant. "
                + about.get("hard_notes_sentence", "")
            )
            labels = example_labels(examples)
            pick = gr.Dropdown(labels, value=labels[0], label="Pick an example")
            note_box = gr.Textbox(label="The case note", lines=10, interactive=False)
            ex_md = gr.Markdown()
            pick.change(lambda lab: show_example(lab, examples), pick, [note_box, ex_md])
            demo.load(lambda lab: show_example(lab, examples), pick, [note_box, ex_md])

        with gr.Tab("Read a note with the model"):
            gr.Markdown(MODEL_WARNING)
            note_in = gr.Textbox(
                label="Case note (English, Hindi, Hindi in Roman letters or Marathi)",
                lines=8,
                placeholder="Paste a case note here. Do not paste real names of real people.",
            )
            ok_in = gr.Checkbox(label="I understand this can take a few minutes", value=False)
            read_btn = gr.Button("Read the note with the model", variant="primary")
            model_out = gr.Markdown()
            with gr.Accordion("Raw text the model wrote", open=False):
                raw_out = gr.Textbox(label="Raw model text", lines=6, interactive=False)
            read_btn.click(read_note_with_model, [note_in, ok_in], [model_out, raw_out])
            gr.Examples(
                examples=[[EXAMPLE_NOTE_SAMPLE, False]],
                inputs=[note_in, ok_in],
                label="Sample note (Hindi)",
            )

        gr.Markdown(
            "Model: https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b . "
            "Data: https://huggingface.co/datasets/abhi-0404/rihaibench-479 . "
            "Code: https://github.com/abhi-0404/rihai-479 ."
        )
    demo.queue(max_size=8)
    return demo


if __name__ == "__main__":
    build_ui().launch()
