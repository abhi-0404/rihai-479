"""Rihai demo: Gradio Blocks UI. Thin on purpose: every decision is in rihai.demo.logic and every
piece of HTML in rihai.demo.render, both tested without a browser.

Run with `rihai demo` (see rihai/cli.py). Three tabs: single case (model reads the note), facts only
(no model, engine alone) and CSV batch.
"""

from __future__ import annotations

import datetime as dt
import tempfile
from pathlib import Path
from typing import Any

import gradio as gr

from rihai.demo import logic, render

TITLE = "Rihai: Section 479 BNSS screening aid"
YES_NO = ["Not stated", "Yes", "No"]


def build_app(endpoint: str | None = None, model: str = "default") -> gr.Blocks:
    """The Blocks app. `endpoint` is an OpenAI-compatible base URL (e.g. llama-server at
    http://127.0.0.1:8080/v1) or None for facts-only use."""
    predictor = logic.make_predictor(endpoint, model)
    samples = logic.load_samples()
    by_label = {s["label"]: s for s in samples}

    def status_line() -> str:
        if not endpoint:
            return "Model: not configured. Only the facts-only tab and structured CSV rows work."
        if logic.endpoint_reachable(endpoint):
            return f"Model server reachable at {endpoint} (model name: {model})."
        return f"Model server NOT reachable at {endpoint}. Start it, or use the facts-only tab."

    def load_sample(label: str) -> tuple[str, str]:
        sample = by_label.get(label)
        if sample is None:
            return "", ""
        date = sample["gold_eligible_from"]
        gold = sample["gold_status"] + (f", eligible from {date}" if date else "")
        return sample["text"], f"Gold answer of this generated sample (for comparison): {gold}"

    def run_single(note: str) -> str:
        return render.render_result(logic.check_note(note, predictor))

    def run_form(offences, custody, reference, first, pending) -> str:
        return render.render_result(logic.check_facts(offences, custody, reference, first, pending))

    def run_batch(file: Any, progress=gr.Progress()):  # noqa: B008
        if file is None:
            return "Upload a CSV first.", None, None
        path = file if isinstance(file, str) else getattr(file, "name", str(file))
        try:
            rows = logic.read_csv_rows(path)
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            return f"Cannot read the CSV: {exc}", None, None
        results = logic.run_batch(rows, predictor, lambda i, n: progress(i / n))
        out = Path(tempfile.mkdtemp(prefix="rihai_batch_")) / "rihai_results.csv"
        logic.results_to_csv(results, out)
        table = [[r[c] for c in logic.BATCH_COLUMNS] for r in results]
        return logic.batch_summary(results), table, str(out)

    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.Markdown(f"# {TITLE}")
        gr.Markdown(
            "Reads a case note (English, Hindi, Hindi in Roman script or Marathi), pulls out the "
            "facts, and a fixed rule engine applies Section 479 BNSS. The model never decides: "
            "it only reads. Every result goes to a lawyer or DLSA for review."
        )
        gr.Markdown(logic.DISCLAIMER)
        with gr.Tab("Single case"):
            server_status = gr.Markdown(status_line())
            sample_pick = gr.Dropdown(
                choices=[s["label"] for s in samples],
                label="Load a sample note (generated, not real people)",
                value=None,
            )
            note = gr.Textbox(
                label="Case note",
                lines=8,
                placeholder="Paste a case note here",
            )
            gold = gr.Markdown()
            check = gr.Button("Check", variant="primary")
            result = gr.HTML(render.render_idle())
            sample_pick.change(load_sample, sample_pick, [note, gold])
            check.click(run_single, note, result)
        with gr.Tab("Facts only (no model)"):
            gr.Markdown(
                "No model needed. Type the facts and the rule engine gives the verdict. "
                "Offences: one per line or separated by semicolons, like `BNS 303(2)`; for a "
                "section outside the checked table add the maximum years, like `BNS 999=5`. "
                "Dates: YYYY-MM-DD or DD/MM/YYYY; leave a date empty if it is not stated."
            )
            offences = gr.Textbox(label="Offences", lines=2, value="BNS 303(2)")
            with gr.Row():
                custody = gr.Textbox(label="Arrest / custody start date", placeholder="2025-03-14")
                reference = gr.Textbox(
                    label="Reference date (today)", value=dt.date.today().isoformat()
                )
            with gr.Row():
                first = gr.Radio(YES_NO, value="Not stated", label="Never convicted before?")
                pending = gr.Radio(YES_NO, value="Not stated", label="Other cases pending?")
            go = gr.Button("Check facts", variant="primary")
            form_result = gr.HTML(render.render_idle())
            go.click(run_form, [offences, custody, reference, first, pending], form_result)
        with gr.Tab("Batch (CSV)"):
            gr.Markdown(
                "Upload a CSV with a `note` column (each note is read by the model), or with the "
                "columns `offences, custody_start, reference_date, first_time_offender, "
                "other_pending_cases` (decided by the engine alone, instant). A row with a note "
                "uses the model; other rows use the structured columns. The time per case is "
                "measured here, on this machine."
            )
            upload = gr.File(label="CSV file", file_types=[".csv"], type="filepath")
            run = gr.Button("Run batch", variant="primary")
            summary = gr.Markdown()
            table = gr.Dataframe(headers=logic.BATCH_COLUMNS, label="Results", interactive=False)
            download = gr.File(label="Download results CSV")
            run.click(run_batch, upload, [summary, table, download])
        demo.load(status_line, None, server_status)
    return demo


def launch(endpoint: str | None = None, model: str = "default", port: int = 7860) -> None:
    """Serve the demo on 127.0.0.1:<port> (blocks until stopped)."""
    build_app(endpoint, model).launch(server_name="127.0.0.1", server_port=port)
