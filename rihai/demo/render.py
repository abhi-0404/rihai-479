"""HTML for the demo, as plain functions of a CaseResult (no Gradio import, so it is testable).

All user-controlled text is escaped. Colour is never the only signal: the badge always carries the
verdict as words.
"""

from __future__ import annotations

from html import escape

from rihai.demo.logic import DISCLAIMER, STATUS_COLOR, CaseResult

BADGE_CSS = """
<style>
.rh-badge{border-radius:14px;padding:20px 24px;margin:8px 0}
.rh-badge h2{margin:0;font-size:2rem;line-height:1.2}
.rh-badge .rh-date{font-size:1.5rem;font-weight:700;margin-top:6px}
.rh-badge p{margin:8px 0 0;font-size:1.05rem}
.rh-box{border:1px solid #9ca3af;border-radius:10px;padding:12px 16px;margin:8px 0}
.rh-box h3{margin:0 0 6px;font-size:1.05rem}
.rh-box ul{margin:4px 0 4px 20px}
.rh-time{font-size:.95rem;opacity:.85;margin:6px 0}
.rh-warn{border-left:6px solid #b45309;padding:10px 14px;margin:8px 0;
background:rgba(180,83,9,.12)}
.rh-disclaimer{font-size:.9rem;opacity:.9;border-top:1px solid #9ca3af;padding-top:8px;
margin-top:12px}
table.rh-table{border-collapse:collapse;width:100%;margin:4px 0}
table.rh-table th,table.rh-table td{border:1px solid #9ca3af;padding:6px 10px;text-align:left}
</style>
"""


def disclaimer_html() -> str:
    return f'<div class="rh-disclaimer"><strong>Please note.</strong> {escape(DISCLAIMER)}</div>'


def _table(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "<p>No offences were found in the note.</p>"
    cols = list(rows[0])
    head = "".join(f"<th>{escape(c)}</th>" for c in cols)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(r[c]))}</td>" for c in cols) + "</tr>" for r in rows
    )
    return f'<table class="rh-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def time_text(result: CaseResult) -> str:
    """The measured time for one case, labelled as a measurement."""
    if result.source == "model":
        return (
            f"Measured on this machine: {result.model_seconds:.2f} s for the model to read the "
            f"note, {result.engine_seconds * 1000:.2f} ms for the rule engine "
            f"({result.total_seconds:.2f} s in all). A measurement, not a speed claim."
        )
    return (
        f"Measured on this machine: {result.engine_seconds * 1000:.2f} ms. No model was used; "
        "the rule engine alone decided."
    )


def render_result(result: CaseResult) -> str:
    """The whole result panel for one case."""
    if not result.ok:
        tone = "rh-warn"
        extra = ""
        if result.facts:
            extra = "<h3>Facts as understood</h3>" + _table(result.facts)
        return (
            f'{BADGE_CSS}<div class="{tone}" role="alert"><strong>No verdict.</strong> '
            f"{escape(result.error or 'Unknown problem.')}</div>{extra}{disclaimer_html()}"
        )
    assert result.status is not None
    bg, fg = STATUS_COLOR[result.status]
    date = (
        f'<div class="rh-date">Eligible from {result.eligible_from:%d %B %Y}</div>'
        if result.eligible_from
        else ""
    )
    parts = [
        BADGE_CSS,
        f'<div class="rh-badge" style="background:{bg};color:{fg}" role="status">',
        f"<h2>{escape(result.title)}</h2>{date}<p>{escape(result.meaning)}</p></div>",
        '<div class="rh-box"><h3>Why (from the rule engine)</h3><ul>',
        "".join(f"<li>{escape(r)}</li>" for r in result.reasons),
        "</ul></div>",
    ]
    if result.missing:
        parts.append(
            '<div class="rh-box"><h3>What is missing</h3><ul>'
            + "".join(f"<li>{escape(m)}</li>" for m in result.missing)
            + "</ul><p>Add these to the note (or the form) and check again.</p></div>"
        )
    parts.append("<h3>Offences (maximum punishment from the checked offence table)</h3>")
    parts.append(_table(result.offences))
    parts.append("<h3>Facts used</h3>")
    parts.append(_table(result.facts))
    parts.append(f'<div class="rh-time">{escape(time_text(result))}</div>')
    parts.append(disclaimer_html())
    return "".join(parts)


def render_idle() -> str:
    return f"{BADGE_CSS}{disclaimer_html()}"
