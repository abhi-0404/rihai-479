"""Protocol P: the published rule engine applied to the facts the model extracted.

The model's own `status` and `eligible_from` are ignored here. The engine gets the model's
offences, dates and flags. By default the offence table overrides the model's max_years /
life_or_death for every section it knows (the model's punishment values are guesses; the table is
the law), and fills them from the model only for unknown sections. Input the engine
rejects (custody_start after reference_date raises ValueError) is an invalid pipeline output and
is scored as wrong, never skipped.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from rihai.eval.grounding import ground_output
from rihai.rules.bnss479 import Section479Engine
from rihai.schema import ModelOutput, Verdict
from rihai.tables.load import lookup

ENGINE_ERROR = "engine_error"

# Grounding (rihai.eval.grounding) nulls model facts the note does not support. Off by default,
# so the headline numbers are the plain pipeline; pass ground=True (or --ground) to switch it on.
# The numbers are in docs/MISSING_FACTS.md.
GROUND_DEFAULT = False


def default_engine() -> Section479Engine:
    """Default-config engine with the offence-table lookup (the deployed configuration)."""
    return Section479Engine(max_years_lookup=lookup)


@dataclass(frozen=True)
class PipelineResult:
    verdict: Verdict | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.verdict is not None


def _life(model: bool | None, table: bool | None) -> bool | None:
    if model is True or table is True:
        return True
    return model if table is None else table


def table_authoritative(output: ModelOutput) -> ModelOutput:
    """Replace the model's max_years with the checked offence table wherever the table knows the
    section. A model's term is a guess, the table is the law; the model's value is kept for
    sections the table does not know (or fields it leaves None).

    life_or_death is never cleared: it is True if either the model or the table says True. The
    model may have read "murder" in the note under a section number or code the table lists
    differently; letting the table turn that into False would make an excluded person look
    eligible, the high-harm direction. The table still sets it True for a life section the model
    missed, and fills it when the model left it None."""
    offences = []
    for offence in output.offences:
        max_years, life = lookup(offence)
        offences.append(
            offence.model_copy(
                update={
                    "max_years": offence.max_years if max_years is None else max_years,
                    "life_or_death": _life(offence.life_or_death, life),
                }
            )
        )
    return output.model_copy(update={"offences": offences})


def run_pipeline(
    output: ModelOutput | None,
    engine: Section479Engine | None = None,
    table_wins: bool = True,
    note: str | None = None,
    lang: str | None = None,
    ground: bool | Iterable[str] | None = None,
) -> PipelineResult:
    """Engine verdict for the model's extracted facts; invalid (error set) if there is no output
    or the engine raises ValueError (pydantic validation errors are ValueErrors too).
    With table_wins (default), the offence table overrides the model's punishment values.
    With `ground` (None means GROUND_DEFAULT; True means every check, or an iterable of field
    names) and the case `note`, facts the note does not support are nulled first (grounding.py)."""
    if output is None:
        return PipelineResult(None, "no_output")
    engine = engine if engine is not None else default_engine()
    if ground is None:
        ground = GROUND_DEFAULT
    if ground and note is not None:
        fields = None if ground is True else ground
        output, _ = (
            ground_output(output, note, lang=lang)
            if fields is None
            else ground_output(output, note, lang=lang, fields=fields)
        )
    try:
        if table_wins:
            output = table_authoritative(output)
        return PipelineResult(engine.evaluate(output.to_record()))
    except ValueError:
        return PipelineResult(None, ENGINE_ERROR)
