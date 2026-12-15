"""The fixed instruction prompt and the gold completion format.

Training, the Adaption input files and the evaluation harness (rihai/eval) all use `build_prompt`
and `gold_completion`, so the model sees the same instruction at train and test time.
"""

from __future__ import annotations

import json

from rihai.schema import CaseRecord, ModelOutput, Verdict

INSTRUCTION = """\
You are a screening aid for Section 479 of the Bharatiya Nagarik Suraksha Sanhita (BNSS), which \
lets an undertrial prisoner be released on bail after serving a fraction of the maximum sentence. \
Read the case note (English, Hindi, Hindi in Roman script, or Marathi) and reply with one JSON \
object and nothing else.

JSON fields, in this order:
- offences: list of {"code": "BNS" or "IPC", "section": "<section as written>", "max_years": \
<maximum imprisonment in years, a number, or null>, "life_or_death": <true if punishable with \
death or imprisonment for life, else false>}. Use the maximum stated in the note if it gives one, \
otherwise the maximum punishment of that section.
- custody_start: date the person was arrested or went into custody, YYYY-MM-DD, or null if the \
note does not say.
- reference_date: today's date as given in the note, YYYY-MM-DD.
- first_time_offender: true if never convicted before, false if convicted before, null if not \
stated.
- other_pending_cases: true if another case is pending, false if none, null if not stated.
- missing_facts: facts the decision needs that the note does not state, chosen from \
["offences", "max_years", "custody_start", "first_time_offender", "other_pending_cases"]. Empty \
when the status is an exclusion or nothing is missing.
- status: ELIGIBLE_NOW, ELIGIBLE_ON_DATE, EXCLUDED_LIFE_OR_DEATH, EXCLUDED_MULTIPLE_CASES or \
INSUFFICIENT_INFO.
- eligible_from: date from which Section 479 allows release, YYYY-MM-DD, or null when the status \
is not ELIGIBLE_NOW or ELIGIBLE_ON_DATE.

Never guess a missing fact: use null and list it in missing_facts. This is a screening aid, a \
lawyer decides.\
"""


def build_prompt(text: str) -> str:
    """The full model input for one case note."""
    return f"{INSTRUCTION}\n\nCase note:\n{text}\n\nJSON:"


def gold_output(record: CaseRecord, verdict: Verdict) -> ModelOutput:
    """Gold ModelOutput: facts from the record, missing_facts / status / eligible_from from the
    engine verdict (never from which fields the narrative left out)."""
    return ModelOutput(
        offences=list(record.offences),
        custody_start=record.custody_start,
        reference_date=record.reference_date,
        first_time_offender=record.first_time_offender,
        other_pending_cases=record.other_pending_cases,
        missing_facts=list(verdict.missing_facts),
        status=verdict.status,
        eligible_from=verdict.eligible_from,
    )


def output_to_json(output: ModelOutput) -> str:
    """Compact JSON in the contract's field order; whole-number max_years print as integers."""
    data = output.model_dump(mode="json")
    for offence in data["offences"]:
        years = offence["max_years"]
        if isinstance(years, float) and years.is_integer():
            offence["max_years"] = int(years)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def gold_completion(record: CaseRecord, verdict: Verdict) -> str:
    return output_to_json(gold_output(record, verdict))
