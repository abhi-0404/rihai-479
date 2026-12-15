"""Section 479 BNSS rule engine: the answer key for every Rihai-479 number.

Statute (BNSS 2023, s.479, "Maximum period for which undertrial prisoner can be detained"):
  479(1)          an undertrial detained for up to one-half of the maximum imprisonment for the
                  offence "shall be released by the Court on bail"; offences punishable with death
                  or life imprisonment are outside this sub-section.
  479(1) proviso 1  first-time offender (never convicted of any offence): one-third instead.
  479(1) proviso 2  the Court may, after hearing the Public Prosecutor, order longer detention.
  479(1) proviso 3  nobody is detained beyond the maximum term.
  479(1) Explanation  delay caused by the accused is excluded from the period.
  479(2)          "more than one offence or multiple cases" pending: no release on bail.
  479(3)          the jail Superintendent must apply in writing once the period is complete.
Full text and sources: docs/RULES_SPEC.md.

Rule order and precedence (first match wins, except that missing facts are collected in step 5):

  0. Invalid input. custody_start after reference_date raises ValueError, always, before any
     other rule. Offence fields that are None are filled from `max_years_lookup` if one was given
     (a value stated on the Offence always wins over the lookup).
  1. R0_pre_bnss_out_of_scope. Only when config.ipc_era_applies is false and the case is IPC-era
     (fir_date before 1 Jul 2024, or, with no fir_date, any IPC offence): INSUFFICIENT_INFO with
     no missing facts (the section does not apply, there is nothing the user can add).
  2. R2_life_or_death. Any offence with life_or_death True: EXCLUDED_LIFE_OR_DEATH [479(1)].
     Definite even if every other fact is missing, because one such offence is enough.
     R2b_life_term_alternative_review (advice only, never changes the status): added when every
     life offence also allows a fixed term (max_years > 0, e.g. "life, or up to 10 years").
     Courts have applied Section 479 to such charges on the fixed term, so a lawyer should look.
  3. R3_multiple_cases. Reached only when the life/death status of every offence is KNOWN (at
     least one offence, no life_or_death left None); otherwise a hidden life offence could still
     change the label. other_pending_cases True: EXCLUDED_MULTIPLE_CASES [479(2)], definite even
     if custody_start, first_time_offender or max_years are missing. R3b_multiple_offences_switch:
     the same status when config.more_than_one_offence_in_case_excludes is on and the record has
     more than one offence.
  4. R1_missing_facts. Otherwise, if any of these is missing: INSUFFICIENT_INFO with missing_facts
     listing them (in MissingFact order): offences (none given), max_years (any offence with
     max_years or life_or_death still None after lookup), custody_start, other_pending_cases
     (not needed when the multiple-offence switch already decides), first_time_offender (only
     under first_offender_unknown_policy == insufficient_info).
  5. R4 to R8. Governing max (max or min over offences per switch), fraction 1/3 for a first-time
     offender else 1/2, eligible_from = custody_start + fraction * governing max (day-count
     convention per config). ELIGIBLE_NOW if reference_date >= eligible_from else
     ELIGIBLE_ON_DATE.

Never encoded (see docs/RULES_SPEC.md): delay attributable to the accused (Explanation), custody
gaps, court discretion (proviso 2), the outer limit (proviso 3), special statutes (NDPS, UAPA).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Sequence

from rihai.rules.base import days_between, threshold_date
from rihai.rules.config import Config479
from rihai.schema import CaseRecord, Code, MissingFact, Offence, Status, Verdict

BNSS_COMMENCEMENT = dt.date(2024, 7, 1)

MaxYearsLookup = Callable[[Offence], tuple[float | None, bool | None]]

R0_OUT_OF_SCOPE = "R0_pre_bnss_out_of_scope"
R0B_LOOKUP = "R0b_offence_table_lookup_used"
R1_MISSING = "R1_missing_facts"
R2_LIFE = "R2_life_or_death"
R2B_LIFE_ALTERNATIVE = "R2b_life_term_alternative_review"
R3_MULTIPLE_CASES = "R3_multiple_cases"
R_OTHER_LAW = "R_other_law_charge_review"
R3B_MULTIPLE_OFFENCES = "R3b_multiple_offences_switch"
R4_GOVERNING_MAX = "R4_governing_max_of_offences"
R4_GOVERNING_MIN = "R4_governing_min_of_offences"
R5_ONE_HALF = "R5_general_one_half"
R6_ONE_THIRD = "R6_first_offender_one_third"
R6B_ASSUME_NOT_FIRST = "R6b_first_offender_unknown_assumed_not_first"
R6C_ASSUME_FIRST = "R6c_first_offender_unknown_assumed_first"
R7_ELIGIBLE_NOW = "R7_eligible_now"
R8_ELIGIBLE_ON_DATE = "R8_eligible_on_date"

_MISSING_ORDER = list(MissingFact)

# Reasons that stay when a charge under another law turns a verdict into INSUFFICIENT_INFO.
_KEPT_WITH_OTHER_LAW = (R0B_LOOKUP, R0_OUT_OF_SCOPE, R1_MISSING)


def apply_other_law_charges(verdict: Verdict, set_aside: Sequence[object]) -> Verdict:
    """Product path: adjust the engine verdict for charges the engine could not read.

    `set_aside` are offences under a law other than BNS or IPC (for example a state law) that
    were removed before the engine ran (rihai.eval.parse.parse_model_output_lenient). With none,
    the verdict is returned unchanged. Otherwise:
      - EXCLUDED_LIFE_OR_DEATH and EXCLUDED_MULTIPLE_CASES stay as they are and get the advice
        reason R_OTHER_LAW: another charge cannot undo either exclusion.
      - Any other status becomes INSUFFICIENT_INFO with R_OTHER_LAW (missing facts are kept):
        the unread charge could carry a longer term, so no date can be trusted.
    Pure function; the engine itself is not involved."""
    if not set_aside:
        return verdict
    if verdict.status in (Status.EXCLUDED_LIFE_OR_DEATH, Status.EXCLUDED_MULTIPLE_CASES):
        return verdict.model_copy(update={"reasons": [*verdict.reasons, R_OTHER_LAW]})
    kept = [r for r in verdict.reasons if r in _KEPT_WITH_OTHER_LAW]
    return Verdict(
        status=Status.INSUFFICIENT_INFO,
        missing_facts=verdict.missing_facts,
        reasons=[*kept, R_OTHER_LAW],
    )


class Section479Engine:
    """Deterministic evaluator for BNSS s.479. Implements rihai.rules.base.RuleEngine."""

    def __init__(
        self, config: Config479 | None = None, max_years_lookup: MaxYearsLookup | None = None
    ):
        self.config = config if config is not None else Config479()
        self.max_years_lookup = max_years_lookup

    def evaluate(self, record: CaseRecord) -> Verdict:
        """Return the s.479 verdict for `record`. Raises ValueError if custody starts after
        the reference date (invalid input, rule 0)."""
        start = record.custody_start
        if start is not None and start > record.reference_date:
            raise ValueError(
                f"custody_start {start} is after reference_date {record.reference_date}"
            )

        offences, lookup_used = self._resolve(record.offences)
        reasons = [R0B_LOOKUP] if lookup_used else []

        if not self.config.ipc_era_applies and self._is_ipc_era(record):
            return Verdict(status=Status.INSUFFICIENT_INFO, reasons=[*reasons, R0_OUT_OF_SCOPE])

        life = [o for o in offences if o.life_or_death is True]
        if life:
            review = all(o.max_years is not None and o.max_years > 0 for o in life)
            extra = [R2B_LIFE_ALTERNATIVE] if review else []
            return Verdict(
                status=Status.EXCLUDED_LIFE_OR_DEATH, reasons=[*reasons, R2_LIFE, *extra]
            )

        life_known = bool(offences) and all(o.life_or_death is not None for o in offences)
        multiple_offences = self.config.more_than_one_offence_in_case_excludes and len(offences) > 1
        if life_known:
            if record.other_pending_cases is True:
                return Verdict(
                    status=Status.EXCLUDED_MULTIPLE_CASES, reasons=[*reasons, R3_MULTIPLE_CASES]
                )
            if multiple_offences:
                return Verdict(
                    status=Status.EXCLUDED_MULTIPLE_CASES,
                    reasons=[*reasons, R3B_MULTIPLE_OFFENCES],
                )

        missing = self._missing_facts(record, offences, multiple_offences)
        if missing:
            return Verdict(
                status=Status.INSUFFICIENT_INFO,
                missing_facts=missing,
                reasons=[*reasons, R1_MISSING],
            )

        return self._eligibility(record, offences, reasons)

    # ------------------------------------------------------------------ helpers

    def _resolve(self, offences: Sequence[Offence]) -> tuple[list[Offence], bool]:
        """Fill None max_years / life_or_death from the lookup. Stated values are never replaced."""
        if self.max_years_lookup is None:
            return list(offences), False
        resolved: list[Offence] = []
        used = False
        for offence in offences:
            if offence.max_years is None or offence.life_or_death is None:
                max_years, life = self.max_years_lookup(offence)
                update = {}
                if offence.max_years is None and max_years is not None:
                    update["max_years"] = max_years
                if offence.life_or_death is None and life is not None:
                    update["life_or_death"] = life
                if update:
                    offence = offence.model_copy(update=update)
                    used = True
            resolved.append(offence)
        return resolved, used

    @staticmethod
    def _is_ipc_era(record: CaseRecord) -> bool:
        """IPC-era: registered before 1 Jul 2024. Without a fir_date, any IPC offence implies it."""
        if record.fir_date is not None:
            return record.fir_date < BNSS_COMMENCEMENT
        return any(o.code == Code.IPC for o in record.offences)

    def _missing_facts(
        self, record: CaseRecord, offences: list[Offence], multiple_offences: bool
    ) -> list[MissingFact]:
        missing: set[MissingFact] = set()
        if not offences:
            missing.add(MissingFact.OFFENCES)
        if any(o.max_years is None or o.life_or_death is None for o in offences):
            missing.add(MissingFact.MAX_YEARS)
        if record.custody_start is None:
            missing.add(MissingFact.CUSTODY_START)
        if record.other_pending_cases is None and not multiple_offences:
            missing.add(MissingFact.OTHER_PENDING_CASES)
        if (
            record.first_time_offender is None
            and self.config.first_offender_unknown_policy == "insufficient_info"
        ):
            missing.add(MissingFact.FIRST_TIME_OFFENDER)
        return [m for m in _MISSING_ORDER if m in missing]

    def _eligibility(
        self, record: CaseRecord, offences: list[Offence], reasons: list[str]
    ) -> Verdict:
        """Rule 5: all facts are present and no exclusion applies."""
        cfg = self.config
        maxima = [o.max_years for o in offences]
        if cfg.multi_offence_policy == "max_of_offences":
            governing = max(maxima)
            governing_reason = R4_GOVERNING_MAX
        else:
            governing = min(maxima)
            governing_reason = R4_GOVERNING_MIN

        first = record.first_time_offender
        if first is not None:
            fraction_reason = R6_ONE_THIRD if first else R5_ONE_HALF
        elif cfg.first_offender_unknown_policy == "assume_first":
            first, fraction_reason = True, R6C_ASSUME_FIRST
        else:
            first, fraction_reason = False, R6B_ASSUME_NOT_FIRST
        fraction = "1/3" if first else "1/2"

        start = record.custody_start
        eligible_from = threshold_date(start, governing, fraction, cfg.day_count)
        eligible_now = record.reference_date >= eligible_from
        return Verdict(
            status=Status.ELIGIBLE_NOW if eligible_now else Status.ELIGIBLE_ON_DATE,
            eligible_from=eligible_from,
            governing_max_years=governing,
            fraction=fraction,
            threshold_days=days_between(start, eligible_from),
            days_in_custody=days_between(start, record.reference_date),
            reasons=[
                *reasons,
                governing_reason,
                fraction_reason,
                R7_ELIGIBLE_NOW if eligible_now else R8_ELIGIBLE_ON_DATE,
            ],
        )
