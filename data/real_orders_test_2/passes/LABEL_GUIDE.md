# Labelling guide (read fully before starting)

Each line of inputs_for_labelling.jsonl is {"id", "text"}: a short extract of a public Indian High Court bail order, with names replaced by "the accused" / "co-accused". Label ONLY from the text of the extract (not from outside knowledge of the case). The person to label is the accused whose bail is being decided (called the applicant, petitioner, appellant or "the accused"). If the extract covers two people (for example "respectively"), label the first-named applicant/petitioner/appellant; if you cannot tell which value belongs to that person, use "not stated".

Write one JSON line per id with these keys:
- "id"
- "ipc_bns_sections": list of {"code": "IPC" or "BNS", "section": "<as written>"} for every IPC or BNS section charged against the accused IN THE PRESENT CASE (the FIR / case this bail is about, including sections added in the chargesheet). Leave out IPC 34 and BNS 3(5) (common intention, not offences). Leave out sections of OTHER cases or FIRs. Write each section separately ("420/468" gives two entries). Use [] if the present case has no IPC/BNS section (for example only NDPS Act sections). If the extract gives no sections at all, write "not stated".
- "other_act_sections": list of strings like "NDPS 21(c)" for sections of any other Act (NDPS, UAPA, POCSO, PMLA, IT Act, Arms Act, state Acts, etc.) charged in the present case; [] if none.
- "custody_start": the date (YYYY-MM-DD) the accused was arrested or went into custody IN THE PRESENT CASE, only if the extract gives a full day-month-year date. A period only ("in jail for 3 years"), or a month without a day, is "not stated".
- "first_time_offender": true if the extract says the accused has never been convicted / is a first-time or first offender / has no criminal antecedents or no previous conviction; false if it says the accused was convicted before; otherwise "not stated". Arrests, other FIRs, "habitual" labels or pending cases are not convictions.
- "other_pending_cases": true if the extract says another criminal case (other than the present one) is pending against the accused; false if it says there is no other case / no other criminal antecedents / no other involvement; otherwise "not stated". A case in which the accused has been acquitted or discharged is not pending.
- "notes": one short sentence on anything you found hard (or "").

Work independently: do not look at any other labelling files. Never use em or en dashes.
