# Missing facts: why the model invents them, and the grounding check

Date: 2026-11-26. Code: `rihai/eval/grounding.py`, wired into `rihai/eval/pipeline.py` (`run_pipeline(..., note=, lang=, ground=)`, default off), `score_rows(..., ground=)` and `rihai eval score --ground/--no-ground`. Tests: `tests/test_eval_grounding.py`.

## 1. Diagnosis (dev set, 30 gold INSUFFICIENT_INFO items)

Predictions: `runs/eval/qwen3.5-2b__smoke/zero_shot/dev` (smoke adapter) and `runs/eval/qwen3.5-2b/zero_shot/dev` (base, zero-shot). Protocol P (table wins, engine on the model's facts).

Gold INSUFFICIENT_INFO items miss one or more of: custody_start (11 of 30), first_time_offender (13), other_pending_cases (9), offences (4, the note names no section).

What the smoke adapter did with the fact that was absent:

| Absent fact | Items | Model filled it | What it wrote |
|---|---|---|---|
| first_time_offender | 13 | 13 | False 10, True 3 (never null) |
| other_pending_cases | 9 | 9 | False 9 (never null) |
| custody_start | 11 | 7 | the reference date copied 5, the FIR date 1, a distractor date (chargesheet, remand) 1; left null correctly 4 |
| offences | 4 | 4 | a section that is not in the note (for example BNS 304B, BNS 479 taken from the prompt text) |

Two more facts about the same 30 items:
- The smoke model lists nothing in `missing_facts` for any of them (30 of 30 empty), so its own status is ELIGIBLE_* nearly always. Only 4 of 30 reach INSUFFICIENT_INFO in protocol P.
- Base Qwen3.5-2B fails the other way round: it leaves the flags null more often (fills 1 of 13 and 2 of 9) but fills custody_start 11 of 11 times (FIR date 5, reference date 4, distractor date 1, other 1) and invents a section 3 of 4 times.

Reading: the model learned "a note has all five facts". Training rows are 90 percent complete, and the two yes/no flags look like a coin flip between False and True when absent, so a confident False is the cheap guess. For dates it copies a date that is in the note but plays another role (today, FIR, chargesheet). Cause on the data side: only 10 percent of training rows are INSUFFICIENT_INFO (see section 4).

## 2. Grounding check (post-processing, no model change, no gold labels)

`ground_output(output, note, lang=None, fields=ALL_FIELDS)` returns the output with unsupported values set to None (or offences dropped), plus the names of the fields it changed. It only removes values. It is OFF by default (`GROUND_DEFAULT = False` in `rihai/eval/pipeline.py`); switch it on with `ground=True` or `rihai eval score --ground`.

| Field | Rule |
|---|---|
| offences | the section number must be written in the note (dates blanked first, so 14-03-2024 never supports section 14). Forms like `u/s.302`, `Sec.302`, `S.302`, `section-302`, `IPC-302`, `धारा-302`, `u/s302`, `302/307/120B` all count. Unsupported offences are dropped. If a dropped offence is a life or death offence (the table or the model says so) the whole list is emptied, so the engine answers INSUFFICIENT_INFO and a life case never turns eligible by losing its life offence. |
| custody_start | the date must be written in the note (numeric, English / Hindi / Marathi / Roman Hindi month names, Devanagari digits, spelled-out days, `14-Mar-2024`, `14th day of March, 2024`, `14 March 24`); must not be only the reference date copied; must not appear only in sentences about another event (next hearing, chargesheet, bail, FIR, remand, the note's own date, and the Marathi words सुनावणी, जामीन, दोषारोपपत्र, नोंद, रिमांड, तक्रार). A sentence with an arrest or custody word keeps the date, and an arrest sentence that says "the same day" / "that day" / "isi din" / "उसी दिन" inherits the date of the sentence before. A sentence with no role word keeps it. |
| first_time_offender | kept if the extractor reads a value, or the note has conviction wording (convict, sentence, record, first offence, doshi, saza ...). Clauses that state a maximum punishment ("Maximum sentence: 10 years", "अधिकतम सजा", "Adhiktam saza") do not count as wording. Otherwise nulled. |
| other_pending_cases | kept if the extractor reads a value, or a sentence about a case that is not finished (not an old acquittal or discharge) has a pending / other word. Otherwise nulled. |
| flag checks | run only for `lang` in en, hi, hi-Latn. Marathi has no lexicon and an unknown language (`lang=None`) is not guessed: both skip the flag checks. Dates and sections are always checked. |

### Lexicon rule (no leakage)

The flag lexicon comes from the TRAINING template wording only (`rihai/gen/templates_train.py` and the extractor lists). An earlier version added test-template words ("file", "open", "khuli", "else", "chalte", "found guilty", "nothing else", "dismiss", "finished", "nipta") after reading the dev notes; those are removed and the numbers that used them are withdrawn. `tests/test_eval_grounding.py::test_no_lexicon_word_occurs_only_in_the_test_templates` fails if any lexicon word occurs in `templates_test.py` and not in `templates_train.py`. Exempt by design: the Marathi event and custody words (there are no Marathi training templates; they are standard legal vocabulary) and the "same day" phrases. The over-broad pending words (against, ek, aur, our, aor, और, एक) are removed too.

### Effect on dev (protocol P, 300 items), P status accuracy / eligible_from exact (all items)

Grounding off uses the safe table rule below. "On" is the train-only lexicon with all four checks; "flags only" is the two flag checks.

| System | Off | On (train-only lexicon) | Flags only |
|---|---|---|---|
| Regex v3 | 0.523 / 0.593 | 0.523 / 0.593 | 0.523 / 0.593 |
| Qwen3.5-2B base, zero-shot | 0.587 / 0.543 | 0.533 / 0.540 | 0.540 / 0.530 |
| Qwen3.5-2B smoke adapter | 0.770 / 0.727 | 0.740 / 0.760 | 0.743 / 0.740 |
| Qwen3.5-4B base, zero-shot | 0.833 / 0.840 | 0.733 / 0.797 | 0.743 / 0.793 |
| Qwen3.5-4B base, few-shot | 0.833 / 0.830 | 0.730 / 0.780 | 0.743 / 0.780 |

With a leak-free lexicon grounding does NOT help on dev: it lowers P status accuracy for every model, including Qwen3.5-4B (0.833 to 0.733) and the smoke adapter (0.770 to 0.740). It does what it is meant to do on the missing-fact items (INSUFFICIENT_INFO recall: 2B smoke 0.13 to 0.97, 2B base 0.70 to 0.93, 4B zero-shot 0.70 to 0.87, 4B few-shot 0.63 to 0.77), but it also nulls true values written in the test wording, and eligible recall falls (smoke ELIGIBLE_NOW 0.86 to 0.73, ELIGIBLE_ON_DATE 0.78 to 0.62; 4B zero-shot 0.80 to 0.68 and 0.81 to 0.67). The earlier headline (smoke 0.777 to 0.840) came from the leaked lexicon and must not be quoted. Dates and sections alone (`ground=["offences", "custody_start"]`) are the safer part: smoke 0.783 / 0.767, 2B base 0.583 / 0.560, 4B zero-shot 0.823 / 0.850, 4B few-shot 0.823 / 0.837 (a small gain for the smoke adapter, a small loss in status accuracy for 4B).

### False-null rate (gold facts fed in as a perfect model, then grounded; values lost / values present)

| Notes | Rows | Offences | custody_start | first_time_offender | other_pending_cases |
|---|---|---|---|---|---|
| fresh train-style (`rihai gen --split train --seed 9101`) | 1000 | 0 / 989 | 0 / 920 | 0 / 931 | 0 / 956 |
| dev (frozen, test wording) | 300 | 0 / 296 | 0 / 279 | 15 / 278 | 30 / 286 |
| fresh test-style (seed 9102, with Marathi) | 600 | 0 / 595 | 0 / 548 | 24 / 558 | 48 / 576 |
| real court-order slice (data/real) | 8 | 0 / 8 | 0 / 7 | 0 / 2 | 0 / 1 |

So dates and sections never lose a true value on any sample, and the flag checks are clean on training wording but lose 4 to 10 percent of true flags on test wording (the wording the lexicon was not allowed to learn). Catch rate on invented values (gold-null fields filled with the reference date, False, or a fake section): train-style 100 percent of dates, sections and flags (80 of 80 dates, 11 of 11 sections, 113 of 113 flags); dev 21 of 21 dates, 4 of 4 sections, 35 of 36 flags; test-style 52 of 52 dates, 5 of 5 sections, 43 of 66 flags (Marathi flags are skipped by design).

Caveats: the real-order slice has 8 items and found one bug before (a section after a slash), now covered by a test; real notes will phrase facts in ways no lexicon here has seen. Grounding never corrects a wrong value, it only removes unsupported ones.

### Table-wins safety (also changed in this round)

`table_authoritative` (rihai/eval/pipeline.py) now never clears a life flag: `life_or_death` is True if the model OR the table says True. Reason: the model can read "murder" in the note under a section or code the table lists differently (BNS 302 in the table is a 1-year offence, IPC 302 is life); letting the table turn the model's True into False made an excluded person look eligible. `max_years` still comes from the table when it knows the section. Test: note "u/s 302 IPC (murder)", model BNS 302 with life True stays EXCLUDED_LIFE_OR_DEATH. Cost on dev with grounding off: 2B smoke 0.777 to 0.770, 4B zero-shot 0.850 to 0.833, 4B few-shot 0.853 to 0.833 (the other systems unchanged). The numbers above include this change.

### Not grounded

Protocol E (fact F1 and exact match score the raw model output) and protocol R (the model's own status) are never grounded. Headline numbers are quoted with grounding off.

## 3. Training data

Check of the class mix (`rihai gen --split train --n 1000 --seed 479`, default `Mix`): INSUFFICIENT_INFO is 10.0 percent (100 of 1000). Rows with any absent fact, including exclusion rows with a partly unstated record, are 17.8 percent, but only INSUFFICIENT_INFO rows teach "leave it null and say INSUFFICIENT_INFO". 10 percent is under the 15 percent bar.

Knob added: `rihai gen --insufficient-share 0.20` (float 0 to 1, default none = the old mix of 0.10; the default output is byte-identical to the old code path). It sets `Mix.insufficient`; boundary, life/death and other-pending quotas stay and the plain eligible class shrinks. With 0.20: boundary 20 percent, insufficient 20, life/death 15, other-pending 15, normal 30. The absent-fact set for those rows is drawn from `_MISSING_SETS` in `rihai/gen/sampler.py` (custody 30, first-time 20, pending 20, offences 8, pairs and the triple 22 percent).

Recommendation for the main training run: `--insufficient-share 0.20`. Dev and test keep their own mix (10 percent), so the bench is unchanged. Nothing was sent to Adaption or Kaggle and no credits were spent.
