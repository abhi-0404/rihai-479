# REAL_SLICE: the real-order audit add-on of RihaiBench-479

Status: DRAFT, 8 items (first target 100, floor 60, revised target 20-30: NOT reached). Updated 2026-11-26. Code: `rihai/bench/real_slice.py`, tests: `tests/test_bench_real_slice.py`, CLI: `rihai bench real`. Output: `data/real/real_slice.jsonl` (sha256 ac2cbb3ce3b3434140fb08a2265e33c220d713d31d3ae844ee564d3480bae98a) and `data/real/real_manifest.json` (status draft). `bench_frozen/` and its manifest are untouched (`rihai bench verify`: OK).

## What this is, honestly

This is an audit of how real High Court orders compare with the Section 479 rule engine, not a benchmark with statistical power. It has 8 items from 2 courts. Seven of the 8 are engine-excluded (a life or death offence is charged), so the slice cannot measure "eligible now" accuracy. Use it to show real-order text, real facts and the court-vs-engine comparison. Do not quote a score on it as a headline.

## Source and licence

- Indian High Court Judgments, AWS Open Data Registry: https://registry.opendata.aws/indian-high-court-judgments/ (bucket `indian-high-court-judgments`, ap-south-1, anonymous HTTPS). Licence CC-BY-4.0. Attribution (also in the manifest): "Indian High Court Judgments dataset, Dattam Labs, AWS Open Data Registry, CC-BY-4.0; judgments downloaded from the eCourts website". No Supreme Court companion dataset is listed there.
- Every order text comes from the bucket PDF (`meta.source_url`, with `meta.source_sha256` of the downloaded file). Indian Kanoon search pages were used only to find titles, courts and dates (see Search method); no Indian Kanoon text was used.
- Raw PDFs: `data/real/raw/<batch>/`, one new directory per batch; text from the system `pdftotext` in `data/real/txt/`. `data/` is gitignored as a whole, so nothing here is tracked.
- Dependencies: none added. pdfplumber is not on disk; pypdf 7.1.1 is on disk in another project and was not used.

## Search method

Round 1 (no discovery): Delhi High Court metadata (147,211 orders, 2024-2026; 11,241 `BAIL APPLN.` since 2024-07-01) has no text, so 599 PDFs were scanned (449 Delhi, 150 Punjab and Haryana control; about 90 MB). 19 mention 479/436A; 2 are IPC/BNS-only and applied to the accused; 3 more came from title discovery.

Round 2 (owner decision: targeted, under about 60 MB):
1. About 20 Indian Kanoon result pages (queries on "Section 479 BNSS", "436A", "one-third", "multiple cases", with NDPS, PMLA and UAPA excluded, High Courts only, 2024-2026) gave about 40 candidate titles from Delhi, Allahabad, Bombay, Himachal Pradesh, Tripura, Kerala, Gauhati, Rajasthan, Madras, Orissa, J&K, Patna. The index is thin: the Allahabad query has only 13 results.
2. Titles were mapped to bucket files through metadata tars (party name, case type, decision date within 3 days). Metadata downloaded: 41.6 MB (Allahabad 34.5, Himachal 4.7, Kerala, Tripura, Rajasthan 2.4). 14 titles could not be mapped (the order is not in the tars read).
3. 14 PDFs fetched (4.1 MB). Total new downloads in round 2: 45.7 MB.
4. Of the 14: 5 were in scope and went to two-pass extraction; 6 were out of scope before extraction (Tripura x2 SC/ST Act, Delhi Suleman Samad x2 POCSO, Himachal Pradesh x2 NDPS); 3 had no 479/436A mention.

## Counts at each stage

| Stage | Count |
|---|---|
| Round 1 PDFs scanned for 479/436A | 595 (of 599 downloaded) |
| Round 1 mentions | 19 (NDPS 11, PMLA 3, MCOCA 1, IPC plus SC/ST 1, precedent quote only 1, usable 2) |
| Round 1 usable plus title discovery | 5 |
| Round 2 IK candidate titles | about 40 |
| Mapped to a bucket file and fetched | 14 |
| In scope for extraction (round 2) | 5 |
| Candidates extracted in two passes (rounds 1 and 2) | 10 |
| Items where both passes agreed on every decision field | 7 |
| Items with a disagreement | 3 (all 3 adjudicated, see below) |
| Dropped: special-Act offence charged and not decided by the IPC/BNS offences | 2 |
| Final items | 8 |

## Extraction, agreement and adjudication

- Pass 1 by me (with verbatim evidence quotes), pass 2 by a second, independent AI model pass that saw only the order texts and the field definitions (`pass1.jsonl`, `pass1_batch2.jsonl`, `pass2.jsonl`, `pass2_batch2.jsonl`).
- Compared fields: offences (code and section set), special Act charged in the case, custody_start, first_time_offender, other_pending_cases, outcome, outcome_ground. Differences are logged in `data/real/extractions/disagreements.jsonl`.
- Adjudication (new): for each disputed field a third fresh agent read the order and gave a value plus 1 to 3 verbatim quotes (`adjudication_1.jsonl`). Code keeps a field only if a quote is found verbatim in the order; everything is logged in `adjudication_log.jsonl`. An item with an unresolved dispute is dropped.
- Disputes and outcome:
  - Pradhan (refused): special Act in case? Pass 1 said no, pass 2 yes (the Drugs and Cosmetics Act sections belong to a separate Ghaziabad FIR). Adjudicated false with the quote "Chargesheet has been filed exclusively under IPC offences." Item recovered.
  - Chawla (bail granted on 436A): the Prize Chits Act is charged in the chargesheet (pass 1 missed it). Adjudicated true; the engine cannot decide it, so it is dropped.
  - Mohit (bail refused): IT Act sections 66C/66E/67/67A were added by a supplementary chargesheet (pass 1 read them as separate) and other_pending_cases null vs false. Adjudicated special Act true, so dropped (see "Cases left out").
- Each fact has a provenance (`stated`, `inferred`, `not_stated`, `adjudicated`) in `meta.provenance`. A bare duration is not a custody date. No fact is invented.
- Conventions: Section 34 IPC is not an offence and is not in `offences`. A special-Act case is kept only if the engine's verdict is decided by the IPC/BNS offences alone, that is EXCLUDED_LIFE_OR_DEATH (rule R2 is definite whatever any other offence is); `meta.special_act_offences` lists the Act. Otherwise it is dropped, because the offence tables hold no special-Act sections.

## IPC table rows (task 4)

Added: 276 IPC (sale of drug as a different drug, 6 months), verified against the punishment clause in the IPC text (Maharashtra Police copy, same source and format as the existing rows). Table tests pass.
Not added, with reason: 120B (conspiracy), 201 (disappearance of evidence) and 471 (using a forged document) have a maximum that depends on the object offence or document, so no single number is correct; a bare 506 has two parts (2 and 7 years, already held as 506(1) and 506(2)). The engine reports `max_years` missing for them; two of the 8 items (Pradhan, and Gehlot's 120B/506 which a life offence overrides) are affected. Documented in `rihai/tables/README.md`.

## The case note and privacy

Reference date line plus verbatim quotes in order of appearance joined by " [...] "; code checks each quote is a substring of the order. The court's decision and reasoning are never quoted. Accused names become `[ACCUSED]`, co-accused, complainants, victims, family and witnesses `[OTHER PERSON]` (whole words, case-insensitive). FIR numbers, police stations and dates are public order content and kept; judges, advocates and police officers are never quoted. Records with names stay in `data/real/` (gitignored).

## Gold and engine vs court (8 items)

Gold = the Section 479 engine (default config) on the extracted facts, with `max_years` and `life_or_death` from `rihai/tables`. The court outcome is metadata.

| Item (court, date) | Offences stated | Engine | Court | Agreement | Reason |
|---|---|---|---|---|---|
| Gehlot, Delhi, 2026-04-13 | 406/409/420/120B/506 IPC | EXCLUDED_LIFE_OR_DEATH | granted on 479 | mismatch | 409 IPC is life or up to 10 years; court and State worked on 420 (7 years) only. First-time offender stated, custody since 2023-07-21, so on 420 alone it would be eligible. |
| Imran, Delhi, 2024-09-23 | 307 IPC | EXCLUDED_LIFE_OR_DEATH | granted, 479 cited with other grounds | mismatch | 307 is life if hurt is caused; court used prolonged incarceration and cited 479 as support; no arrest date. |
| Tutan, Delhi, 2024-09-18 | 302/307/201 IPC | EXCLUDED_LIFE_OR_DEATH | refused, 479 held not applicable | agree | Same reason as the engine: 302 is a life or death offence, though first-time offender in custody since 2016-03-27. |
| Pradhan, Delhi, 2025-09-25 | 274/275/276/420/468/471/120B/308/201 IPC | INSUFFICIENT_INFO (max_years, first_time_offender) | refused, 479 weighed and outweighed by gravity | engine abstains | 471, 120B, 201 not in the table; a second FIR (Ghaziabad) is stated, but the engine needs every offence's life status first. Two arrest dates in the order (10.11 apprehended, 11.11.2022 memo). |
| Santosh Kumar Pal, Allahabad, 2025-08-05 | 419/420/467/468/471 IPC + U.P. Act | EXCLUDED_LIFE_OR_DEATH | granted on 479 | mismatch | 467 IPC is life or up to 10 years; the court computed on 419 (3 years) and the U.P. Act (1 year). |
| Ajay Kumar Bharti, Allahabad, 2025-09-25 | 419/420/467/468/471 IPC + U.P. Act | EXCLUDED_LIFE_OR_DEATH | granted on 479 | mismatch | same |
| Jaiprakash, Allahabad, 2025-08-05 | 419/420/467/468/471/120B IPC + U.P. Act | EXCLUDED_LIFE_OR_DEATH | granted on 479 | mismatch | same |
| Chandan Kumar Yadav, Allahabad, 2025-08-05 | 419/420/467/468/471/120B IPC + U.P. Act | EXCLUDED_LIFE_OR_DEATH | granted on 479 | mismatch | same |

Agreement: 1 agree, 1 engine abstains, 6 mismatches (all court granted). The mismatches are not engine errors to fix: the courts used a narrower charge reading (not the life-term section) and Section 479's own limit for life offences is on "the offence", which the courts applied to the headline offence. The 4 Allahabad items are one fact pattern (exam impersonation, same bench), so effective diversity is lower than 8. Nothing was tuned to match the courts.

## Cases left out that matter (not in the file)

- Mohit v. State (Delhi, BAIL APPLN. 2518/2024, 2025-07-04): the clearest discretion case. IPC 306 (10 years), custody since 2021-09-09, counsel says clean antecedents; 1/3 of 10 years is about 3 years 4 months, so the engine on the IPC section alone would say ELIGIBLE_NOW, yet the court refused (it noted the second proviso to 479(1), the evidence in the case, and that no delay by the accused was shown). Dropped only because IT Act sections 66C/66E/67/67A are charged in a supplementary chargesheet and there is no special-Act table. This is indicative, not a gold label. It becomes usable if a verified IT Act table is added.
- Chawla (Delhi, 2026-04-30): granted on 436A (420/406/120B IPC plus the Prize Chits Act, 7 years, custody since 2020-10-01 with an interim-bail gap 2021-05-27 to 2022-06-18 that the engine does not model).
- Suleman Samad (Delhi, POCSO plus 354/354A IPC): Delhi bench directed the trial court to decide the plea under 479 (2025-01-29); the State conceded one third was served in the later order (2025-08-04).
- Tripura x2 (SC/ST Act plus IPC), Himachal x2 (NDPS), and 14 Indian Kanoon titles not found in the metadata tars read.

## Known biases

- High Court orders are not jail case files: they skew to contested cases, serious offences and counsel arguing 479.
- Two courts only (Delhi, Allahabad), English only; the Allahabad four share one fact pattern.
- Selection by "mentions 479/436A" and by what Indian Kanoon indexes. Special-Act cases (NDPS, PMLA, POCSO, SC/ST, IT) are common and excluded.
- Many orders omit facts (arrest date, antecedents, other cases), so the engine often abstains or the item has nulls; that is realistic.
- Counsel's and courts' own statements of the maximum sentence can differ from the statute; the engine uses the table (see Gehlot).
- Eight items: no statistics.

## The models on these orders (Dec 12)

Full table: [assets/real_orders.md](assets/real_orders.md) (`uv run --offline python scripts/score_real_orders.py`). Right answer = the engine on the hand-checked facts above, not the court.

| Model | Strict reading (benchmark rule) | Product path |
|---|---|---|
| Untrained Qwen3.5-4B | 4/8 | 4/8 |
| Final model, runs 1, 2, 3 | 4/8 each | 8/8 each |

All 4 strict failures of the final model are the 4 Allahabad orders. In each one the model wrote the U.P. Act charge with the code "UP". The format accepts only BNS and IPC, so the whole answer was rejected, even though the model had read IPC 467 (life, or a term of up to 10 years). The product path sets an unknown-law charge aside and shows it for a lawyer to check. A life or multiple-cases exclusion still stands, because another charge cannot undo it. Anything else becomes "not enough information". **This rule was written after we saw these failures**, so 8/8 shows only that the fix works on the orders that prompted it. It is not evidence of accuracy on new orders. The benchmark scores keep the strict reading.

## Scaling options (owner decision)

1. More High Courts need either their metadata tars (Bombay, Patna, Orissa, Madras are 5-20 MB each per year) or a candidate list with CNR numbers; the unmapped 14 titles and the 7 Allahabad titles (Pramod Kumar Yadav, Kuldeep Singh Yadav, Dilip Kumar Singh, Babloo @ Darshan Singh, Ranjeet Chaudhary, Aadya Prasad Tewari, Sandeep Kumar) are the next ones.
2. A verified special-Act table (NDPS, POCSO, IT Act, SC/ST, U.P. Public Examinations Act) would recover Mohit, Chawla, the Tripura pair and Samad: a real ELIGIBLE and discretion population.
3. A legal search with real text search (owner's browser) for "Section 479 BNSS" plus first-time offender, then fetch only those PDFs.
4. Stop at 30 items (`MAX_ITEMS` in code).

## How to run

`uv run --offline rihai bench real` (add `--dry-run` to write nothing, `--root` to change the directory). Inputs: `data/real/extractions/pass1*.jsonl`, `pass2*.jsonl`, optional `adjudication_N.jsonl`, `screening.json`, and the order texts under `data/real/txt/`. Tests: `uv run --offline pytest -o addopts="" -q tests/test_bench_real_slice.py`.
