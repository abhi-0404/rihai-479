# Offence tables

Sourced facts used by the Section 479 BNSS rule engine and the data generator. We publish only derived
facts (section numbers, short descriptive titles and maximum or minimum terms), never statute text.

| File | Content |
|---|---|
| `offences_bns.csv` | BNS 2023 sub-sections: `section,title,max_years,life_or_death,fine_only,min_years,source_url,notes` |
| `offences_ipc.csv` | IPC 1860 counterparts, same columns (for cases registered before 1 July 2024) |
| `ipc_bns_map.csv` | `ipc_section,bns_section,source_url`, one row per IPC/BNS pair |
| `trackb_sections.csv` | 40 BNS sections held out of training for the open-book track: `section,title,max_years` |
| `load.py` | `load_bns()`, `load_ipc()`, `load_trackb()`, `lookup(offence)`, `COMMON_30`, `ipc_to_bns()`, `bns_to_ipc()` |

## Column conventions

- `section` is the sub-section as charged, e.g. `303(2)`, `115(2)`, `376AB`. Letters in a section number are upper case; no spaces.
- `max_years` is the base term for a first-time offender under that sub-section. Repeat-offender
  enhancements and conditional uplifts (for example 14 years for highway robbery at night, 10 years for
  house-breaking to commit theft) are not folded in; they are listed in `notes` as `Uplift: ...`.
  Months are fractions of a year (6 months = 0.5, 3 months = 0.25, 1 month = 0.0833).
- `life_or_death` is `true` when the sub-section text offers death or imprisonment for life as any possible
  punishment, including a conditional one (for example 109(1): life if hurt is caused). Such rows are
  excluded from Section 479 relief, so the flag errs towards `true`.
- When `life_or_death` is `true` and there is no finite alternative term (murder, rape, dowry death), `max_years` is `0`
  and `notes` says "no finite maximum". When a finite alternative exists (105: life or up to 10 years) it is
  given. `fine_only` is `true` only when the offence carries a fine and no imprisonment (`max_years` is then 0).
- `min_years` is the statutory minimum term where one exists, blank otherwise.
- `notes` containing `UNVERIFIED` marks a row that could not be confirmed against primary text (see below).

## Sources and method

1. **BNS rows (246)**: the Gazette of India Extraordinary, 25 Dec 2023, "The Bharatiya Nyaya Sanhita, 2023
   (No. 45 of 2023)", https://egazette.gov.in/WriteReadData/2023/250883.pdf (the official text; India
   Code and MHA hosts returned 403/504 to automated fetches). The PDF was text-extracted, split into
   sections, and every row's term was checked mechanically against the punishment clause of its
   sub-section (maxima, minima, and presence of life or death), then the mismatches were reviewed by hand.
2. **IPC rows (232)**: the IPC text on hand (Maharashtra Police copy,
   https://www.mahapolice.gov.in/uploads/acts_rules/TheIndianPenalCode.pdf) is an old consolidation. It was
   used for the same mechanical check on every section it contains and that was not changed in 2013 or
   2018. Sections inserted or changed since then (354 series, 376 series, 326A/B, 370/370A, 166A, 174A,
   195A, 228A, 229A, 509) are marked `UNVERIFIED` and cite the BNS/IPC comparison
   table instead; their terms are from the amended text as recalled, cross-checked against the BNS
   equivalent. 51 IPC rows carry this flag.
3. **Mapping**: BNS to IPC correspondence from the MHA correspondence table as republished by the Kerala
   Prisons dept (`comparison_summary_BNS_to_IPC.pdf`) and by UP Police (`BNS_IPC_Comparative.pdf`). The
   tables are two-column PDFs with offset rows, so each pair was also sanity checked by comparing the
   BNS and IPC terms. Some mappings are approximate (the BNS value-based mischief tiers 324(3) to 324(5) all
   map to IPC 427).
4. **Track B**: 40 sub-sections with `max_years` between 1 and 10, none with death or life, none in `COMMON_30`
   (terms: 1y x2, 2y x6, 3y x7, 5y x7, 7y x10, 10y x8).
5. **`COMMON_30`** (in `load.py`) is our working list of the 30 most commonly charged sub-sections for
   undertrials: 103(1), 105, 109(1), 64(1), 70(1), 74, 75(2), 80(2), 85, 106(1), 281, 115(2), 117(2),
   118(1), 118(2), 303(2), 304(2), 305, 308(2), 309(4), 310(2), 316(2), 317(2), 318(2), 318(4), 324(2),
   329(4), 351(2), 351(3), 191(2). It is an editorial choice, not NCRB data; change it together with the
   sampler's class mix and the test will re-check disjointness.

## Licence note

The statutes are Government of India works. We redistribute only facts derived from them: section numbers,
our own short titles, and numeric terms. No statutory wording is copied. The source PDFs are linked, not
bundled. Title strings are our paraphrases, not official headings.

## Known gaps

- Only sections likely to appear in undertrial cases (about 246 of the 358 BNS sections). Omitted: most of
  Chapters VIII to XI (army, elections, coin and stamps), 113 (terrorist act), 61 (conspiracy; term depends on
  the object), 62 (attempts), 142 and 233-237 (punished "as if" another offence), and the military and
  weights-and-measures offences.
- **Special laws are not covered**: NDPS Act, Arms Act, POCSO Act, UAPA, IT Act, PMLA, Excise, SC/ST
  (Prevention of Atrocities) Act, Dowry Prohibition Act, Motor Vehicles Act. Many undertrial cases
  involve them. Add a separate table before relying on this for those cases.
- Repeat-offender and conditional uplifts are in `notes` only, not modelled (see conventions).
- 106(2) BNS (death by rash driving and escape) was reported not in force on 1 July 2024; confirm its status.
- Section 479 BNSS itself treats "death or life imprisonment" offences as excluded; 109(1) (attempt to murder,
  life if hurt) and similar conditional-life rows are marked `true` to be safe, which is a policy choice for
  the rule engine to confirm.
- Fine amounts are not recorded, only terms of imprisonment.
- IPC 120B (criminal conspiracy), 201 (causing disappearance of evidence), 471 (using a forged document) and
  a bare `506` are deliberately NOT rows: their maximum term depends on the object offence, the document or
  the sub-part (506 has two parts, 2 and 7 years, held as `506(1)` and `506(2)`), so a single number would be
  wrong. The engine therefore reports `max_years` missing for them. Section 276 IPC (6 months) was added on
  2026-11-26 after reading its punishment clause in the IPC text above (the real-order audit hit it).
- Amendments after Nov 2026 are not tracked.
