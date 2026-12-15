# Rihai-479: the idea

Rihai-479 is a small open model that reads the messy case note of a person held in jail before trial and writes down the legal facts Section 479 of the Bharatiya Nagarik Suraksha Sanhita (BNSS) needs. A published rule engine then counts the days and says whether the person can be considered for release on bail, and from which date. A person checks every result. It is a screening aid, not legal advice.

## The problem

- On 31 December 2023, 3,89,910 of India's 5,30,333 prisoners (73.5%) were undertrials, not convicted of anything (NCRB, [Prison Statistics India 2023](https://www.ncrb.gov.in/uploads/files/PSI-2023.pdf)).
- Section 479 BNSS: an undertrial who has served half of the maximum sentence (one third for a first-time offender) must be considered for release on bail. Exceptions: offences punishable with death or life, and more than one pending offence or case (a reading that High Courts dispute; the default here is a config switch).
- The Supreme Court order of 23 August 2024 applies Section 479 to cases registered before 1 July 2024. The bottleneck is reading: the facts sit in messy notes in Hindi, Roman Hindi and English.

## Who it is for

- Jail paralegal volunteers and legal-aid workers who shortlist undertrials for review, and District Legal Services Authority staff who prepare review lists.
- The model runs without a GPU and offline, so data about a prisoner does not have to leave the jail.

## What the model does, and what it does not

- Input: one case note plus a reference date. Output: strict JSON with the offences, the custody start date, the first-time-offender flag, other pending cases and the facts the note leaves out.
- It says what is missing instead of guessing.
- The rule engine (`rihai/rules/bnss479.py`, every rule sourced in `docs/RULES_SPEC.md`) decides the status: `ELIGIBLE_NOW`, `ELIGIBLE_ON_DATE`, `EXCLUDED_LIFE_OR_DEATH`, `EXCLUDED_MULTIPLE_CASES` or `INSUFFICIENT_INFO`. Every label in our data is computed by that engine, never written by a language model. A change in the law is a config change, not a retrain.
- The model never decides alone, gives no legal advice, and does not cover special-law cases (NDPS, UAPA, POCSO and others).

## How it is measured

- RihaiBench-479: frozen test sets with exact, rule-computed answers, hashed before training (`bench_frozen/manifest.json`). Test notes never pass through Adaption.
- Scoring is "right decision": the rule engine applied to the facts the model extracted gives the same status as the answer key. No language model judges anything.
- The untrained model, prompt-only baselines (the rule in the prompt, worked examples) and an untrained 9B model are scored on the same notes. Results: [README.md](../README.md) and [docs/MODEL_CARD.md](MODEL_CARD.md).

## Limits

All notes are synthetic, no lawyer has signed off the rules, and the real-order audit is small (8 orders). See the Limits section of the README and the model card.
