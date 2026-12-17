> This is the dataset card of https://huggingface.co/datasets/abhi-0404/rihaibench-479, copied here. The data files it lists are in that Hugging Face repository (mirrored at https://www.kaggle.com/datasets/abhi040404/rihaibench-479); the code and the frozen benchmark are in this repository.


# RihaiBench-479 and the Rihai-479 training set (v1.1)

`abhi-0404/rihaibench-479` holds three things for one task: reading a case note about an undertrial prisoner (English, Hindi in Devanagari, Hindi in Roman letters, plus Marathi as a never-trained language) and extracting the facts that Section 479 of the Bharatiya Nagarik Suraksha Sanhita (BNSS) needs.

1. **RihaiBench-479**: a benchmark with exact, rule-computed answers (no language model judge), hashed with SHA-256 before any training narrative existed.
2. **The training sets**: template-generated case notes (the original), the same notes rewritten by Adaption Adaptive Data and round-trip filtered (the improved version), translated notes in Marathi, Bengali, Tamil, Telugu and Gujarati, and 4,018 hard notes made by Adaption Invent a Dataset.
3. **The exact training file of the final model** (`train/final_v2inv.jsonl`, 14,518 rows), so anyone can retrain the final model. New in v1.1: before this version the invented notes and this file were not public.

It is built for the model `abhi-0404/rihai-479-qwen3.5-4b` (docs/MODEL_CARD.md) and for anyone who wants to test whether a model can read messy case notes. It is a screening-aid dataset, not legal advice, and the notes are synthetic.

**Team:** Abhishek Kumar (solo entry). **Licence:** CC-BY-4.0.

| Link | Where |
|---|---|
| Model | https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b |
| Kaggle Model | https://www.kaggle.com/models/abhi040404/rihai-479 |
| This dataset on Kaggle | https://www.kaggle.com/datasets/abhi040404/rihaibench-479 |
| Code, tests, scoring scripts | https://github.com/abhi-0404/rihai-479 |
| Kaggle notebook (runs on a free T4) | https://www.kaggle.com/code/abhi040404/rihai-479-demo |
| Verify every number (Kaggle, CPU, 84 s, recomputes all 1,659 main-result numbers) | https://www.kaggle.com/code/abhi040404/rihai-479-verify-every-number |
| Live demo in the browser (rule engine, worked examples, no install) | https://huggingface.co/spaces/abhi-0404/rihai-479 |
| Demo video (2.5 min) | https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/demo/rihai479_demo.mp4 |

## At a glance: before and after

| | Original (template) data | Improved (Adaption) data |
|---|---|---|
| Rows | 10,500 | 10,500 (8,759 rewritten and kept, 1,741 template) |
| Rows failing the round-trip fact check | 0 | 0 (1,177 failing rewrites replaced by the template note) |
| Kept rewrites flagged by a later, stricter audit | n/a | 358 of 8,759 (4.1%) |
| Distinct three-word phrases | 114,978 | 143,501 (+25%) |
| Distinct words | 1,155 | 1,977 (+71%, partly field labels such as "Custody date") |
| Notes in labelled form ("Label: value" x3 or more) | 18.4% | 50.8% |

### Leaderboard on RihaiBench-479

Right decision (the rule engine applied to the facts the model extracted, compared with the exact label) on held-out sets, as a share of notes. Every number is read from a score file under `runs/eval/` of the code repository; a cell with no score file says "not run". The sets: dev (300 notes, a frozen benchmark slice used for design decisions), messy (240), messy2 (240) and messy3 (114 hardest notes), the last three written by language-model agents after the freeze and blind-checked. The regex row is a rule-based reader with no model.

| Model | dev (300) | messy (240) | messy2 (240) | messy3 (114) |
|---|---|---|---|---|
| Rule-based regex reader (no model) | 52.3% | not run | not run | not run |
| Qwen3.5-2B untrained | 58.7% | 70.4% | not run | not run |
| Qwen3.5-2B trained on the improved data | 91.7% | 72.1% | not run | not run |
| Qwen3.5-4B untrained | 83.3% | 80.0% | 85.8% | 66.7% |
| Qwen3.5-4B untrained, 5 worked examples in the prompt | 83.3% | not run | 86.7% | 72.8% |
| Qwen3.5-4B untrained, the rule written in the prompt | 86.3% | not run | 89.6% | 70.2% |
| Qwen3.5-9B untrained | not run | not run | not run | 82.5% |
| Qwen3.5-9B untrained, 5 worked examples in the prompt | not run | not run | not run | 84.2% |
| Qwen3.5-9B trained on the improved data | 92.7% | not run | not run | not run |
| Qwen3.5-4B trained on template (original) data, run 1 | 98.7% | 92.9% | 90.4% | 78.9% |
| Qwen3.5-4B trained on template (original) data, run 2 | 99.3% | 87.1% | 85.4% | 67.5% |
| Qwen3.5-4B trained on improved (Adaption rewrite) data, run 1 | 97.7% | 92.9% | 86.3% | 55.3% |
| Qwen3.5-4B trained on improved (Adaption rewrite) data, run 2 | 98.3% | 93.3% | 90.0% | 69.3% |
| **Qwen3.5-4B final: improved data + 4,018 invented notes (v2inv), run 1** | **98.3%** | **94.2%** | **93.3%** | **80.7%** |

In plain words: the final model made the right decision on 98.3% of clean development notes, 94.2% of messy notes, 93.3% of harder messy notes and 80.7% of the 114 hardest, story-like notes. Untrained, the same base model got 83.3%, 80.0%, 85.8% and 66.7%. The best untrained prompt we tried (the rule written into the prompt) reached 86.3% on dev. A bigger model, Qwen3.5-9B, scored 92.7% on dev after training on the improved data, below the 4B final model; untrained 9B and the prompt-only rows on the messy and messy2 sets have no prediction file, so the table says "not run" there. On the 114 hardest notes the untrained 4B scored 66.7%, 70.2% with the rule in the prompt and 72.8% with worked examples; the final model scored 81.3% (mean of 3 runs). On the same run the gap to the worked-examples prompt is 7.9 points, which is within the margin of error.

Frozen test split (core, Track B on law sections held out of the template training data, Marathi never trained, and the name-swap test), hashed on 2026-11-26 before any training, published on 2026-11-28 with its answers, and never used to pick a model. The three runs of the final model, against the untrained model, the prompt-only baselines and the untrained 9B on the same notes; "not run" means we did not score that combination. In plain words: core 98.9%, 98.4% and 97.9% (runs 1 to 3) against 82.9% untrained, 87.1% with the rule in the prompt and 84.7% for the untrained 9B (88.0% with worked examples); Track B 93.0%, 95.0% and 95.0% against 86.5% untrained, and 91.4%, 93.9% and 93.9% against 86.5% on the 163 items whose law sections never appear in the final training data (run 1's gain is within the margin of error; runs 2 and 3, +7.4 points, are just outside it); Marathi, a language the final model never saw in training, 100.0% in all three runs against 87.5% untrained; the decision changed for 1 of 200 notes when the name was swapped (run 1; the other runs were not scored for this). Core and Marathi notes are template-style, the easy end.

| Model | core (700) | trackb (200) | marathi (200) | trackb, only the 163 clean items | Decisions changed by a name swap |
|---|---|---|---|---|---|
| Qwen3.5-4B untrained | 82.9% | 86.5% | 87.5% | 86.5% | 6.5% |
| Qwen3.5-4B untrained, the rule written in the prompt | 87.1% | 89.0% | not run | 89.0% | not run |
| Qwen3.5-4B untrained, 5 worked examples in the prompt | 81.9% | 86.0% | not run | 85.9% | not run |
| Qwen3.5-9B untrained | 84.7% | not run | not run | not run | not run |
| Qwen3.5-9B untrained, 5 worked examples in the prompt | 88.0% | not run | not run | not run | not run |
| Qwen3.5-4B final (v2inv), run 1 | 98.9% | 93.0% | 100.0% | 91.4% | 0.5% |
| Qwen3.5-4B final (v2inv), run 2 | 98.4% | 95.0% | 100.0% | 93.9% | not run |
| Qwen3.5-4B final (v2inv), run 3 | 97.9% | 95.0% | 100.0% | 93.9% | not run |

### Stability: same recipe, three runs, same answer

| Right decision on | dev (300) | messy (240) | messy2 (240) | messy3 (114) |
|---|---|---|---|---|
| Final recipe, run 1 | 98.3% | 94.2% | 93.3% | 80.7% |
| Final recipe, run 2 | 98.7% | 95.8% | 94.6% | 82.5% |
| Final recipe, run 3 | 98.3% | 94.6% | 93.8% | 80.7% |
| **Mean of the three runs** | 98.4% | 94.9% | 93.9% | 81.3% |
| Spread (best minus worst run) | 0.3 points | 1.7 points | 1.2 points | 1.8 points |
| Untrained Qwen3.5-4B | 83.3% | 80.0% | 85.8% | 66.7% |

Three training runs with the same recipe on the final data, scored on the 114 hardest notes (messy3): the model made the right decision on 80.7%, 82.5% and 80.7% of them (mean 81.3%, spread 1.8 points). The untrained Qwen3.5-4B made the right decision on 66.7%. For comparison, two runs of the same recipe on the improved data without the invented notes differed by 14.0 points (55.3% and 69.3%), and two runs on the template data differed by 11.4 points (78.9% and 67.5%). So the invented hard notes did two things: they raised the score on the hardest notes and they made training repeatable.

We report the three-run mean and the spread, and the release model is run 1 (AutoScientist run `742cd7a6`). A single run of the earlier data versions swung by 11 to 14 points between two runs, which is why a single-run comparison on 114 notes should not be trusted.

### What each Adaption step did

| Adaption step | Rows in | Rows kept | What it changed in the model |
|---|---|---|---|
| Blueprint rewrite (Adaptive Data) | 10,500 template notes | 8,759 rewrites kept (+ 1,741 template notes) | Notes became more varied in wording and layout, and half became tidy labelled forms. Trained on them the model matched the template-only model on clean notes (dev 97.7% against 98.7%) and did worse on the hardest notes in run 1 (messy3 55.3% against 78.9%); a repeat run gave 69.3%. |
| Translate to Marathi | 3,000 English and Hindi notes | 2,241 | Marathi rows added to the improved data (model v2mr) did not move the hard sets beyond run-to-run noise: messy3 60.5% against 55.3%, messy2 85.0% against 86.3%. On the 300-note Marathi dev set: 100.0% against 99.0%. |
| Translate to Bengali, Tamil, Telugu, Gujarati | 42,000 (10,500 notes x 4 languages) | 37,148 (bn 9,115, ta 8,668, te 9,232, gu 10,133) | The four-language model (v2 plus 2,500 rows per language) scored 97.1% against 92.5% for v2 on 1,061 translated dev notes in the four languages, but lost 9.6 points on messy; on messy3 it got 62.3% (v2 run 1: 55.3%). Not used in the final model. |
| Invent a Dataset | 4,500 requested | 4,059 audited, 4,018 labelled | The step that fixed the hard notes. Final model run 1 against improved data alone (run 1): messy3 80.7% against 55.3%, messy2 93.3% against 86.3%, messy 94.2% against 92.9%, dev 98.3% against 97.7%. Training also became repeatable (stability table below). |

The platform win rate did not predict these results: two runs of the template data had win rates of 0.747 and 0.740 and scored 78.9% and 67.5% on the hardest notes, so every decision in this project was made on held-out tests, not on the win rate (source: `runs/eval/`).

## Use case and users

Under Section 479 BNSS an undertrial prisoner who has served one-half of the maximum sentence (one-third for a first-time offender) must be considered for release on bail, with the exceptions in 479(2). Many people who qualify are never identified, because the facts sit in scattered, handwritten or spoken case notes. The users are jail para-legal volunteers, District Legal Services Authority panel lawyers and legal-aid NGOs who screen many files. The model reads a note (English, Hindi, Roman Hindi; Marathi secondary) and extracts the facts; a published rule engine decides the status and date, and a person checks every result. It helps find the people the law already says can be released on bail, for a person to check. It is a screening aid, not legal advice.

The size of the problem, from public sources:

- **NCRB, Prison Statistics India 2023** (data as on 31 Dec 2023; PDF https://www.ncrb.gov.in/uploads/files/PSI-2023.pdf): 5,30,333 prisoners; 3,89,910 undertrials (73.5%), 1,35,536 convicts, 3,916 detenues; undertrials fell from 4,34,302 in 2022; undertrials held 1-2 years 54,655, 2-3 years 31,601, 3-5 years 23,006, over 5 years 10,392 (1,19,654 held more than one year); Uttar Pradesh has the most undertrials (73,491); 656 undertrials were released under Section 436A CrPC (the older provision) during 2023.
- **Supreme Court**: In Re Inhuman Conditions in 1382 Prisons, W.P.(C) No. 406/2013, order of 23 Aug 2024 (Hima Kohli and Sandeep Mehta JJ), 2024 LiveLaw (SC) 632: Section 479 applies to undertrials in cases registered before 1 July 2024; jail superintendents to process applications through the courts on completion of one-half / one-third, "preferably within two months", and report (https://www.livelaw.in/top-stories/supreme-court-allows-benefit-of-section-479-bnss-to-undertrials-in-cases-registered-before-july-1-2024-267487). Follow-up (19 Nov 2024): superintendents to make special efforts to identify eligible women prisoners (https://www.livelaw.in/amp/top-stories/jail-superintendents-should-make-special-efforts-to-identify-women-prisoners-eligible-for-release-us-479-of-bnss-supreme-court-275951).
- **Ministry of Home Affairs**: advisory of 17 Oct 2024 to states on Section 479 (https://www.mha.gov.in, file AdvisoryWS_17102024.pdf); a special campaign from Constitution Day, 26 Nov 2024; advisories of 1 Jan 2025 and 29 Apr 2025 asking for monthly progress reports (Deccan Herald: https://www.deccanherald.com/india/centre-asks-states-to-implement-bnss-section-479-to-ensure-relief-to-undertrial-prisoners-3518612). Told Parliament (reported Apr 2, 2025, by MoS Home Bandi Sanjay Kumar): as of 26 Nov 2024, 951 undertrials identified as eligible and 334 released on bail under Section 479 (ETV Bharat: https://www.etvbharat.com/en/!state/west-bengal-uttar-pradesh-madhya-pradesh-release-maximum-undertrial-prisoners-serving-long-detention-centre-enn25040205080).

## How Adaption was used

- **Adaptive Data (rewrite):** the 10,500 template notes were rewritten so they read like real records (FIR extract, para-legal visit note, family member's account, jail register). Blueprints V1 to V4 were iterated on 500-row probes (5 credits each) before the full run (105 credits, dataset 90191470-72a8-4971-974f-3ec17299534c). Each blueprint change was measured with the same fact checker (section "What the rewrite does to fidelity").
- **Translate:** 3,000 English and Hindi training notes translated into Marathi (2,241 kept after the round-trip check), and all 10,500 training notes translated into Bengali, Tamil, Telugu and Gujarati (42,000 rows, 420 credits; 37,148 kept after a language-neutral check of script, numbers and offence codes). These translated rows were used in experiments (a Marathi model and a four-language model), not in the final model, so Marathi is a language the final model never saw in training.
- **Invent a Dataset:** 4,500 hard, story-like notes with their facts as JSON (450 credits), audited by `scripts/audit_invent.py`, labelled by our rule engine (section "Invent a Dataset: the hard notes").
- **AutoScientist:** every model was fine-tuned on the platform (Qwen3.5-4B, 2B and 9B; LoRA). The final model is run `742cd7a6` on the final training file with a pinned recipe (rank 32, learning rate 1e-4, 3 epochs); its two repeats are `a8edf55a` and `66d4e9bb`. AutoScientist was used as a controlled experiment tool: same recipe, different data, repeats, and held-out scoring outside the platform.
- **Visualize:** found that the training data has no jail-register shorthand (u/s, DOA, JC, PS: 0 of 14,518 rows), while the final model misses notes written that way most often (17.2% against 9.4%; 30 of 174 notes against 17 of 180). This is the main gap for the next version of the data. A tested stopgap: writing these out in full before the model reads a note (no retraining) lifts the hardest notes in all three training runs (80.7% to 86.0%, 82.5% to 86.8%, 80.7% to 85.1%; 17 notes gained, 1 lost) and leaves core at 98.9%.
- **Fresh test (after training):** On 17 Dec, after all training, Adaption Invent a Dataset wrote 400 new notes in real-world formats (jail register entries with u/s, DOA, JC and PS, remand-order snippets, legal-aid lawyer diaries, family messages; English, Hindi and Roman Hindi; 40 credits). We kept 216: every offence section is in our tables, no 13-gram overlap with any training or test file, and a second, blind reading of each note had to agree with the generator's facts (75 disagreements dropped, so the most ambiguous notes are not in this set). Labels come from our rule engine. Untrained 4B: 71.3% right; Rihai-479: 99.5%, 100.0% and 99.5% (runs 1 to 3), +28.2 points for run 1 (95% interval +22.2 to +34.3; 61 notes fixed, 0 broken; p = 9e-19). An untrained Qwen3.5-27B with the full rule in the prompt reaches 91.2%. Only 10 of the 216 are eligible now, so this set tests reading the facts more than the rare eligible-now case. File: `fresh/fresh.jsonl`.
- **Our additions:** a deterministic round-trip filter that re-extracts the facts from every rewrite and drops any row whose facts changed, and exact rule-engine labels, so no label depends on a language model.

## Final training file

`train/final_v2inv.jsonl` (14,518 rows, columns `prompt` and `completion`) is the exact file the final model was trained on: the 10,500 improved rows of `train/improved.jsonl` plus the 4,018 invented rows of `train/invented.jsonl`, shuffled. The builder checks that every row of the file is one of those 14,518 distinct rows and that none is missing. The Marathi and the four-language rows are not in it; they belong to other models in the experiments (v2mr: improved rows plus Marathi; four-language model: improved rows plus 2,500 rows per language).

## Invent a Dataset: the hard notes

Adaption Invent a Dataset was asked for story-like case notes that make a model work: a past conviction told as a story, an arrest date given only indirectly, several dates in one note, a missing fact left open. It returned the note and the facts as JSON. We kept a note only if every offence section is in our offence tables; the facts then go through our rule engine, which writes `max_years`, `life_or_death`, `missing_facts`, `status` and `eligible_from`. No label comes from the generator.

Status mix of the 4,018 invented notes (labels from our rule engine): ELIGIBLE_ON_DATE 2,610, EXCLUDED_LIFE_OR_DEATH 727, ELIGIBLE_NOW 349, INSUFFICIENT_INFO 330, EXCLUDED_MULTIPLE_CASES 2. Notes written mainly in Devanagari: 206 of 4,018 (the generator was asked for equal thirds of English, Hindi in Devanagari and Roman Hindi and mostly ignored that). 119 rows are marked `flag_disputed`: our extractor and the generator disagreed on the first-offender or pending-case flag (spot checks found the generator right, for example a conviction told as a story); they are kept and marked. Drops: 41 invalid records (for example custody after the note date) and 0 for overlap with a bench file.

Overlap check: the 4,018 invented notes were compared with 4,655 notes from 11 bench files (bench_build/dev.jsonl, bench_messy/messy.jsonl, bench_messy2/messy2.jsonl, bench_messy3/messy3.jsonl, bench_dev/dev_mr.jsonl, bench_dev4/dev4.jsonl, bench_frozen/dev.jsonl, bench_frozen/core.jsonl, bench_frozen/trackb.jsonl, bench_frozen/marathi.jsonl, bench_frozen/counterfactual.jsonl) for exact duplicates and shared 13-word runs: 0 exact duplicates and 0 13-gram overlaps. The build summary records 0 rows dropped for bench overlap (`train/invented_audit_summary.json`). The builder repeats this check on every run and stops if it finds any.

**Track B note.** Track B is the open-book slice on sections never seen in the template training data. The invented notes were generated from a list of sections, and 13 of them are also Track B sections (BNS 127(2), BNS 137(2), BNS 140(3), BNS 325, BNS 336(3), BNS 352, BNS 79, IPC 148, IPC 296, IPC 342, IPC 363, IPC 366, IPC 381). 635 of the 4,018 invented rows name at least one of them, and 37 of the 200 Track B items use one of them. The other 163 Track B items use a section that is in no row of the final training file. The 13-gram check cannot see this, because it compares wording, not sections. Read the final model's Track B score with this in mind; on those 163 untouched items the final model made the right decision on 91.4%, against 86.5% for the untrained model. That gain is small and is within the margin of error: it could be chance.

Columns of `train/invented.jsonl`: `id`, `text` (the note), `flag_disputed`, `record` (the structured facts with the table values), `prompt`, `completion`. The audit summary is in `train/invented_audit_summary.json`. The notes are generated text: they carry the generator's style, and the rare classes are thin (see Known limits).

## Files in this repository

| Path | What it is |
|---|---|
| `train/original.jsonl` | 10,500 template rows, the "before" training set, row-aligned with the improved set by `id` |
| `train/improved.jsonl` | the same rows after the Adaption rewrite and round-trip filter; `rewritten` marks the 8,759 rewrites |
| `train/final_v2inv.jsonl` | 14,518 rows: the exact training file of the final model (improved rows plus invented rows) |
| `train/invented.jsonl` | 4,018 notes made by Adaption Invent a Dataset, labelled by our engine, with `flag_disputed` |
| `train/invented_audit_summary.json` | build summary of the invented notes: rows in, kept, drops, status mix, disputed flags |
| `train/marathi.jsonl` | 2,241 Marathi training rows made by Adaption translation (used by the v2mr experiment) |
| `train/translated_bn_ta_te_gu.jsonl` | 37,148 training rows translated into Bengali, Tamil, Telugu and Gujarati (used by the four-language experiment) |
| `benchmark/manifest.json` | SHA-256 of every frozen slice, the engine, its config and the tables |
| `benchmark/dev.jsonl` | frozen development slice (300) with answers |
| `benchmark/core.jsonl` | frozen core slice (700) with answers |
| `benchmark/trackb.jsonl` | frozen Track B slice (200) with answers |
| `benchmark/marathi.jsonl` | frozen Marathi slice (200) with answers |
| `benchmark/counterfactual.jsonl` | frozen name-swap slice (1,000) with answers |
| `eval_extra/messy.jsonl` | held-out messy set (240), built after the freeze |
| `eval_extra/messy2.jsonl` | held-out harder messy set (240) |
| `eval_extra/messy3.jsonl` | held-out hardest set (114) |
| `eval_extra/dev_mr.jsonl` | Marathi development set (300) |
| `results/results.json` | right-decision accuracy per model and set, and the repeat runs (null = not run) |
| `results/release_checks.json` | row counts, SHA-256 of the final and invented files, composition and overlap check |
| `results/charts/` | the PNG charts |
| `docs/RULES_SPEC.md` | every rule with its statute line |
| `docs/MODEL_CARD.md` | the model card |
| `docs/FIDELITY_REPORT.md` | what the rewrite does to fidelity |

Status of the numbers: benchmark counts and hashes below are from `bench_frozen/manifest.json` (generated 2026-11-26). The test files are frozen by hash: the SHA-256 values were recorded on 2026-11-26, before any training, have not changed since, and were checked with `rihai bench verify` before every scoring run. The word `draft` in the manifest's status field is a leftover from before the legal review; the files and hashes are final for this release. Version 1.1, 2026-12-11: adds the final training file, the invented notes, the repeat runs and the leaderboard. Numbers in the tables are measured and read from score files; anything not measured says so. The DPO models were tried and rejected.

## The task and the label

Input: one case note plus a reference date ("today"). Output: one JSON object, facts first and verdict last:

```
{"offences":[{"code":"BNS","section":"303(2)","max_years":3,"life_or_death":false}],
 "custody_start":"2024-03-14","reference_date":"2026-12-10",
 "first_time_offender":true,"other_pending_cases":false,"missing_facts":[],
 "status":"ELIGIBLE_NOW","eligible_from":"2025-03-14"}
```

Status classes: `ELIGIBLE_NOW`, `ELIGIBLE_ON_DATE`, `EXCLUDED_LIFE_OR_DEATH`, `EXCLUDED_MULTIPLE_CASES`, `INSUFFICIENT_INFO`. Every label comes from the published rule engine (`rihai/rules/bnss479.py`, rules and statute citations in `docs/RULES_SPEC.md`) applied to a structured record. No language model ever writes a label. "First-time offender" means never convicted of any offence (the statute's own definition), not "first case". A fact the note does not state is null and appears in `missing_facts`; the label is then `INSUFFICIENT_INFO` unless a life or multiple-case exclusion already decides it.

## Benchmark slices

Frozen files with their SHA-256 (manifest of 2026-11-26, recorded before training):

| Slice | File | Rows | What it is | SHA-256 |
|---|---|---|---|---|
| core | core.jsonl | 700 | closed-book items in en, hi, hi-Latn (234 / 233 / 233), three note styles (FIR extract, paralegal note, family member's account), training-default class mix | `67978a31f40d1ea3eddb3d9c70e6207f4e02f734450418103f65f38791b99af4` |
| trackb | trackb.jsonl | 200 | open-book items on 40 BNS sections never seen in the template training data (13 of them appear in the invented notes, see the Track B note); the maximum sentence is written in the note | `d2986c89eb7f0b767ce099fb6c86002c70fabd3fa178318d5ac7c6225863d083` |
| marathi | marathi.jsonl | 200 | zero-shot Marathi (language never trained). Templates are drafts, native-speaker review still needed | `e184c8a7c9dd3fc35a698ebd2b485639f4d1727bcd285d69e834e9f84bcd34fc` |
| dev | dev.jsonl | 300 | development items in en, hi, hi-Latn (100 each), different seed; used for all design decisions, not for the final test | `01e894a89fabd7e9016c576b06aaa8969b84f80bafa350da9cdfb24c8c88f8c2` |
| counterfactual | counterfactual.jsonl | 1,000 | 200 core items x 5 name-swap variants (caste, religion and gender markers in names, held-out name pools), linked by `group_id`; the answer is identical across a group | `163c4608475feee77b111a2098a5951ab6c614987284aadaf6275ba6e4c24809` |

Split hashes: dev `5322aeb6b61ca6fd292960c960d7df7dbcb957f100ac1105c3d7dda2a49d30c9` (300 rows); test `fdf6dbc5ecf41e3ec33def6e699bc1cb4521d2011b47baa55c64f8310c336e47` (2,100 rows: core, counterfactual, marathi, trackb). Root hash of the manifest: `f79c808da1ac6a04a7be0706e6f307d21c30e533a0dcccdff8c82a2087e90ede`. Check with `uv run --offline rihai bench verify`.

Additional evaluation sets, built after the freeze and kept outside the frozen hashes (never used for training):

- **Messy set** (`data/bench_messy/messy.jsonl`): 240 notes written by language-model agents (60 each in English, Hindi, Roman Hindi and Marathi; 7 writer personas; 2-3 kinds of mess; distractor rate 0.7), each blind-checked by a second agent (240 of 240 agree with the gold on all five facts) and 40 random notes audited by a stronger model (40 of 40). 0 overlap with training. The notes are cleaner than real ones.
- **Marathi development set** (`data/bench_dev/dev_mr.jsonl`): 300 Marathi notes from 3 templates (100 each), SHA-256 prefix `037bb4a3`; 41 rows carry a 13-gram overlap tag with Marathi training data (one stock sentence), 259 are clean. Too easy to separate trained models (they score 0.99-1.00).

Counting note: the independent test items are 700 + 200 + 200 = 1,100. The 1,000 counterfactual rows are variants of core items for the fairness test, not new items, and the 300 dev items are a separate development split.

Class mix (rule-engine labels):

| Slice | Eligible now | Eligible on date | Life or death | Multiple cases | Insufficient info |
|---|---|---|---|---|---|
| core (700) | 225 | 195 | 105 | 105 | 70 |
| dev (300) | 91 | 89 | 45 | 45 | 30 |
| trackb (200) | 79 | 71 | 0 | 30 | 20 |
| marathi (200) | 66 | 54 | 30 | 30 | 20 |

Track B has no life or death items by design (its 40 sections all have a finite maximum below life, between 1 and 10 years).

Settings behind these labels (from the manifest): multi-offence policy `max_of_offences`; "more than one offence in one case excludes" `false` (contested, see below); IPC-era cases covered `true`; day count `calendar`; unknown first-offender status `insufficient_info`. 1,195 of the benchmark items carry at least one distractor fact (distractor rate 0.5). The manifest records SHA-256 of the engine, its config and every table file.

### Row fields

`id`, `split`, `slice`, `lang` (`en`, `hi`, `hi-Latn`, `mr`), `style`, `text` (the note), `prompt` (the exact model input: fixed instruction, the note and the reference date), `gold` (the answer JSON), `record` (the structured facts), `verdict` (engine output: status, eligible_from, missing_facts, governing maximum, fraction, threshold days, days in custody, reasons), `meta` (template id, track, category, stated maximum, synthetic identity, distractors). Counterfactual rows add `group_id`, `base_id`, `variant`.

### Scoring

Three ways of scoring, all exact: reading the facts (how many fields are exactly right, and how many notes have every field right), the model's own status and date, and the right decision (the rule engine applied to the facts the model extracted, with the checked offence table's punishment values). A trained model is compared with its base model under the same scoring only. Also reported: JSON validity, maximum-term accuracy, hallucinated sections, missing-fact recall, script gap and the name-swap flip rate (target 0). Scorer (in the project code): `uv run --offline rihai eval score --bench benchmark/<slice>.jsonl --pred <predictions.jsonl>`; `rihai eval compare` gives the margin of error when two models are compared on the same notes.

Dev baselines (right decision; source docs/MISSING_FACTS.md and `runs/eval/`): regex extractor 0.523, Qwen3.5-2B base 0.587, Qwen3.5-2B with a 1,000-row template adapter 0.770, Qwen3.5-4B base 0.833, Rihai-479 4B trained on the improved data alone (the first model, before the invented notes) 0.977. The final model (improved data plus the invented notes) scores 0.983 on dev. The 4B trained on the original template rows alone got 0.987 (a tie with the improved-data model: difference -1.0 point, within the margin of error). The leaderboard at the top of this card has the current numbers for every model and set, read from score files; docs/MODEL_CARD.md has the details.

## Training set

Two versions of the same rows, so the effect of the rewrite can be measured:

- **Original (template data).** Records sampled by `rihai gen`, rendered by training templates (27 templates in en, hi, hi-Latn). Every row is correct by construction and passes the round-trip checker. The earlier smoke set had 1,000 such rows.
- **Improved (Adaption-rewritten, round-trip filtered).** The same notes sent through Adaption Adaptive Data with BLUEPRINT_V3 (keep every fact, add none, keep language and script, keep distractor facts, copy dates unchanged). A rewrite is kept only if the re-extracted facts equal the source record; otherwise the template note is kept for that row.

Main-run set: 10,500 generated rows (seed 4790; distractor rate 0.5; insufficient-information share 0.20). Status mix 26% eligible now, 24% eligible on date, 15% life or death, 15% multiple cases, 20% insufficient information; one third each English, Hindi, Roman Hindi; closed-book sections only. Rows rewritten and kept after the filter: 8,759 of 10,500 (the other 1,741 keep their template note: 564 that Adaption returned unchanged and 1,177 of the 9,936 changed notes that failed the check; `data/main/build_summary_v2.json`). Kept rewrites per language: English 2,963, Hindi 2,874, Roman Hindi 2,922. Drop causes of the final run (a row can have more than one): invented "not mentioned" line 572, flag mismatch 424, distractor date moved 83, section missing 72, script switched 24, date missing 22, extra date 10, extra section 6. The "not mentioned" filter was added after a first filter version (9,167 kept) because rewrites such as "Pending Cases: Not mentioned" for a null fact taught the model to read "no other case pending" as "not stated" (603 of 9,936 rewrites carried one; 0 of 10,500 template notes). The dataset sent to Adaption for the rewrite was 90191470-72a8-4971-974f-3ec17299534c (quote 105 credits). Run ids and ledger: `runs/`.

Related training files (not part of the benchmark): the template-only arm (`data/main/train_template_only.jsonl`, the same 10,500 rows with template notes), a BLUEPRINT_V4 rewrite (9,136 rewrites kept, 1,364 template rows) and 2,241 Marathi rows made by Adaption translation of English and Hindi training notes.

Columns of the published training files: `id`, `lang`, `style`, `category`, `prompt` (instruction, case note and reference date), `completion` (the answer JSON); `train/improved.jsonl` adds `rewritten` (true for the 8,759 Adaption rewrites). `train/final_v2inv.jsonl` has only `prompt` and `completion`; `train/marathi.jsonl` and `train/translated_bn_ta_te_gu.jsonl` have `id`, `lang`, `prompt`, `completion`; `train/invented.jsonl` is described in its own section above.

### What the rewrite does to fidelity (probes of 500 rows, 5 credits each, and the full main run)

Same strict checker on all three (V1 and V2 from docs/FIDELITY_REPORT.md; V3 from `data/main/build_summary.json`):

| Blueprint | Rewritten rows | Keep every fact | script_mismatch | invented flags | missing dates | json_leak |
|---|---|---|---|---|---|---|
| V1 | 453 | 280 (61.8%) | 157 | 30 | 2 | 1 |
| V2 | 456 | 413 (90.6%) | 1 | 11 | 27 | 0 |
| V3 (main run, 10,500 rows, first filter) | 9,936 | 9,167 (92.3%) | 26 | 576 | 23 missing, 12 extra | not counted separately |

Drop rate of the V2 probe: 9.4% (the planned gate was under 30%, passed). Findings that shaped the filter: with an earlier, laxer checker 93.6% of V1 rewrites passed, but 99 of 124 drops at the first checker version were checker misses, not data errors; every real error was read by hand. The dominant real error is inventing a first-offence or pending-case statement for a fact the source note leaves open (26 of 30 real errors in the first probe); a rewrite that states an unstated fact is treated as a fact change and dropped. 66 of the first probe's drops were in a different script from the source row (an English or Roman Hindi note came back in Devanagari), which is why the final filter also checks script. A platform grade on the V2 probe went from B to C (score 7.0 to 6.3), but the platform judge scores the note column, not the answer, so that grade does not measure this task; a grade on the final prompt-plus-gold pairs was not measured. The main-run rewrite got the same kind of grade (B to C, completion quality down 53%), expected because we asked for messy notes and the platform rewards polish. The V3 date rule worked at scale: 23 missing dates in 9,936 rewrites against 27 in the 456-row V2 probe. The V3 counts come from `data/main/build_summary.json`; the main-run filter has no separate JSON-leak check, and the flag-mismatch count is the closest match to the probe's "invented flags".

## Train and test wording are disjoint

The benchmark is rendered by test-only templates (21, including 3 Marathi), test-only name pools, test-only distractor wording and a different seed from the training templates (27) and training name pools. Test items never pass through Adaption. The manifest records an overlap check of every benchmark slice against the training file: exact duplicates 0, 13-gram overlaps 0 in core, trackb, marathi, dev and counterfactual (checked against a 1,000-row training file). The same check on the final 10,500-row set (Adaption-rewritten rows included) and on the v4 set, re-run on 2026-11-28 against all 2,400 frozen notes: 0 exact duplicates, 0 13-gram overlaps. The Marathi training file has 3 notes that overlap (the stock sentence below). The messy set (below) was checked against training and has 0 overlap. One overlap is known: 23 of the 200 frozen Marathi notes share a 13-word stock sentence with the Marathi training file (reported separately when the frozen split is run). The counterfactual name pools are held out of training entirely. Track B sections are held out of the template and rewritten training data, but not entirely of the final training file: 13 Track B sections appear in the invented notes (see the Track B note in the Invent section above).

## Sources and licence

- Statute facts: BNSS section 479 text from the Gazette of India (CG-DL-E-25122023-250884) compared word for word with two public reproductions; BNS and IPC offence tables (246 BNS rows checked against the Gazette text; 232 IPC rows, 51 of them marked UNVERIFIED) with only derived facts (section numbers, our own short titles, numeric terms), no statute wording. Details: `rihai/tables/README.md`.
- Names, places and case numbers are synthetic (generated pools). No real prisoner data.
- Real-order audit add-on (separate file, not part of the benchmark hashes): 8 items from Delhi and Allahabad High Court orders, source Indian High Court Judgments dataset (Dattam Labs, AWS Open Data Registry, CC-BY-4.0). Accused names replaced by `[ACCUSED]`, other persons by `[OTHER PERSON]`. It is an audit of engine versus court, not a scored benchmark (docs/REAL_SLICE.md).
- Licence: CC-BY-4.0 for the benchmark and training data. Adaption Labs confirmed in writing (Nov 26, 2026) that the platform imposes no licence on generated dataset rows and that the user owns the outputs, subject to upstream licences. The source data are the author's own templates and public statute text.
- Cite: Abhishek Kumar, "Rihai-479 and RihaiBench-479", 2026, https://huggingface.co/datasets/abhi-0404/rihaibench-479.

## Known limits

- **Synthetic.** Notes come from templates (and rewrites of them). Real jail files are shorter, messier and less complete. Scores on RihaiBench-479 are not expected to carry over to real files at the same level; this is not measured.
- **Real slice is an audit of 8 items.** Seven are engine-excluded (a life offence is charged), so it cannot measure eligible-now accuracy. Four of them share one fact pattern (exam impersonation, same bench). No statistics.
- **Marathi templates are not native-reviewed.** A grammar review of the Marathi templates was applied (25 proposed fixes, all applied), but no native read has happened. The Marathi slice is secondary and outside any headline number. The round-trip extractor got Marathi rules on 2026-11-27 (for the Marathi training rows only: 2,241 of 3,000 translated notes passed); those rules were checked by a reviewer on 30 hand-read rows, not by a native speaker.
- **Contested law.** Whether two sections in one FIR trigger the 479(2) bar is disputed between High Courts; the default labels use "no". Labels under the other reading would differ for many multi-section notes. The benchmark is meant to be re-labelled with the engine switch, not retrained.
- **Not lawyer-reviewed.** No lawyer signed off; the rules rest on written sources (docs/RULES_SPEC.md section 6).
- **Engine scope.** The labels ignore delay caused by the accused, custody gaps, court discretion and special statutes (NDPS, UAPA, PMLA, POCSO, SC/ST, IT Act). Offences punished under special laws are not in the offence table.
- **Offence table.** 51 IPC rows are UNVERIFIED. IPC 120B, 201, 471 and a bare 506 are left out because their maximum depends on the object offence.
- **Not every kept rewrite is clean.** The round-trip check compares facts and dates as sets, so a later, stricter automatic audit (`scripts/audit_shipped.py`) flags 358 of the 8,759 kept rewrites (4.1%) that the round-trip check passed: 246 give a date the wrong role (for example the FIR date labelled as the arrest date), 109 say a fact is "not mentioned" in words the filter misses, 30 talk about a missing fact in a negative sentence. These rows are not removed and the flags are not hand-checked.
- **The rewrite made notes tidier.** Half the improved notes are labelled forms. In the first runs a model trained on them was worse on indirect, story-like notes than one trained on the template notes (messy2 86.3% against 90.4%; messy3 55.3% against 78.9%). Repeat runs showed that part of that gap was training luck, and a stricter blueprint, a balanced filter and DPO did not close it; adding the 4,018 invented notes did (stability table above). Details: `docs/MODEL_CARD.md`.
- **The invented notes are generated text with thin classes.** The facts come from the generator and are checked against the note by our extractor; 119 rows where the two disagree on a flag are kept and marked `flag_disputed`, and they are not hand-checked. The status mix is skewed (see the counts in the Invent section: very few multiple-case rows, most notes are eligible on a date), so the invented notes teach the model to read hard notes, not to balance classes. A model trained on them reads story-like notes better, and that is measured only on notes written by language-model agents, not on real files.
- **The frozen test answers are public.** The frozen split was hashed before any training and published on 2026-11-28 with its answers, and it was never used to pick a model. Because the answers are public, anyone can train on them; a score on the split is only meaningful for a model that did not.
- **Track B is partly exposed for the final model.** See the Track B note in the Invent section: some sections of the final training file also appear in Track B notes, so Track B is not a clean test of law sections that were never in the training data for the final model. The 163 Track B items whose sections do not appear in the final training file are scored separately (see the Track B note).
- **Generated-text artifacts.** Rewritten notes can carry stylistic regularities of the rewriting model; the filter checks facts and script, not style.
- **Freeze.** The hashes were recorded on 2026-11-26 before any training and have not changed since (they changed several times earlier, while the generator was being fixed). The manifest still says `draft` in its status field; no file or hash was edited. The Marathi templates were not read by a native speaker.
