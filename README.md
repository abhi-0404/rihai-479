# Rihai-479

**A 4B open model that reads messy jail case notes (English, Hindi, Hinglish; tested on Marathi too) and picks out the undertrials the law already says can be considered for bail. On our 700-note frozen test set, wrong bail decisions fall from 17.1% (untrained model) to 1.1% (final model, 98.9% right). Three separate training runs agree: 98.9 / 98.4 / 97.9%.**

- **What is synthetic:** every training and test note (templates, notes rewritten or invented by a language model, agent-written for the messy sets). They look like jail records but are not real files; accuracy on real jail files is unknown.
- **What is real:** 8 real High Court orders, an audit and not a score. The final model gave a usable answer on 4 of 8 under the strict reading, and the app's later fix (made after seeing these orders) gets all 8 ([the 8 orders](docs/assets/real_orders.md)). The court granted bail in 6 of the 8 and the rule engine disagrees with the courts on most of them, so a lawyer reviews every case. Plus a pre-registered test on 25 more real orders, scoring how each fact is read: facts read right 76 of 97 for Rihai-479, 57 of 97 untrained; with 29 more orders added later the same way, 169 of 208 against 136 of 208 ([docs/REAL_ORDERS_TEST.md](docs/REAL_ORDERS_TEST.md)).
- **Known weakness:** on the 114 hardest notes the final model reads 81.3% right and an untrained 27B model given the full rule reads 98.2% (it reads these better). A version 1.1 retrain with generated jail-register notes was tried and stopped: the generated notes failed our quality check (too few usable notes, too little Hindi), so no v1.1 model was trained and the numbers on this page are v1.

![Rihai-479 results: wrong bail decisions 17.1% to 1.1% on 700 frozen test notes; fresh notes 71.3% to 99.5% (27B: 91.2%); level with a model 7 times larger, 98.9% vs 97.9%; typos and scan errors 80.2% to 96.4%; Marathi, never trained, 87.5% to 100%](docs/assets/charts/results_card.png)

![Wrong bail decisions on the 700 frozen test notes: untrained 17.1%, prompts and 9B 12.0-18.1%, untrained 27B with rule 2.1%, Rihai-479 1.1-2.1%](docs/assets/charts/headline_core.png)

**Try it:** [Explainer, 90 s](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/demo/rihai479_explainer.mp4) | [Demo video, 2.5 min](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/demo/rihai479_demo.mp4) | [Browser demo (Space)](https://huggingface.co/spaces/abhi-0404/rihai-479): check one person, or screen a whole jail list (CSV) at once, no install | [Kaggle notebook](https://www.kaggle.com/code/abhi040404/rihai-479-demo) (T4 run on 15 Dec, 50 development notes: Rihai-479 right on 50, untrained 4B right on 41) | [Verify every number](https://www.kaggle.com/code/abhi040404/rihai-479-verify-every-number) (Kaggle, CPU, 84 s: all 1,659 numbers in the main results recomputed and checked; the 17 Dec fresh test ships its raw answers and check commands). Model: [Hugging Face](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b), [Kaggle](https://www.kaggle.com/models/abhi040404/rihai-479). Data: [Hugging Face](https://huggingface.co/datasets/abhi-0404/rihaibench-479), [Kaggle](https://www.kaggle.com/datasets/abhi040404/rihaibench-479).

Entry for the Adaptive Intelligence Challenge (HackCulture x Adaption Labs). Solo entry by Abhishek Kumar. It is a screening aid: a person checks every result. It is not legal advice and it never decides anything alone.

| Test set | Notes | Untrained 4B | Rihai-479 (run 1) | Gain, 95% interval, exact test |
|---|---|---|---|---|
| Frozen core test | 700 | 82.9% | 98.9% | +16.0 points (95% interval +13.3 to +18.7; p = 4e-34) |
| Hardest notes (messy3) | 114 | 66.7% | 80.7% | +14.0 points (95% interval +4.4 to +23.7; p = 0.011) |
| Track B, all items (frozen) | 200 | 86.5% | 93.0% | +6.5 points (95% interval +1.0 to +12.0; p = 0.035) |
| Track B, clean items (frozen) | 163 | 86.5% | 91.4% | +4.9 points (95% interval -1.2 to +11.0; p = 0.185, within the margin of error) |
| Marathi, never trained (frozen) | 200 | 87.5% | 100.0% | +12.5 points (95% interval +8.0 to +17.0; p = 6e-8) |
| Fresh notes made after training (jail register, remand orders) | 216 | 71.3% | 99.5% | +28.2 points (95% interval +22.2 to +34.3; p = 9e-19); runs 2 and 3: 100.0% and 99.5%; untrained 9B: 91.7%; untrained 27B with the rule: 91.2% |
| Fairness: decision changed when only the name changed (lower is better) | 200 notes, 5 names each | 6.5% | 0.5% | 6.5% to 0.5%: 13 notes changed before training, 1 after |

**Fresh notes, made after training.** On 17 Dec, after all training, Adaption Invent a Dataset wrote 400 new notes in real-world formats (jail register entries with u/s, DOA, JC and PS, remand-order snippets, legal-aid lawyer diaries, family messages; English, Hindi and Roman Hindi; 40 credits). We kept 216: every offence section is in our tables, no 13-gram overlap with any training or test file, and a second, blind reading of each note had to agree with the generator's facts (75 disagreements dropped, so the most ambiguous notes are not in this set). Labels come from our rule engine. Untrained 4B: 71.3% right; Rihai-479: 99.5%, 100.0% and 99.5% (runs 1 to 3), +28.2 points for run 1 (95% interval +22.2 to +34.3; 61 notes fixed, 0 broken; p = 9e-19). An untrained Qwen3.5-27B, about 7 times larger, given the full rule in the prompt, reaches 91.2% on the same notes: Rihai-479 is ahead in all three runs (run 1 +8.3 points, 95% interval +4.6 to +12.0; 19 notes right only for Rihai-479, 1 only for the 27B; p = 4e-5). An untrained Qwen3.5-9B reaches 91.7% (90.3% with worked examples in the prompt); Rihai-479 run 1 is ahead by +7.9 points (95% interval +4.2 to +12.0; p = 8e-5). Safety: the untrained 4B showed 7 people charged with a life-or-death offence (excluded by law) as eligible; Rihai-479 did that 0 times in all three runs, and wrongly said "eligible now" once in 648 answers (run 3). The 216 notes, every model's raw answers and the commands to recompute these numbers: [rihaibench-479/fresh](https://huggingface.co/datasets/abhi-0404/rihaibench-479/tree/main/fresh). Only 10 of the 216 are eligible now, so this set tests reading the facts more than the rare eligible-now case.

**Messy typing and scan errors.** We added typos, dropped or doubled letters, case changes, lost punctuation and line breaks to the 700 frozen core notes (about 5% of words changed; rebuild the exact notes with `scripts/make_noisy_bench.py`, seed 479). Dates, numbers and section numbers stay exact, so the right answers do not change; 14 notes where a date written in words was touched were left out, leaving 686. Right decisions with the noise: untrained 4B 80.2%, Rihai-479 96.4%, 95.9% and 95.2% (runs 1 to 3); on the same 686 notes without noise: 83.4% and 99.0%, 98.5%, 98.0%. The noise costs both models about 3 points, and the trained model keeps its lead (run 1 +16.2 points, 95% interval +13.3 to +19.1; p = 8e-28).

**Real court orders (pre-registered).**

The one test on real documents. On 19 Dec we took 25 public High Court bail orders (2024-2026, 11 High Courts, found on Indian Kanoon), copied only the passages that state the facts, replaced every name with "the accused", and wrote down the right answer for each fact. The protocol, the 25 inputs and the SHA-256 of the answers were pushed to GitHub before any model saw the orders ([pre-registration commit](https://github.com/abhi-0404/rihai-479/commit/a98782d79b139a1a0977a4753096b45cb5c3c680)). We score how well each fact is read, not the bail decision, because courts use discretion the rule engine does not model. Orders under special laws (NDPS, UAPA, POCSO, money laundering) are included and scored on the same facts; their own sections are outside our offence tables, so they are not part of the sections check.

| Fact read right | Orders scored | Untrained 4B | Rihai-479 (run 1) |
|---|---|---|---|
| IPC/BNS sections (exact list) | 25 | 7 | 17 |
| Custody start date | 25 | 18 | 24 |
| First-time offender | 25 | 17 | 19 |
| Other pending cases | 22 | 15 | 16 |
| All four facts | 97 facts | 57 | 76 |

The untrained model gave an answer that could not be read on 6 orders, Rihai-479 on 1. Under the strict output format, only 5 of Rihai-479's 25 answers pass as written (untrained: 13), because it records special-law charges such as NDPS under their own law name, which that format does not allow; the app reads these answers and sets those charges aside for a lawyer. Rihai-479's most common slips: reading "habitual criminal" or "previous history" as a past conviction, and answering "not stated" where the order does mention other cases.

**Set 2, added after these results, pre-registered the same way.** After set 1, the owner asked for a larger test, so the other 29 orders that passed the same eligibility check were added with the same method, and their labels were pushed before any model run ([set-2 pre-registration commit](https://github.com/abhi-0404/rihai-479/commit/a43249aa4ee54e84bf04e235a170d043dcc22e14)). Set 1 had capped repeated patterns; set 2 has no caps and leans on them (9 NDPS-only, 6 money-laundering and 6 Allahabad exam-impersonation orders), so set 1 stays the headline.

| Fact read right | Set 2: orders scored | Untrained 4B | Rihai-479 (run 1) | Both sets: orders scored | Untrained 4B | Rihai-479 (run 1) |
|---|---|---|---|---|---|---|
| IPC/BNS sections (exact list) | 27 | 15 | 23 | 52 | 22 | 40 |
| Custody start date | 27 | 24 | 25 | 52 | 42 | 49 |
| First-time offender | 29 | 23 | 27 | 54 | 40 | 46 |
| Other pending cases | 28 | 17 | 18 | 50 | 32 | 34 |
| All four facts | 111 facts | 79 | 93 | 208 facts | 136 | 169 |

Over all 54 orders the untrained model gave an unreadable answer on 9, Rihai-479 on 1. Rihai-479's clearest weakness on real orders is other pending cases: on set 2 it answered "not stated" in 9 of its 10 misses on that fact, mostly where the order says there is no other case.

Limits: court orders are not jail case notes. The right answers were written by two independent readings by AI models (they agreed on 97 of 100 facts in set 1 and 111 of 116 in set 2; the 8 disagreements are not scored), not by a lawyer or a person, and no model under test wrote them. 54 orders; set 2 has one run per model. Runs 2 and 3 of the final model, added after these results on the same 25 orders with the same answers and scorer: 77 and 79 of 97 (run 1: 76), so the set-1 gain holds in all three training runs (`scripts/score_real_orders_runs23.py`). A paired check, added after these results and not pre-registered: of the 208 facts, Rihai-479 read 41 right that the untrained model missed, and the untrained model read 8 right that Rihai-479 missed (exact McNemar test, p = 0.000002). Facts from the same order are not independent, so read this as strong but approximate. Protocol and full results: [docs/REAL_ORDERS_TEST.md](docs/REAL_ORDERS_TEST.md).

Gain is Rihai-479 run 1 minus the untrained 4B on the same notes, with the 95% interval from resampling the notes and the exact McNemar test ([docs/assets/final_tables.md](docs/assets/final_tables.md), section "Paired comparison"). An interval that includes zero means the gain could be chance.

**How it compares with bigger models.** On the 700 frozen core notes the trained 4B (98.9 / 98.4 / 97.9%, three runs) is level with an untrained Qwen3.5-27B, about 7 times larger, given the full rule in the prompt (97.9%), and above every other baseline we ran, including the untrained 9B (88.0% at best). On 216 fresh notes written after training in real-world formats (jail register, remand orders), the 4B is ahead of the same 27B in all three runs (99.5 / 100.0 / 99.5% against 91.2%; run 1 +8.3 points, 95% interval +4.6 to +12.0, p = 4e-5). On the 114 hardest notes the 27B still reads better (98.2% against 80.7%): the gap the next version must close. Full comparison with intervals under "Bigger models" below. Every figure except the 17 Dec fresh, noise and abbreviation-step tests is in [runs/eval/final_results.json](runs/eval/final_results.json); those tests have their own files and commands.

## The problem, in 30 seconds

On 31 December 2023, 3,89,910 of India's 5,30,333 prisoners (73.5%) were undertrials, not convicted of anything, and 1,19,654 of them had been held for more than a year (NCRB, [Prison Statistics India 2023](https://www.ncrb.gov.in/uploads/files/PSI-2023.pdf)). Section 479 of the BNSS says an undertrial who has served half of the maximum sentence (one third for a first offender) must be considered for release on bail. The Supreme Court told jail superintendents in August 2024 to apply it ([order of 23 Aug 2024](https://www.livelaw.in/top-stories/supreme-court-allows-benefit-of-section-479-bnss-to-undertrials-in-cases-registered-before-july-1-2024-267487)). The government told Parliament that, as of 26 Nov 2024, 951 undertrials had been identified as eligible and 334 released on bail under it ([ETV Bharat](https://www.etvbharat.com/en/!state/west-bengal-uttar-pradesh-madhya-pradesh-release-maximum-undertrial-prisoners-serving-long-detention-centre-enn25040205080)).

The bottleneck is reading. The facts sit in messy notes in Hindi, Roman Hindi and English. Rihai-479 helps find the people the law already says can be released on bail, for a person to check.

### What one legal-aid worker can do

Every number below is already measured in this repository; the only new thing is plain arithmetic, shown in the row. The test notes are synthetic, so this shows how well the model reads notes, not how many people would be freed. The model runs offline, without a GPU.

| What | Number | Where it comes from |
|---|---|---|
| Reading speed on a CPU machine, no GPU | median about 109 seconds per note (Q8_0 file, measured on a Kaggle CPU machine) | the "Offline use" line under Results below (also [docs/MODEL_CARD.md](docs/MODEL_CARD.md)) |
| Notes one machine reads in an 8-hour day | about 264 notes (28,800 seconds divided by 109 seconds, one note at a time) | arithmetic on the row above |
| People eligible now on the 700 core test notes, found by the final model | 222, 223 and 220 of 225 in its three runs (missed 3, 2 and 5); the untrained 4B found 185 and missed 40 | misses: [docs/assets/error_direction.md](docs/assets/error_direction.md); the 225 is the number of "eligible now" labels in [bench_frozen/core.jsonl](bench_frozen/core.jsonl) |
| People eligible now on the 216 fresh notes, found by the final model | 10 of 10 in all three runs (missed 0); the untrained 4B found 8 and missed 2 | per-note scores in [runs/eval/qwen3.5-4b__v2inv/zero_shot/fresh/scores/per_item.jsonl](runs/eval/qwen3.5-4b__v2inv/zero_shot/fresh/scores/per_item.jsonl) (run folders `qwen3.5-4b`, `qwen3.5-4b__v2inv`, `-r2`, `-r3`); the 10 of 216 is stated in this page |
| Eligible people the government says were identified nationally, 26 Nov 2024 | 951 identified, 334 released on bail | ETV Bharat report linked in "The problem, in 30 seconds" |
| Machine time to read 951 notes at that speed | about 29 hours (951 times 109 seconds, 103,659 seconds) | arithmetic on the rows above |

## How it works

![How Rihai-479 works: case note, model reads the facts, rule engine decides, a person checks](docs/assets/charts/flow.png)

- The model only extracts facts: offence sections, custody start date, past convictions, other cases, and what is missing. If a fact is not in the note it should say so instead of guessing.
- A published rule engine ([rihai/rules/bnss479.py](rihai/rules/bnss479.py), every rule sourced in [docs/RULES_SPEC.md](docs/RULES_SPEC.md)) decides. Every label in our data is computed by that engine, never written by a language model. A change in the law is a config change, not a retrain.
- Statuses: `ELIGIBLE_NOW`, `ELIGIBLE_ON_DATE`, `EXCLUDED_LIFE_OR_DEATH`, `EXCLUDED_MULTIPLE_CASES`, `INSUFFICIENT_INFO`.

## Results

"Right decision" means: the rule engine, applied to the facts the model extracted, gives the same status as the gold answer. All sets are synthetic notes held out from training. "Untrained" is Qwen3.5-4B before any training. The final model is Rihai-479.

**Headline: fewer wrong bail decisions.** On the 700-note frozen core test set (hashed before training), wrong decisions fall from 17.1% (untrained) to 1.1% (final model, run 1: 98.9% right). Getting every fact exactly right goes from 8.6% to 98.4%. Three separate training runs agree: core 98.9 / 98.4 / 97.9% right.

**Which way the mistakes go.** On the 700 core notes the untrained model says "eligible now" wrongly on 16 notes and misses 40 people who are eligible now; the final model (run 1) does so on 1 and 3 notes (runs 2 and 3: 4 and 2, then 3 and 5). On the 114 hardest notes the final model never wrongly says "eligible now" (0 of 114, in all three runs); of its 22 wrong decisions there (run 1), 9 are people eligible now whom it does not flag (9 and 12 in runs 2 and 3), mostly by answering "not enough information" (7 of the 9 in run 1) ([docs/assets/error_direction.md](docs/assets/error_direction.md)).

**Prompting the 4B cannot close the gap.** The untrained 4B with the full rule written into the prompt gets 87.1% on core, and with worked examples 81.9%. On Track B (200 notes): rule in prompt 89.0%, worked examples 86.0%, untrained 86.5%, final model 93.0 / 95.0 / 95.0% (three runs).

**Bigger models.** An untrained model twice the size (Qwen3.5-9B) gets 84.7% on core, and 88.0% with worked examples in the prompt; the trained 4B is clearly ahead (run 1: +10.9 points over the 9B with worked examples, 95% interval +8.6 to +13.4; runs 2 and 3 score 98.4% and 97.9%). An untrained Qwen3.5-27B (about 7 times larger, 4-bit, run on two GPUs) with the full rule in the prompt gets 97.9% on core: level with the trained 4B. On the 114 hardest notes the bigger models read better: the 27B scores 98.2% against 80.7%, and the 9B is slightly ahead (within the margin of error).

**A language it never saw in training.** Marathi (200 notes): untrained 87.5%, final model 100% in all three runs. The final model was trained on English, Hindi and Roman Hindi only; Marathi was tested but never trained on. These notes are template-style, the easy end.

**Fairness.** Swapping the person's name changes the decision on 6.5% of notes for the untrained model and on 0.5% for the final model.

**Hardest 114 notes (messy3).** Untrained 66.7%, rule in prompt 70.2%, worked examples 72.8%, final model mean 81.3% (three runs). Be careful with this one: the gain over worked examples on these hardest notes (+7.9 points in the same run) is within the margin of error, so it could be chance. An untrained model twice the size (Qwen3.5-9B) scores 82.5% here, or 84.2% with worked examples: also within the margin of error of the final 4B model, so on these notes the 4B model matches a model twice its size but does not beat it.

The tables below give the detail. Untrained Qwen3.5-4B against the final model Rihai-479 (run `v2inv`):

| Test set | Notes | Untrained 4B | Rihai-479 |
|---|---|---|---|
| Practice (dev), clean notes | 300 | 83.3% | 98.3% |
| Messy notes | 240 | 80.0% | 94.2% |
| Messy, second set (messy2) | 240 | 85.8% | 93.3% |
| Hardest, story-like notes (messy3) | 114 | 66.7% | 80.7% |

- **Stability.** Three training runs with the same recipe (runs 1-3), scored on the same notes:

| Test set | Run 1 | Run 2 | Run 3 | Mean | Range across reruns |
|---|---|---|---|---|---|
| Practice (dev) | 98.3% | 98.7% | 98.3% | 98.4% | 98.3-98.7% |
| Messy | 94.2% | 95.8% | 94.6% | 94.9% | 94.2-95.8% |
| Messy, second set (messy2) | 93.3% | 94.6% | 93.8% | 93.9% | 93.3-94.6% |
| Hardest, story-like notes (messy3) | 80.7% | 82.5% | 80.7% | 81.3% | 80.7-82.5% |

  The gain is not luck of one run.
- **Frozen test sets** (hashed before any training, published Nov 28, never used to pick a model). Run 1 of the final model against the untrained model on the same notes (the other two runs are in the headline above):

| Frozen test set | Notes | Untrained 4B | Rihai-479 |
|---|---|---|---|
| Core (template-style notes) | 700 | 82.9% | 98.9% |
| Track B, all | 200 | 86.5% | 93.0% |
| Track B, only the 163 items whose law sections never appear in the training data | 163 | 86.5% | 91.4% |
| Marathi | 200 | 87.5% | 100.0% |

  Name swap: the same note with five different names (200 notes, 1,000 variants). The decision changed for 1 of the 200 notes.
- **Hardest notes against prompt-only baselines** (114 notes, same untrained model, no training): 66.7% untrained, 70.2% with the rule written in the prompt, 72.8% with worked examples in the prompt, 81.3% for the final model (mean of 3 runs). On the same run, the final model is 7.9 points above the worked-examples prompt (80.7% against 72.8%).
- **Where the gain is not clear.** The Track B gain on the 163 clean items (86.5% to 91.4%) is within the margin of error, and so is the gain over worked examples on the hardest notes: both could be chance. The other gains in the tables above are well outside the margin of error. Core and Marathi notes are template-style and easy, so read them as the easy end. The hardest set also guided which invented training data we kept, so treat it as a check set, not a clean test.
- **Offline use:** without a GPU, the Q8_0 GGUF takes a median of about 109 seconds per note (measured on a Kaggle CPU machine; a fast laptop may be quicker). Q8_0 matches the full model on the hardest notes (80.7% for both); the smaller Q4_K_M file scores 74.6% (it loses accuracy), so we recommend Q8_0.

How we measured: each set is scored per note, and models are compared on the same notes. "Margin of error" comes from resampling the notes (see the model card for the method). The scoring code is in [rihai/eval](rihai/eval).

## Links

| What | Link |
|---|---|
| Dataset and benchmark on Hugging Face | [abhi-0404/rihaibench-479](https://huggingface.co/datasets/abhi-0404/rihaibench-479) |
| Dataset and benchmark on Kaggle | [abhi040404/rihaibench-479](https://www.kaggle.com/datasets/abhi040404/rihaibench-479) |
| Model on Hugging Face | [abhi-0404/rihai-479-qwen3.5-4b](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b) |
| Model on Kaggle | [abhi040404/rihai-479](https://www.kaggle.com/models/abhi040404/rihai-479) |
| Kaggle notebook (runs the model on a T4) | https://www.kaggle.com/code/abhi040404/rihai-479-demo (source: [notebooks/kaggle_rihai479_demo.ipynb](notebooks/kaggle_rihai479_demo.ipynb)) |
| Live demo in the browser (rule engine, worked examples, no install) | https://huggingface.co/spaces/abhi-0404/rihai-479 |
| Code | [github.com/abhi-0404/rihai-479](https://github.com/abhi-0404/rihai-479) |

Cards: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

## How Adaption was used

- **Adaptive Data, Blueprint rewrite.** 10,500 template notes were rewritten to read like real jail records (FIR extract, para-legal visit note, family member's account, register entry) under a fact-keeping Blueprint. A round-trip check re-extracts the facts from every rewrite and drops any row whose facts changed: 8,759 rewrites were kept, the rest fall back to the template note. Blueprints were tuned on 500-row probes first ([docs/FIDELITY_REPORT.md](docs/FIDELITY_REPORT.md)).
- **Adaptive Data, Expand (adding languages).** Notes were expanded into Marathi (3,000 in, 2,241 kept) and into Bengali, Tamil, Telugu and Gujarati (42,000 in, 37,148 kept). This data was used in experiments (a Marathi model and a four-language model), not in the final model, which is why Marathi is a test of a language it never saw.
- **Adaptive Data, Invent a Dataset.** 4,018 hard, story-like notes with exact rule-engine labels (4,059 audited, 4,018 labelled; 0 13-gram overlap with every benchmark file). Adding them fixed the over-caution of the rewrite-only data and made training stable across runs.
- **AutoScientist.** Every model was fine-tuned on the platform (LoRA, SFT), 20+ runs used as controlled experiments, with the recipe pinned for the final model and repeated three times.
- **Visualize.** We gave Visualize the final model's results on the 354 hardest test notes (messy2 and messy3; a miss means not right in all three training runs) and its 14,518-row training data. It showed where the model still fails: jail welfare officers' list entries miss most (14 of 52 notes, 26.9%; overall 47 of 354, 13.3%), and notes with the jail abbreviations u/s, DOA, JC or PS miss 17.2% against 9.4% without them (30 of 174 notes against 17 of 180). Asked about the training data, it found none of those abbreviations; we checked all 14,518 rows: zero. This points to a gap in the training data. What we did: we added a step that writes u/s, DOA, JC and PS out in full before the model reads a note, with no retraining ([rihai/eval/normalize.py](rihai/eval/normalize.py)). Tested on Kaggle on all three training runs, right decisions on the hardest notes (messy3) rise in every run: 80.7% to 86.0%, 82.5% to 86.8% and 80.7% to 85.1% (17 notes gained, 1 lost across the three runs; run 1 paired 95% interval +0.9 to +10.5 points). messy2 moves from 93.3% to 94.6% in run 1, and the 700 core notes stay at 98.9% (none of them uses these abbreviations). In run 1, across both hard sets, 10 notes gained and 1 lost (exact test p 0.01). The step is not part of the release scores above, and the real fix is in the data: the next training set adds jail-register notes. Evidence: [docs/assets/visualize](docs/assets/visualize).

![Visualize: miss rate by case-note style on the 354 hardest test notes](docs/assets/visualize/b1_miss_rate_by_style.png)

**Credit ledger** (every call is logged in `runs/credits.csv`; credits as quoted by the platform before each call):

| Step | Credits | Used in the final model? |
|---|---|---|
| Blueprint rewrite, two 500-row probes | 10 | No: tests of the Blueprint |
| Blueprint rewrite, 10,500 rows (two Blueprint versions) | 210 | Yes: 8,759 rewrites kept after the fact check |
| Narrative rewrite, 500-row probe and 5,000 rows | 55 | No: experiment |
| Invent a Dataset, 200-row probe and 4,500 hard notes | 470 | Yes: 4,018 kept after the audit |
| Invent a Dataset, 400 fresh test notes (17 Dec, after training) | 40 | No: test only (216 kept) |
| Translate, 3,000 notes into Marathi | 30 | No: Marathi stays a never-trained test language |
| Translate, 10,500 notes into four languages, plus the dev set | 432 | No: the four-language variant hurt messy notes |
| AutoScientist, 25 training runs | 0 (no credit cost logged) | Yes: final run and its two repeats |
| **Total** | **1,247** | |

- **Our additions:** the round-trip filter, exact rule-engine labels, a checked offence table, and held-out sets that never pass through Adaption.

## Run it in 5 minutes

Needs Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                          # install
uv run --offline pytest -q -o addopts=""         # unit tests
uv run --offline rihai bench verify              # frozen benchmark hashes match the manifest
uv run --offline rihai demo                      # facts-only demo page at http://127.0.0.1:7860
```

(Drop `--offline` on the first run if the uv cache is empty.) `rihai demo` without a model gives a form where you type the facts and the rule engine decides. To also let the model read a note, serve the GGUF with llama.cpp and point the demo at it:

```bash
llama-server -m rihai-479-q8_0.gguf -c 4096 -t 8 --port 8080
uv run --offline rihai demo --endpoint http://127.0.0.1:8080/v1
```

The merged model weights (safetensors) are not released. The GGUF files (Q4_K_M and Q8_0, made from the merged LoRA model) are in the Hugging Face model repo under `gguf/`. Without a laptop, open the Kaggle notebook above. Other commands: `rihai gen` (generate gold-labelled notes), `rihai bench` (build, freeze, verify), `rihai eval` (score, compare, regex baseline), `rihai kaggle` (remote runs).

## Repository map

| Path | What is in it |
|---|---|
| [rihai/rules](rihai/rules) | Section 479 rule engine and its config |
| [rihai/tables](rihai/tables) | Offence tables (BNS and IPC): maximum term, life or death flag |
| [rihai/gen](rihai/gen) | Template note generator (English, Hindi, Roman Hindi) |
| [rihai/bench](rihai/bench) | RihaiBench-479 build and freeze |
| [rihai/eval](rihai/eval) | Scoring, paired statistics, regex baseline |
| [rihai/demo](rihai/demo) | Gradio demo and sample notes |
| [rihai/adaption](rihai/adaption) | Adaption API client |
| [bench_frozen](bench_frozen) | Frozen benchmark files and manifest |
| [scripts](scripts) | Data builds, runs, charts, release builders |
| [tests](tests) | Unit tests |
| [docs/RULES_SPEC.md](docs/RULES_SPEC.md) | Every legal rule encoded, with source |
| [docs/IDEA.md](docs/IDEA.md) | The idea |

## What did not work

We publish these because they changed what we shipped.

- **The first rewrite was too tidy.** Half the rewritten notes were labelled forms, and a model trained on them did worse on story-like notes than one trained on plain templates (messy3 55.3% against 78.9%). Template-only data also tied the Adaption rewrite on clean notes. A stricter Blueprint, a balanced filter and DPO did not fix it. Invent a Dataset did, and made training stable.
- **DPO** was rejected (dev 81.7%, and 45.6% on messy3 with an SFT loss).
- **Four-language model** (Bengali, Tamil, Telugu, Gujarati added) did better on translated notes but lost 9.6 points on messy notes.
- **A trained 9B model** (earlier data) did worse than the trained 4B on dev (92.7% against 97.7%), so the 4B is the release.

## Limits

- All notes are synthetic. Real jail files are shorter, messier and less complete; accuracy on them is unknown.
- Real court orders: only an audit. On 8 real High Court orders from 2 courts, the final model (all three runs) gave a usable answer on 4 under the strict benchmark reading, and those 4 match the rule engine on hand-checked facts. The other 4 failed for one reason: the model wrote a state-law charge with the code "UP", which the BNS/IPC format rejects. The app now sets such a charge aside for a lawyer to check, and then all 8 match. That fix was made after seeing these orders, so it is not a test result ([docs/assets/real_orders.md](docs/assets/real_orders.md)). The untrained model gets 4 of 8 either way. The engine and the courts disagree on most of these orders (the court granted bail in 6 of 8, mostly where the engine sees a life offence), so the app flags such cases for a lawyer's review.
- Jail-register shorthand (u/s, DOA, JC, PS) is missing from the training data, and on the hard test sets (messy2, messy3) notes written that way are missed most often (Visualize, above); the fresh set, which a blind second reading made cleaner, shows no such gap.
- No lawyer has signed off the rules. Whether "more than one offence in one FIR" excludes a person is disputed between High Courts; the default is a config switch.
- The engine counts every day from custody start. A court may exclude delay caused by the accused, so `ELIGIBLE_NOW` means only that the time threshold is met, not that bail will be granted.
- Marathi templates were reviewed by an AI reviewer, not a native speaker. 51 IPC rows in the offence table are marked unverified.
- On the frozen core test the trained 4B is level with the strongest model we tested (an untrained Qwen3.5-27B with the rule in the prompt, 97.9%) and above every other baseline; on the hardest notes the 27B is ahead. This is not a claim about any other system. We found no other open dataset for Section 479.

## Licence

Model weights: Apache-2.0 (the base model Qwen3.5-4B is Apache-2.0). Code: Apache-2.0 (see [LICENSE](LICENSE)). Dataset and benchmark: CC-BY-4.0. Adaption Labs confirmed in writing (Nov 26, 2026) that the platform puts no licence on exported weights or generated rows.
