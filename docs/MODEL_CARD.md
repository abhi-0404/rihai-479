---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language:
  - en
  - hi
  - mr
tags:
  - legal
  - india
  - bnss
  - bail
  - undertrial
  - information-extraction
  - hindi
  - roman-hindi
  - lora
  - peft
  - gguf
  - adaption
  - adaptive-data
  - hackculture
  - marathi
  - autoscientist
  - screening-aid
datasets:
  - abhi-0404/rihaibench-479
model-index:
  - name: rihai-479-qwen3.5-4b
    results:
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 dev (300 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 98.3
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 98.4
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 83.3
            name: "Right decision, untrained Qwen3.5-4B (percent)"
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 messy (240 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 94.2
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 94.9
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 80.0
            name: "Right decision, untrained Qwen3.5-4B (percent)"
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 messy2 (240 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 93.3
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 93.9
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 85.8
            name: "Right decision, untrained Qwen3.5-4B (percent)"
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 messy3 (114 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 80.7
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 81.3
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 66.7
            name: "Right decision, untrained Qwen3.5-4B (percent)"
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 core (frozen test) (700 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 98.9
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 98.4
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 82.9
            name: "Right decision, untrained Qwen3.5-4B (percent)"
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 Track B, all items (frozen test) (200 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 93.0
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 94.3
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 86.5
            name: "Right decision, untrained Qwen3.5-4B (percent)"
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 Track B, clean items (frozen test) (163 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 91.4
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 93.0
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 86.5
            name: "Right decision, untrained Qwen3.5-4B (percent)"
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 Marathi, all notes (frozen test) (200 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 100.0
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 100.0
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 87.5
            name: "Right decision, untrained Qwen3.5-4B (percent)"
      - task:
          type: text-generation
          name: Section 479 BNSS fact extraction, decided by a rule engine
        dataset:
          name: "RihaiBench-479 Marathi, untagged notes (frozen test) (177 notes)"
          type: abhi-0404/rihaibench-479
        metrics:
          - type: accuracy
            value: 100.0
            name: "Right decision, Rihai-479 run 1 (percent)"
          - type: accuracy
            value: 100.0
            name: "Right decision, Rihai-479 mean of 3 runs (percent)"
          - type: accuracy
            value: 87.6
            name: "Right decision, untrained Qwen3.5-4B (percent)"
---

# Rihai-479 (Qwen3.5-4B, LoRA adapter and GGUF)

**A 4B open model that reads messy jail case notes (English, Hindi, Hinglish; tested on Marathi too) and picks out the undertrials the law already says can be considered for bail. On our 700-note frozen test set, wrong bail decisions fall from 17.1% (untrained model) to 1.1% (final model, 98.9% right). Three separate training runs agree: 98.9 / 98.4 / 97.9%.**

- **What is synthetic:** every training and test note (templates, notes rewritten or invented by a language model, agent-written for the messy sets). They look like jail records but are not real files; accuracy on real jail files is unknown.
- **What is real:** 8 real High Court orders, an audit and not a score. The final model gave a usable answer on 4 of 8 under the strict reading, and the app's later fix (made after seeing these orders) gets all 8 ([the 8 orders](https://github.com/abhi-0404/rihai-479/blob/main/docs/assets/real_orders.md)). The court granted bail in 6 of the 8 and the rule engine disagrees with the courts on most of them, so a lawyer reviews every case. Plus a pre-registered test on 25 more real orders, scoring how each fact is read: facts read right 76 of 97 for Rihai-479, 57 of 97 untrained; with 29 more orders added later the same way, 169 of 208 against 136 of 208 (see "Real court orders (pre-registered)").
- **Known weakness:** on the 114 hardest notes the final model reads 81.3% right and an untrained 27B model given the full rule reads 98.2% (it reads these better). A version 1.1 retrain with generated jail-register notes was tried and stopped: the generated notes failed our quality check (too few usable notes, too little Hindi), so no v1.1 model was trained and the numbers on this page are v1.

![Rihai-479 results: wrong bail decisions 17.1% to 1.1% on 700 frozen test notes; fresh notes 71.3% to 99.5% (27B: 91.2%); level with a model 7 times larger, 98.9% vs 97.9%; typos and scan errors 80.2% to 96.4%; Marathi, never trained, 87.5% to 100%](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/assets/results_card.png)

![Wrong bail decisions on the 700 frozen test notes: untrained 17.1%, prompts and 9B 12.0-18.1%, untrained 27B with rule 2.1%, Rihai-479 1.1-2.1%](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/assets/headline_core.png)

**Try it:** [Explainer, 90 s](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/demo/rihai479_explainer.mp4) | [Demo video, 2.5 min](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/demo/rihai479_demo.mp4) | [Browser demo (Space)](https://huggingface.co/spaces/abhi-0404/rihai-479): check one person, or screen a whole jail list (CSV) at once | [Kaggle notebook](https://www.kaggle.com/code/abhi040404/rihai-479-demo) (T4 run on 15 Dec, 50 development notes: Rihai-479 right on 50, untrained 4B right on 41) | [Verify every number](https://www.kaggle.com/code/abhi040404/rihai-479-verify-every-number) (Kaggle, CPU, 84 s: all 1,659 numbers in the main results recomputed and checked; the 17 Dec fresh test ships its raw answers and check commands)

**Evidence at a glance** (share of right bail decisions on notes never used for training: the 700-note and Marathi sets were frozen and hashed before any training, and `rihai bench verify` checks them; the hardest notes were written after the freeze and kept out of training; the fresh notes were made after training)

| Test | Notes | Untrained 4B | Rihai-479, three training runs | Larger untrained models |
|---|---|---|---|---|
| Frozen test set | 700 | 82.9% | 98.9% / 98.4% / 97.9% | 27B with the full rule: 97.9%; 9B: 88.0% |
| Fresh notes in real jail formats (register entries, remand orders), made after training | 216 | 71.3% | 99.5% / 100.0% / 99.5% | 27B with the full rule: 91.2%; 9B: 91.7% |
| Frozen test set with typos and scan errors | 686 | 80.2% | 96.4% / 95.9% / 95.2% | not run |
| Marathi, never seen in training | 200 | 87.5% | 100.0% in all three | not run |
| Hardest notes | 114 | 66.7% | 81.3% (mean of three) | 27B with the full rule: 98.2% (it reads these better) |

- Real documents: on 25 real High Court bail orders, with the answers fixed and published before any model run, Rihai-479 read 76 of 97 facts right and the untrained 4B 57 of 97 (offence sections 17 vs 7 of 25); over all 54 orders, including 29 added later under the same protocol, 169 of 208 against 136 of 208. This scores fact reading, not the decision; see "Real court orders (pre-registered)" below.
- Safety: on the fresh notes the untrained 4B showed 7 people charged with a life-or-death offence (excluded by law) as eligible; Rihai-479 did that 0 times in all three runs. On the hardest notes it never wrongly says "eligible now" (0 of 114, all three runs).
- Fairness: changing only the person's name changes the decision on 0.5% of notes (untrained 6.5%).
- Adaption, 1,247 credits, every call logged: Adaptive Data (Blueprint rewrite with a fact check, Invent a Dataset), AutoScientist (20+ controlled runs, final recipe repeated three times), Visualize (found the training data has no jail-register shorthand u/s, DOA, JC; spelling it out lifted the hardest notes in all three runs, run 1 80.7% to 86.0%; see "How Visualize was used").
- Checkable: a public Kaggle notebook recomputes all 1,659 numbers in the main results on a CPU; the 17 Dec fresh test ships its raw answers and check commands.

Rihai-479 reads one undertrial prisoner's case note (English, Hindi in Devanagari, or Hindi typed in
Roman letters) and writes down the legal facts as strict JSON: which offences are charged, when
custody began, whether the person was convicted before, whether another case is pending, and what
the note does not say. A published rule engine (`rihai_rules/`, in this repository) then applies
Section 479 of the Bharatiya Nagarik Suraksha Sanhita (BNSS, 2023) to those facts and gives the
decision. The model never decides alone: the dates and the verdict come from the rule engine, and a
person checks the result. It helps find the people the law already says can be considered for
release on bail.

![How Rihai-479 works: case note, model reads the facts, rule engine decides, a person checks](https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b/resolve/main/assets/flow.png)

## Links

| What | Where |
|---|---|
| Model (this page) | https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b |
| Dataset RihaiBench-479 (v1.1, includes the final training file) | https://huggingface.co/datasets/abhi-0404/rihaibench-479 |
| Dataset on Kaggle | https://www.kaggle.com/datasets/abhi040404/rihaibench-479 |
| Kaggle Model | https://www.kaggle.com/models/abhi040404/rihai-479 |
| Code and docs | https://github.com/abhi-0404/rihai-479 |
| Kaggle notebook (runs on a free T4) | https://www.kaggle.com/code/abhi040404/rihai-479-demo |
| Live demo in the browser (rule engine, worked examples, no install) | https://huggingface.co/spaces/abhi-0404/rihai-479 |

This repository holds a LoRA adapter (rank 32, alpha 64) for `Qwen/Qwen3.5-4B`, two quantised GGUF files
of the same model with the adapter merged in (Q8_0 recommended; Q4_K_M is smaller and less accurate),
the rule engine and an inference example. It was built for
the Adaptive Intelligence Challenge (HackCulture x Adaption Labs) by Abhishek Kumar (Hugging Face:
abhi-0404), the only author. The training data was improved with Adaption Adaptive Data and the
model was trained with Adaption AutoScientist.

**In plain words.** On the 700 notes of the frozen core test set, held out from training, the untrained model made the wrong decision on 17.1% of notes; the final model (run 1) on 1.1%, so it was right on 98.9%. Three training runs on the same data scored 98.9%, 98.4% and 97.9%, and the untrained model with the rule written in its prompt got 87.1%. On 300 clean development notes the model was right on 98.3% (untrained: 83.3%), on 240 messy, realistic notes on 94.2% (80.0%), and on the 114 hardest notes on 80.7% (66.7%). A "right decision" means the rule engine, fed the facts the model read, reaches the same status as the answer key.


| Test set | Notes | Untrained 4B | Rihai-479 (run 1) | Gain, 95% interval, exact test |
|---|---|---|---|---|
| Frozen core test | 700 | 82.9% | 98.9% | +16.0 points (95% interval +13.3 to +18.7; p = 4e-34) |
| Hardest notes (messy3) | 114 | 66.7% | 80.7% | +14.0 points (95% interval +4.4 to +23.7; p = 0.011) |
| Track B, all items (frozen) | 200 | 86.5% | 93.0% | +6.5 points (95% interval +1.0 to +12.0; p = 0.035) |
| Track B, clean items (frozen) | 163 | 86.5% | 91.4% | +4.9 points (95% interval -1.2 to +11.0; p = 0.185, within the margin of error) |
| Marathi, never trained (frozen) | 200 | 87.5% | 100.0% | +12.5 points (95% interval +8.0 to +17.0; p = 6e-8) |
| Fairness: decision changed when only the name changed (lower is better) | 200 notes, 5 names each | 6.5% | 0.5% | 6.5% to 0.5%: 13 notes changed before training, 1 after |

Gain is Rihai-479 run 1 minus the untrained 4B on the same notes, with the 95% interval from resampling the notes and the exact McNemar test (`docs/assets/final_tables.md`, section "Paired comparison"). An interval that includes zero means the gain could be chance.

**How it compares with bigger models.** On the 700 frozen core notes the trained 4B (98.9 / 98.4 / 97.9%, three runs) is level with an untrained Qwen3.5-27B, about 7 times larger, given the full rule in the prompt (97.9%), and above every other baseline we ran, including the untrained 9B (88.0% at best). On 216 fresh notes written after training in real-world formats (jail register, remand orders), the 4B is ahead of the same 27B in all three runs (99.5 / 100.0 / 99.5% against 91.2%; run 1 +8.3 points, 95% interval +4.6 to +12.0, p = 4e-5). On the 114 hardest notes the 27B still reads better (98.2% against 80.7%): the gap the next version must close. Full comparison with intervals in the results section below.

This is a screening aid, not legal advice. A lawyer or the District Legal Services Authority must
confirm every result.

## Why it matters

India held 5,30,333 prisoners at the end of 2023, and 3,89,910 of them (73.5%) were undertrials,
awaiting trial (NCRB, [Prison Statistics India 2023](https://www.ncrb.gov.in/uploads/files/PSI-2023.pdf), data as on 31 December 2023). The Supreme Court ruled on 23 August 2024 that
Section 479 BNSS also applies to undertrials in cases registered before 1 July 2024, and asked jail
superintendents to process the applications through the courts. Finding who has served the one-half
or one-third of the maximum sentence that Section 479(1) names is slow work across many case
files written in different languages. Section 479(1) is bail on a court order, with exceptions in
479(2), so this tool shortlists people for a person to check; it releases no one.

### What one legal-aid worker can do

Every number below is already measured in this repository; the only new thing is plain arithmetic, shown in the row. The test notes are synthetic, so this shows how well the model reads notes, not how many people would be freed. The model runs offline, without a GPU.

| What | Number | Where it comes from |
|---|---|---|
| Reading speed on a CPU machine, no GPU | median about 109 seconds per note (Q8_0 file, measured on a Kaggle CPU machine) | the "Offline use" line in [docs/MODEL_CARD.md](https://github.com/abhi-0404/rihai-479/blob/main/docs/MODEL_CARD.md) |
| Notes one machine reads in an 8-hour day | about 264 notes (28,800 seconds divided by 109 seconds, one note at a time) | arithmetic on the row above |
| People eligible now on the 700 core test notes, found by the final model | 222, 223 and 220 of 225 in its three runs (missed 3, 2 and 5); the untrained 4B found 185 and missed 40 | misses: [docs/assets/error_direction.md](https://github.com/abhi-0404/rihai-479/blob/main/docs/assets/error_direction.md); the 225 is the number of "eligible now" labels in [bench_frozen/core.jsonl](https://github.com/abhi-0404/rihai-479/blob/main/bench_frozen/core.jsonl) |
| People eligible now on the 216 fresh notes, found by the final model | 10 of 10 in all three runs (missed 0); the untrained 4B found 8 and missed 2 | per-note scores in [runs/eval/qwen3.5-4b__v2inv/zero_shot/fresh/scores/per_item.jsonl](https://github.com/abhi-0404/rihai-479/blob/main/runs/eval/qwen3.5-4b__v2inv/zero_shot/fresh/scores/per_item.jsonl) (run folders `qwen3.5-4b`, `qwen3.5-4b__v2inv`, `-r2`, `-r3`); the 10 of 216 is stated in this page |
| Eligible people the government says were identified nationally, 26 Nov 2024 | 951 identified, 334 released on bail | ETV Bharat report, linked in the GitHub README ("The problem, in 30 seconds") |
| Machine time to read 951 notes at that speed | about 29 hours (951 times 109 seconds, 103,659 seconds) | arithmetic on the rows above |

## What it does, and what it does not do

Does:
- Reads a messy case note and fills a fixed JSON format (offences, custody start date, reference
  date, first-time-offender flag, other-pending-cases flag, missing facts, status, eligible date).
- Says what is missing instead of guessing: if the note does not state the arrest date, the model
  writes `null` and lists the fact in `missing_facts`, and the engine answers "not enough
  information".
- Feeds a deterministic rule engine that works out the one-half or one-third threshold and the date
  from which Section 479 allows release on bail.

Does not:
- Give legal advice, decide anything, or file anything. "Eligible now" means only that the time
  threshold in Section 479(1) has been met on the reference date, not that a court will grant bail.
- Read special-law cases (NDPS, UAPA, POCSO and others). The offence table covers the BNS and the
  IPC only.
- Replace e-Prisons or a lawyer's review.

## Intended users

- Jail paralegal volunteers (PLVs) and legal-aid volunteers who shortlist undertrials for review
  under Section 479 BNSS, working in Hindi or English.
- District Legal Services Authority staff preparing Undertrial Review Committee lists; researchers
  working on Indian legal NLP, Hindi and Roman Hindi, and rule-grounded evaluation.
- Not intended for: prisoners advising themselves, automated release decisions, or any use outside
  Section 479 BNSS.

## Results: measurable improvement over the untrained model

Measure: **right decision**: the published rule engine is given the
facts the model extracted, and its status is compared with the answer key. Decoding is greedy,
thinking off, 400 new tokens at most. All sets below are held out from training. The untrained
model is the same Qwen3.5-4B with the same prompt and no adapter. On the hardest notes, where the final 4B model (run 1) scores 80.7%, an untrained model twice the size (Qwen3.5-9B) scores 82.5%; the difference from the final 4B model is within the margin of error. With worked examples in the prompt, the 9B scores 84.2%; the difference from the final 4B model is within the margin of error. An untrained Qwen3.5-27B (4-bit) with the rule in the prompt scores 98.2%; the final 4B model is clearly below it (-17.5 points, 95% interval -24.6 to -10.5). On the 700 frozen core notes, where the final 4B model scores 98.9%, the untrained 9B with worked examples scores 88.0%; the final 4B model is clearly above it.

| Model | Development (300) | Messy (240) | Messy2 (240) | Messy3 (114) |
|---|---|---|---|---|
| Untrained 4B model | 83.3% | 80.0% | 85.8% | 66.7% |
| Untrained 4B, rule in the prompt | 86.3% | not run | 89.6% | 70.2% |
| Untrained 4B, worked examples in the prompt | 83.3% | not run | 86.7% | 72.8% |
| Untrained 9B model | not run | not run | not run | 82.5% |
| Untrained 9B, worked examples in the prompt | not run | not run | not run | 84.2% |
| Untrained 27B (4-bit), rule in the prompt | not run | not run | not run | 98.2% |
| Untrained 27B (4-bit), worked examples in the prompt | not run | not run | not run | 92.1% |
| **Rihai-479, run 1 (the adapter in this repository)** | **98.3%** | **94.2%** | **93.3%** | **80.7%** |
| Rihai-479, mean of its training runs | 98.4% | 94.9% | 93.9% | 81.3% |
| Rihai-479, lowest to highest run | 98.3% to 98.7% | 94.2% to 95.8% | 93.3% to 94.6% | 80.7% to 82.5% |
| Gain of run 1 over untrained | +15.0 points | +14.2 points | +7.5 points | +14.0 points |

The final model is the adapter in this repository (AutoScientist run `742cd7a6`, called "v2inv"),
run 1 of three trainings on the same data. Every figure comes from the project's results file
`runs/eval/final_results.json`, built by `scripts/final_results.py` from the saved predictions; a
cell is marked "not run" when we did not score that combination of model and test set.

### Three training runs, same recipe

| Set | Run 1 | Run 2 | Run 3 | Mean | Lowest to highest |
|---|---|---|---|---|---|
| Development | 98.3% | 98.7% | 98.3% | 98.4% | 98.3% to 98.7% |
| Messy | 94.2% | 95.8% | 94.6% | 94.9% | 94.2% to 95.8% |
| Messy2 | 93.3% | 94.6% | 93.8% | 93.9% | 93.3% to 94.6% |
| Messy3 | 80.7% | 82.5% | 80.7% | 81.3% | 80.7% to 82.5% |

**Stable across training runs.** The same data and the same recipe were trained three times. On the hardest set the three runs scored 80.7%, 82.5%, 80.7% (mean 81.3%, spread 1.8 points). With the earlier data the same repeat moved that set by 14 points (Adaption rewrite only) and by 11 points (template notes only). The invented hard notes raised the hard-note score and also made training steady. The adapter in this repository is run 1 (AutoScientist run `742cd7a6`); runs 2 and 3 are reported so that nobody has to trust one lucky run.

### Frozen test sets

The frozen RihaiBench-479 test splits were hashed before any training, published on Nov 28 and never used to pick a model. Their answers have been public on Hugging Face since Nov 28, and the invented training notes were checked for 13-word overlap with every benchmark file (0 found). Right decision, as above:

| Frozen test set | Notes | Untrained 4B model | Untrained 4B, rule in the prompt | Untrained 4B, worked examples in the prompt | Untrained 9B model | Untrained 9B, worked examples in the prompt | Untrained 27B (4-bit), rule in the prompt | Untrained 27B (4-bit), worked examples in the prompt | Rihai-479, run 1 | Rihai-479, run 2 | Rihai-479, run 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Core | 700 | 82.9% | 87.1% | 81.9% | 84.7% | 88.0% | 97.9% | 94.0% | 98.9% | 98.4% | 97.9% |
| Track B, all items | 200 | 86.5% | 89.0% | 86.0% | not run | not run | not run | not run | 93.0% | 95.0% | 95.0% |
| Track B, clean items (sections not in the training notes) | 163 | 86.5% | 89.0% | 85.9% | not run | not run | not run | not run | 91.4% | 93.9% | 93.9% |
| Marathi, all notes | 200 | 87.5% | not run | not run | not run | not run | not run | not run | 100.0% | 100.0% | 100.0% |
| Marathi, notes without a stock sentence shared with the Marathi training file | 177 | 87.6% | not run | not run | not run | not run | not run | not run | 100.0% | 100.0% | 100.0% |
| Name swap: decision changed when only the name changed | 1,000 | 13 of 200 notes changed (6.5%) | not run | not run | not run | not run | not run | not run | 1 of 200 notes changed (0.5%) | not run | not run |

"not run" means we did not score that combination.

Track B (200 items, 40 sections): 13 of its sections appear in the training notes of the final model (37 of 200 items touch one of them), so we report all 200 items and the 163 clean items whose sections are not in the training notes. The untrained models never saw any of them. Only the clean items are law sections that were never in the training data of the final model.

Marathi: 23 of 200 test notes share a 13-word stock sentence with the Marathi training file; the 177 others do not. The adapter in this repository was not trained on the Marathi file.

### What the model still gets wrong

- Messy3 (114 notes): 86 notes were right in all three runs and 17 (14.9%) were wrong in all three. Of 64 wrong decisions over the three runs, the most common first causes were: did not find the custody start date (22); got the other-pending-cases answer wrong (15); took the wrong date as the start of custody (11). 51 of the 64 ended in a false "not enough information".
- Messy2 (240 notes): 221 notes were right in all three runs and 11 (4.6%) were wrong in all three. Of 44 wrong decisions over the three runs, the most common first causes were: did not find the custody start date (17); took the wrong date as the start of custody (11); got the other-pending-cases answer wrong (9). 27 of the 44 ended in a false "not enough information".

Full error analysis, with examples: `docs/assets/error_analysis.md` in the repository.

**Which way the mistakes go.** On the 700 core notes the untrained model says "eligible now" wrongly on 16 notes and misses 40 people who are eligible now; the final model (run 1) does so on 1 and 3 notes (runs 2 and 3: 4 and 2, then 3 and 5). On the 114 hardest notes the final model never wrongly says "eligible now" (0 of 114, in all three runs); of its 22 wrong decisions there (run 1), 9 are people eligible now whom it does not flag (9 and 12 in runs 2 and 3), mostly by answering "not enough information" (7 of the 9 in run 1) ([docs/assets/error_direction.md](https://github.com/abhi-0404/rihai-479/blob/main/docs/assets/error_direction.md)).

### Other measured facts (final run 1 against untrained)

| Set | Valid JSON (untrained / final run 1) | Invented law sections (untrained / final run 1) | Missing facts also listed (untrained / final run 1) |
|---|---|---|---|
| Development | 99.0% / 100.0% | 4 / 0 | 64.9% / 97.3% |
| Messy | 99.2% / 99.6% | 75 / 1 | 45.2% / 100.0% |
| Messy2 | 99.6% / 100.0% | 64 / 0 | 61.8% / 100.0% |
| Messy3 | 99.1% / 100.0% | 17 / 0 | 75.0% / 100.0% |

"Invented law sections" counts offence sections the model wrote that are neither in the answer key
nor in the note. "Missing facts also listed" is the share of the facts the note leaves out that the
model also listed as missing.

### Real court orders (pre-registered)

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

Limits: court orders are not jail case notes. The right answers were written by two independent readings by AI models (they agreed on 97 of 100 facts in set 1 and 111 of 116 in set 2; the 8 disagreements are not scored), not by a lawyer or a person, and no model under test wrote them. 54 orders; set 2 has one run per model. Runs 2 and 3 of the final model, added after these results on the same 25 orders with the same answers and scorer: 77 and 79 of 97 (run 1: 76), so the set-1 gain holds in all three training runs (`scripts/score_real_orders_runs23.py`). A paired check, added after these results and not pre-registered: of the 208 facts, Rihai-479 read 41 right that the untrained model missed, and the untrained model read 8 right that Rihai-479 missed (exact McNemar test, p = 0.000002). Facts from the same order are not independent, so read this as strong but approximate. Protocol and full results: [docs/REAL_ORDERS_TEST.md](https://github.com/abhi-0404/rihai-479/blob/main/docs/REAL_ORDERS_TEST.md).

### What the data changes, run by run (honest comparison)

Same base model, same pinned recipe (LoRA r32, alpha 64, learning rate 1e-4, 3 epochs), same
10,500 notes at the start. "Template" is the original generated notes; "v2" is the same records
rewritten by Adaption Adaptive Data and filtered; "v2inv" adds 4,018 hard notes invented with
Adaption "Invent a Dataset" and labelled by our rule engine.

| Training data | Development | Messy | Messy2 | Messy3 |
|---|---|---|---|---|
| None (untrained) | 83.3% | 80.0% | 85.8% | 66.7% |
| Template only, run 1 | 98.7% | 92.9% | 90.4% | 78.9% |
| Template only, run 2 (repeat) | 99.3% | 87.1% | 85.4% | 67.5% |
| Template only, mean of 2 runs | 99.0% | 90.0% | 87.9% | 73.2% |
| v2 (Adaption rewrite), run 1 | 97.7% | 92.9% | 86.3% | 55.3% |
| v2 (Adaption rewrite), run 2 (repeat) | 98.3% | 93.3% | 90.0% | 69.3% |
| v2 (Adaption rewrite), mean of 2 runs | 98.0% | 93.1% | 88.1% | 62.3% |
| **v2inv (v2 + 4,018 invented hard notes), run 1: this adapter** | **98.3%** | **94.2%** | **93.3%** | **80.7%** |
| v2inv, mean of its training runs | 98.4% | 94.9% | 93.9% | 81.3% |

Reading it plainly:
- All trained models are close on clean development notes. That set is template-worded, so it
  cannot show what the Adaption rewrite buys.
- Template-only data tied the Adaption rewrite on the clean and messy notes, and on the two harder
  sets both arms swung too much between repeats to be told apart. We say so openly: the rewrite's
  value is the fidelity filter and the dataset, not a score gain. The fix was the invented hard notes
  (Invent a Dataset), which is the data change that moved the hard sets.
- Against the first v2 run, v2inv is better on messy2 (+7.1 points) and on messy3 (+25.4 points),
  and both gaps are well outside the margin of error; on messy it is a tie (+1.3 points). Against
  the first template-only run the gap on the hard sets is too small to separate (messy3 +1.8
  points, could be chance).

Earlier-experiment rows are scored from the prediction files, like every other number here
(`runs/eval/final_results.json`). The margin of error comes from comparing two models on the same
notes (see `scripts/week2_compare.py`, and the comparison table in `docs/assets/final_tables.md`).

## The adapted dataset, and how Adaption was used

Dataset: [`abhi-0404/rihaibench-479`](https://huggingface.co/datasets/abhi-0404/rihaibench-479)
(CC-BY-4.0): the original and improved training notes, the final training file, the invented notes
with audit flags, the frozen benchmark with answers, and the messy sets. Every label (status,
eligible date, missing facts) is computed by the rule engine from a structured record and is never
written by a language model.

**Adaptive Data (data improvement)**
- *Invent a Dataset (the data change that moved the hard sets and made training steady across
  runs).* 4,500 hard notes invented with facts as JSON (450 credits; a 200-row probe cost
  20 credits). 4,059 passed our audit, and 4,018 were labelled by our rule engine and added to
  training (41 dropped for impossible dates; 119 kept with a note that our extractor and the
  generator disagreed on a flag, where spot checks showed the generator right). Status mix of the
  invented rows: eligible on a date 2,610, life or death 727, eligible now 349, not enough
  information 330, multiple cases 2. The generator ignored our request for equal thirds by script
  (only 206 Devanagari notes).
- *Rewrite with a Blueprint.* 10,500 generated notes (English, Hindi, Roman Hindi) were rewritten by
  Adaption under a fact-preserving Blueprint (keep every fact, add none, keep the language and
  script, copy dates exactly): 105 credits. Facts were then re-extracted from each rewrite and
  compared with the record; a rewrite that changed, lost or invented a fact was dropped and the
  template note stayed. Kept: 8,759 of 10,500 rewrites; 1,741 rows keep the template note. Data
  quality before and after: distinct three-word phrases 114,978 to 143,501; distinct words 1,155 to
  1,977; notes in a labelled-form layout 18.4% to 50.8%.
- *Expand (adding languages).* 3,000 notes translated into Marathi (30 credits; 2,241 kept after the check) for a
  Marathi variant, and 10,500 notes translated into Bengali, Tamil, Telugu and Gujarati (420
  credits; 37,148 translated rows kept) for a four-language variant. Neither is in this adapter
  (the four-language variant helped translated notes but hurt messy notes).
- Final training file: 14,518 rows = 10,500 (8,759 rewritten plus 1,741 template) + 4,018 invented.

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

**AutoScientist (training).** Each run used Qwen3.5-4B with supervised fine-tuning (LoRA). Win rate is
Adaption's own comparison against the base model, target 0.70.

| Run | Data | Run id | Platform win rate |
|---|---|---|---|
| Final adapter (v2inv, run 1) | v2 + 4,018 invented hard notes, recipe pinned, 1 iteration | `742cd7a6-e04f-4eed-880d-3a5bb3cc0533` | 0.701 |
| v2inv repeat, run 2 | same data, recipe pinned | `a8edf55a` | 0.770 |
| v2inv repeat, run 3 | same data, recipe pinned | `66d4e9bb` | 0.703 |
| v2 | Adaption-rewritten notes | `33c721e1-abc6-4bd6-b85e-d85721a43ef1` | 0.740 |
| v2 repeat | same data, recipe pinned | `8a70429a-443d-48a9-a5ec-11da8f1b9e84` | 0.723 |
| Template only | original notes | `61bb52bf-d6b8-4042-b4c7-f12b1a657237` | 0.747 |
| Template only repeat | same data, recipe pinned | `2376281b-1f63-4a5d-aa7d-8934c264579c` | 0.740 |
| First main run (search, 5 iterations allowed) | first rewrite filter | `677677af-65bf-4ac1-9d46-86068c88209b` | 0.742 |

The search found LoRA rank 32, alpha 64, learning rate 1e-4, 3 epochs; later runs pinned that recipe
so the data was the only thing that changed. Experiments
tried and not chosen: a narrative-style rewrite, a four-language model, a 2B and a 9B model, and two
preference-training (DPO) runs.

### Fresh notes

**Fresh notes, made after training.** On 17 Dec, after all training, Adaption Invent a Dataset wrote 400 new notes in real-world formats (jail register entries with u/s, DOA, JC and PS, remand-order snippets, legal-aid lawyer diaries, family messages; English, Hindi and Roman Hindi; 40 credits). We kept 216: every offence section is in our tables, no 13-gram overlap with any training or test file, and a second, blind reading of each note had to agree with the generator's facts (75 disagreements dropped, so the most ambiguous notes are not in this set). Labels come from our rule engine. Untrained 4B: 71.3% right; Rihai-479: 99.5%, 100.0% and 99.5% (runs 1 to 3), +28.2 points for run 1 (95% interval +22.2 to +34.3; 61 notes fixed, 0 broken; p = 9e-19). An untrained Qwen3.5-27B, about 7 times larger, given the full rule in the prompt, reaches 91.2% on the same notes: Rihai-479 is ahead in all three runs (run 1 +8.3 points, 95% interval +4.6 to +12.0; 19 notes right only for Rihai-479, 1 only for the 27B; p = 4e-5). An untrained Qwen3.5-9B reaches 91.7% (90.3% with worked examples in the prompt); Rihai-479 run 1 is ahead by +7.9 points (95% interval +4.2 to +12.0; p = 8e-5). Safety: the untrained 4B showed 7 people charged with a life-or-death offence (excluded by law) as eligible; Rihai-479 did that 0 times in all three runs, and wrongly said "eligible now" once in 648 answers (run 3). The 216 notes, every model's raw answers and the commands to recompute these numbers: [rihaibench-479/fresh](https://huggingface.co/datasets/abhi-0404/rihaibench-479/tree/main/fresh). Only 10 of the 216 are eligible now, so this set tests reading the facts more than the rare eligible-now case.

**Messy typing and scan errors.** We added typos, dropped or doubled letters, case changes, lost punctuation and line breaks to the 700 frozen core notes (about 5% of words changed; rebuild the exact notes with `scripts/make_noisy_bench.py`, seed 479). Dates, numbers and section numbers stay exact, so the right answers do not change; 14 notes where a date written in words was touched were left out, leaving 686. Right decisions with the noise: untrained 4B 80.2%, Rihai-479 96.4%, 95.9% and 95.2% (runs 1 to 3); on the same 686 notes without noise: 83.4% and 99.0%, 98.5%, 98.0%. The noise costs both models about 3 points, and the trained model keeps its lead (run 1 +16.2 points, 95% interval +13.3 to +19.1; p = 8e-28).

### How Visualize was used

**Visualize.** We gave Visualize the final model's results on the 354 hardest test notes (messy2 and messy3; a miss means not right in all three training runs) and its 14,518-row training data. It showed where the model still fails: jail welfare officers' list entries miss most (14 of 52 notes, 26.9%; overall 47 of 354, 13.3%), and notes with the jail abbreviations u/s, DOA, JC or PS miss 17.2% against 9.4% without them (30 of 174 notes against 17 of 180). Asked about the training data, it found none of those abbreviations; we checked all 14,518 rows: zero. This points to a gap in the training data. What we did: we added a step that writes u/s, DOA, JC and PS out in full before the model reads a note, with no retraining ([rihai/eval/normalize.py](https://github.com/abhi-0404/rihai-479/blob/main/rihai/eval/normalize.py)). Tested on Kaggle on all three training runs, right decisions on the hardest notes (messy3) rise in every run: 80.7% to 86.0%, 82.5% to 86.8% and 80.7% to 85.1% (17 notes gained, 1 lost across the three runs; run 1 paired 95% interval +0.9 to +10.5 points). messy2 moves from 93.3% to 94.6% in run 1, and the 700 core notes stay at 98.9% (none of them uses these abbreviations). In run 1, across both hard sets, 10 notes gained and 1 lost (exact test p 0.01). The step is not part of the release scores above, and the real fix is in the data: the next training set adds jail-register notes. Evidence: [docs/assets/visualize](https://github.com/abhi-0404/rihai-479/tree/main/docs/assets/visualize).

![Visualize: miss rate by case-note style on the 354 hardest test notes](https://raw.githubusercontent.com/abhi-0404/rihai-479/main/docs/assets/visualize/b1_miss_rate_by_style.png)

## How to use

Files in this repository:

| File | What it is |
|---|---|
| `adapter_model.safetensors`, `adapter_config.json` | the LoRA adapter, keys renamed to the text-only `model.layers` form |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | tokenizer and chat template |
| `rihai_rules/` | the rule engine, offence tables and plain-language text (runs on its own) |
| `inference_example.py` | load, read one note, decide, explain |
| `merge_and_gguf.md` | how the GGUF files were produced on Kaggle |
| `release_manifest.json` | hashes and the adapter checks made when this folder was built |

GGUF files, exported from the merged final model with llama.cpp b12774:

| File | Quantisation | Size | sha256 |
|---|---|---|---|
| `gguf/rihai-479-q4_k_m.gguf` | Q4_K_M (smaller, loses accuracy on hard notes: 74.6%) | 2,741,241,728 bytes (2.74 GB) | `97b9a24d18eb13fd8956effbd46a42aa2b021e8848f4104889eb52bb584fe9a3` |
| `gguf/rihai-479-q8_0.gguf` | Q8_0 (recommended: matches the full model on the hardest notes: 80.7%) | 4,482,400,128 bytes (4.48 GB) | `5decb2f0dca9a6a624fe6dccd7c77e0b566a4efb1c7042c9033675ae031f8c17` |

The merged float16 weights are not released: use the adapter with the base model, or the GGUF.
GGUF accuracy on the 114 hardest notes (messy3): 80.7%. That is the Q8_0 file (full model, run 1: 80.7%). The smaller Q4_K_M file scores 74.6% on the same notes, so it loses some accuracy on hard notes: use Q8_0 when the laptop has room. Speed: without a GPU, the Q8_0 file takes a median of about 109 seconds per note and the Q4_K_M file about 88 seconds (measured on a Kaggle CPU machine; a fast laptop may be quicker). A laptop without a GPU can run the Q8_0 file (4.48 GB) or the smaller Q4_K_M file (2.74 GB), so the
data about a prisoner does not have to leave the jail.

Adapter with transformers and peft:

```bash
pip install "transformers==5.20.2" "peft==0.21.2" accelerate pydantic python-dateutil pyyaml
python inference_example.py                       # built-in Roman Hindi note
python inference_example.py --note-file note.txt  # your own note
```

GGUF with llama.cpp (CPU):

```bash
huggingface-cli download abhi-0404/rihai-479-qwen3.5-4b gguf/rihai-479-q8_0.gguf --local-dir .
llama-server -m gguf/rihai-479-q8_0.gguf -c 4096 -t 8 --port 8080
```

The prompt is fixed: the project `INSTRUCTION` plus the note (`rihai_rules/rihai/gen/prompt.py`
`build_prompt`). Use greedy decoding with thinking off. Run the model's JSON through the rule engine
and do not trust the model's own `status` or `eligible_from`:

```python
import sys
sys.path.insert(0, "rihai_rules")
from rihai.eval.parse import parse_model_output
from rihai.eval.pipeline import run_pipeline

facts, error = parse_model_output(raw_text)      # None and an error name if the JSON is invalid
verdict = run_pipeline(facts).verdict            # the offence table fixes punishment values
print(verdict.status, verdict.eligible_from)
```

The adapter file was checked when this folder was built: sum of `|lora_B|` is 15,307.1 across
128 modules, none all zero (an all-zero adapter would silently do nothing). Adapter
sha256 `9b3818375de1e19a00a8b32f9435b10d851a465db4ca74725b7acbdbcc9193ff`.

Kaggle notebook for judges: `notebooks/kaggle_rihai479_demo.ipynb` in the project repository
(Kaggle T4, runs top to bottom: sample notes, then untrained against trained on 50 dev notes).

## Limits

- Synthetic notes. Training and test notes are generated from templates, rewritten or invented by a
  language model, and agent-written for the messy sets. They look like jail records but are not real
  files. Performance on real jail files is unknown.
- No lawyer has reviewed the rules. `docs/RULES_SPEC.md` in the repository resolves its open legal
  questions from written sources only. Whether more than one offence in one FIR excludes a person
  is disputed between High Courts; the default reading is lenient and is a config switch.
- Marathi: this adapter was trained on English, Hindi and Roman Hindi only. The Marathi templates
  and test notes were not read by a native speaker.
- Real-order evidence is thin: 8 real High Court orders, 7 of them excluded by a life offence; the
  engine agreed with the court on 1. It is an audit, not a score.
  The pre-registered test on 25 more orders scores fact reading only (not the decision), has
  answers checked by two AI readings and not a lawyer, and is small.
- The engine counts every day from custody start. Courts may exclude delay caused by the accused,
  so it can say "eligible now" where a court would not.
- 51 IPC offence-table rows are marked unverified; special laws are not covered; amendments after
  November 2026 are not tracked.
- The released adapter is one training run (run 1); the other two runs are reported above.
- GGUF quality after quantisation is reported only for the hardest notes (messy3), as named in the GGUF paragraph above.

## Reproducibility

Source repository: `https://github.com/abhi-0404/rihai-479`. From the repo root:

```bash
uv run --offline pytest -q -o addopts=""                       # tests
uv run --offline rihai bench verify                            # frozen benchmark hashes
uv run --offline python scripts/build_invent_train.py          # label the invented notes with the rule engine
uv run --offline python scripts/week2_runs.py launch v2inv     # AutoScientist run (pinned recipe; free)
uv run --offline rihai kaggle export --adapter v2inv --model Qwen/Qwen3.5-4B --name 4b-v2inv
uv run --offline python scripts/final_results.py               # every number in the main results (the 17 Dec fresh, noise and abbreviation tests have their own files)
uv run --offline python scripts/build_model_release.py         # builds this folder
```

The `adapt` and `invent` steps spend Adaption credits. Training ran on the Adaption platform; the
Kaggle notebooks score base models and adapters on T4 GPUs. Packages used for scoring on Kaggle:
transformers 5.20.2, peft 0.21.2, torch 2.11.

## Licence

- This adapter, the GGUF files and the rule-engine code in this repository: Apache-2.0.
- Base model Qwen3.5-4B: Apache-2.0.
- Adaption Labs confirmed in writing (Nov 26, 2026) that the platform imposes no licence on generated
  rows or exported weights.
- Dataset `abhi-0404/rihaibench-479`: CC-BY-4.0.

## Citation

```bibtex
@misc{kumar2026rihai,
  title        = {Rihai-479: an offline fact extractor and rule-engine screening aid for Section 479 BNSS},
  author       = {Kumar, Abhishek},
  year         = {2026},
  howpublished = {Hugging Face model, abhi-0404/rihai-479-qwen3.5-4b},
  note         = {Built for the Adaptive Intelligence Challenge}
}
```

Please also cite RihaiBench-479 (`abhi-0404/rihaibench-479`) and the Qwen3.5 base model.
