---
title: Rihai-479
emoji: ⚖️
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Checks Section 479 BNSS bail eligibility for undertrials
---

# Rihai-479

Rihai-479 reads the case note of a person who is held in jail while their trial is still pending.
The notes can be in English, Hindi, Hindi written in English letters, or Marathi (the model was not trained on
Marathi; it was only tested on it). The model writes
down the facts it finds: the offence, the date of arrest, whether this is a first offence, and
whether other cases are pending.

A fixed rule engine then does the counting. Section 479 of the Bharatiya Nagarik Suraksha Sanhita
(BNSS) lets a person ask for release on bail after serving one half of the longest possible
sentence, or one third for a first offence. The engine says whether the person has reached that
point, from which date, and why. The model never decides on its own, and every reason on screen
comes from the engine.

## What you can do here

1. **Check the facts.** Type the offence, the date of arrest and two yes or no questions. The rule
   engine answers at once. No model is used, so this tab is instant.
2. **Worked examples.** Ten sample notes with the facts the model read, the engine decision and the
   answer key. Two are notes the model got wrong, and they are marked as wrong.
3. **Read a note with the model.** Optional and slow. It loads the 8-bit version of the model (Q8_0,
   as accurate as the full model on our hardest notes) the first time you click. On the free shared
   processor one note takes about 2 to 3 minutes, and the first click also downloads about 4.5 GB. If the model cannot start (for example because the
   model files are not public yet), the tab shows a short message and the other tabs keep working.

## A person checks every result

This is a screening aid, not legal advice. It reads a case note and applies the Section 479 BNSS
counting. It does not know about delay caused by the accused, court discretion, special laws
(NDPS, UAPA) or anything missing from the note. The notes used to test it are written examples, not
real case files. A lawyer or the District Legal Services Authority (DLSA) must check every result
before anyone acts on it. The model can still misread a messy note, so always compare the facts it
reads with the note.

## Where the code comes from

`rihai_rules/` is a copy of the released rule engine and offence tables of the project
(https://github.com/abhi-0404/rihai-479, folder `rihai_rules` of the model repo
https://huggingface.co/abhi-0404/rihai-479-qwen3.5-4b). The rule engine files are unchanged copies
of `rihai/` in the project repository; `plain_language.py` is `scripts/model_release/plain_language.py`.
Copying them here means this Space runs even when the model repo is private. Legal reading of each
rule: `docs/RULES_SPEC.md` in the project repository.

`examples.json` is built by `scripts/build_space_examples.py` in the project repository from saved
model outputs: it contains no invented results.

Dataset: https://huggingface.co/datasets/abhi-0404/rihaibench-479
