# Real court orders test (pre-registered)

Status: PRE-REGISTERED on 19 Dec 2026, before any model was run on these inputs. The commit that adds this file, the inputs and the labels is the pre-registration. Results go below this protocol, in a separate section, whatever they are. Nothing in this protocol, the inputs or the labels will be changed after the model runs.

## Why this test

Every other test of Rihai-479 uses case notes written by our own tools. This test uses text from real, public Indian High Court bail orders. It checks one thing: does the model read the facts correctly from real court text?

## What is scored

Per-fact reading accuracy, not the bail decision. Courts use discretion that the Section 479 rule engine does not model (see docs/REAL_SLICE.md: courts granted bail in 6 of 8 orders where the engine says "excluded"), so a court's outcome is not a fair right answer for the engine. The decision is never scored here.

Four fact fields from the model's JSON output, for the accused whose bail the order decides:

| Field | Gold value |
|---|---|
| IPC/BNS sections | the set of IPC or BNS sections charged in the present case (IPC 34 and BNS 3(5), common intention, left out on both sides); an empty set if the present case has only other-Act sections |
| custody_start | the arrest or custody date in the present case, only when the extract gives a full date; otherwise "not stated" (expected null) |
| first_time_offender | true / false / "not stated" (expected null) |
| other_pending_cases | true / false / "not stated" (expected null) |

The exact rules the two label readers followed are in data/real_orders_test/passes/LABEL_GUIDE.md.

NDPS, UAPA, POCSO, PMLA and other special-Act orders are kept and scored on the same four facts. Sections of those Acts are outside our offence tables and outside the model's output format (which allows only BNS and IPC codes), so they are not part of the sections field; they are listed per order in labels.jsonl (`other_act_sections_pass_a`) and reported separately (how often the model writes an other-law charge, which the product path sets aside for a lawyer). reference_date is given in the first line of every input, so it is not scored.

## Sources and selection

- Source: Indian Kanoon document pages (https://indiankanoon.org/doc/<id>/) of High Court orders dated 2024-2026, found with Indian Kanoon searches for Section 479 BNSS together with "first time offender", "no other case", "criminal antecedents", "in custody since", "one-third", "half of the maximum" and similar phrases (High Courts only), plus the orders listed in our earlier feasibility scan. 92 candidate orders (86 from the searches, 6 more from the feasibility scan); after removing duplicates, general (non-bail) orders and the orders already used in docs/REAL_SLICE.md (they were seen before, and a product rule was written after seeing them), 68 were fetched and read.
- Eligible (decided by a reader before any label was written): a High Court order dated 2024-2026 that decides bail or release of a specific undertrial in custody (not a convict's appeal or suspension of sentence, not a PIL, not anticipatory bail) and states the offence sections charged. 54 of 68 were eligible.
- To keep one fact pattern from dominating, at most 2 orders from the Allahabad exam-impersonation batch, at most 3 Enforcement Directorate (PMLA) orders and at most 5 NDPS-only orders were kept (21 capped out). The remaining 33 were put in a fixed order by the SHA-256 of their Indian Kanoon id and the first 25 were taken. Lists of the eligible, capped and unused ids: data/real_orders_test/passes/selection.json.
- 25 orders from 11 High Courts: Delhi 8, Gauhati 4, Allahabad 3, Gujarat 3, Bombay, Orissa, Himachal Pradesh, Rajasthan, Chhattisgarh, Tripura, Punjab and Haryana 1 each.

## Inputs

For each order a reader copied verbatim the passages that state, for one accused, the case and sections, the arrest or custody date or period, previous convictions or antecedents, and other cases, whatever they say. The court's decision, statute text, and names of judges, advocates and police officers were left out. Every quote was checked by code to be an exact substring of the order text. Every person's name was replaced with "the accused", "co-accused" or "another person". FIR numbers, police stations and dates are public order content and kept.

The model input is the same shape as our earlier real-order slice: `Reference date: <order date>. Extract from the court order: <quote> [...] <quote>`, wrapped in the same prompt the model was trained with (field `prompt`). File: data/real_orders_test/inputs.jsonl (25 lines, with the source URL, court and date of each order).

These are court orders, not jail case notes. They are written by judges, often quote the State and the defence, and mention other cases and other people. That makes them harder than the notes the model was trained on, and different in style.

## Labels

Two independent label passes, written from the same guide by two separate AI readers (one Claude Opus, one Claude Sonnet) that saw only the inputs file and the guide, not each other's work: data/real_orders_test/passes/labels_A.jsonl and labels_B.jsonl. A field is gold only where both passes agree (sections compared as normalised sets). Where they disagree the field is marked "disagreement" and is not scored for any model.

- Agreement: 97 of 100 fields. The 3 disagreements are all other_pending_cases (rot-03, rot-07, rot-19), listed in passes/disagreements.jsonl.
- Gold mix: sections given 17, empty (special Act only) 8; custody date given 20, not stated 5; first offender true 9, not stated 16; other pending cases true 3, false 3, not stated 16, disagreement 3.

Honest limit: these labels were checked by two independent readings by AI models, NOT by a lawyer and not by a person. No model under test wrote any label, and the labels were written before any model saw the inputs.

File: data/real_orders_test/labels.jsonl

All hashes are of the files with LF line endings, as stored in git (a Windows checkout with autocrlf turns them into CRLF; `git show HEAD:<path> | sha256sum` gives the stored bytes).

SHA-256 of labels.jsonl: `1894a1fdf4c2f95dc332088f023b28232cb4842890326d84d2292ee20a0d4ba2`

SHA-256 of inputs.jsonl: `e9ead6eea2315e17282a0abfc7d4253f321b98712e84c0c474d8a398932c34af`

SHA-256 of the scorer, scripts/score_real_orders_test.py: `e6a082e6e6e585b7adb32a35692f4e69a34e8c8ff195e24863e1f33025f73286` (with scripts/real_orders_test_norm.py: `3e8c5eee16dce07b7157af567b3d7c62b4e2824a59bbaa64c604d308767055c8`)

## Models

1. The final published model: Qwen3.5-4B with the v2inv run 1 LoRA adapter (as on Hugging Face, abhi-0404/rihai-479-qwen3.5-4b).
2. The untrained Qwen3.5-4B, same prompt.

Both run once on a private Kaggle T4 kernel, the same eval kernel as every other test (greedy decoding, zero-shot prompt, the same prompt as training).

## Scoring rule

- The model output is read with the product-path parser (`parse_model_output_lenient`): a charge written under a code other than BNS or IPC is set aside (counted and reported), and the rest must pass the output schema. If the output cannot be read, every field of that order counts as wrong.
- Sections: right if the model's set of BNS/IPC sections (normalised: upper case, no spaces, hyphens or dots, "354(A)" equals "354A"; IPC 34 and BNS 3(5) left out) equals the gold set exactly. A section the model writes under the wrong code (for example an NDPS section written as IPC) makes the set wrong.
- custody_start, first_time_offender, other_pending_cases: right if the model's value equals the gold value; "not stated" is right only when the model gives null.
- Reported per field: right / scored, for each model, with the per-order detail in runs/eval/real_orders_test_results.json. With 25 orders no statistical test is planned; the numbers are counts.
- Also reported: how many outputs were readable and how many were strictly valid JSON.

## Commitments

- Results are published whatever they are, next to this protocol.
- No input, label or scoring rule is changed after the runs. If a mistake in a label is found later, it is reported as a note next to the results, with the score both with and without the fix; the committed labels are not edited.
- No result from this test is used to train or tune any model.

Run: `uv run --offline python scripts/build_real_orders_test_labels.py` (labels from the two passes), then, after the Kaggle run, `uv run --offline python scripts/score_real_orders_test.py`.

## Results (added after the runs, 19 Dec 2026)

Pre-registration: public commit [a98782d](https://github.com/abhi-0404/rihai-479/commit/a98782d79b139a1a0977a4753096b45cb5c3c680), pushed at 13:06 IST, before the models ran. Private Kaggle T4 kernel rihai-eval-rot-4b, finished 13:27 IST, one run each, nothing changed in the protocol, inputs, labels or scorer. Raw answers: runs/eval/qwen3.5-4b/zero_shot/rot/ and runs/eval/qwen3.5-4b__v2inv/zero_shot/rot/; per-order detail: runs/eval/real_orders_test_results.json.

Facts read right, out of the orders scored for that fact:

| Fact | Orders scored | Untrained Qwen3.5-4B | Final model (run 1) |
|---|---|---|---|
| IPC/BNS sections (exact set) | 25 | 7 | 17 |
| Custody start date | 25 | 18 | 24 |
| First-time offender | 25 | 17 | 19 |
| Other pending cases | 22 | 15 | 16 |
| All four facts together | 97 fact readings | 57 | 76 |
| Answer could be read at all | 25 | 19 | 24 |

What went wrong, read from the raw answers:

- Untrained model: 6 answers could not be read (broken output or an invalid field), and it often wrote several sections as one entry ("274/275/276/420/468/471/120B/34") or put NDPS, Arms Act or Prevention of Corruption Act sections under the BNS code. The scoring rule counts both as wrong.
- Final model: the one unreadable answer gave "2024-03" as a custody date (the order says only "since March, 2024"), which the date format rejects. In 19 of 25 answers it wrote special-Act charges under their own law (for example "NDPS") rather than as BNS or IPC, so they were set aside for a lawyer, as the product path does; under the strict benchmark format only 5 of its 25 answers are valid. Section misses (8, one of them the unreadable answer): in the 2 money-laundering orders it listed the IPC sections of the earlier police case that the money-laundering case rests on, which our label rule leaves out (a reader could argue either way); in 3 orders it missed some sections; 1 listed a Prevention of Corruption Act section as BNS; 1 took a section (386) from another FIR named in the same extract and dropped 388. Other pending cases (6 misses, one the unreadable answer): the other 5 are "not stated" where the order does say there is, or is not, another case. First-time offender (6 misses, one the unreadable answer): 3 say "convicted before" where the order speaks only of a "habitual criminal", "previous history" or "multiple criminal antecedents", with no conviction; 1 says "convicted before" where the order says no prior criminal involvement other than the related cases; 1 says "not stated" where the order says no prior criminal involvement.

Reading the result: on real court text the final model reads the sections, the custody date and the case history better than the untrained model, but this is a small test (25 orders, one run per model, no statistical test) and the labels come from two independent AI readings, not a lawyer. Court orders are not jail case notes.

## Set 2 (pre-registered 19 Dec 2026, after the set-1 results)

Why: after seeing the set-1 results, the owner asked for a larger test. Set 2 adds every other order that passed the set-1 eligibility check: the 21 orders the caps removed and the 8 that came after the first 25. Set 1 is not changed in any way. Because the caps are lifted, set 2 is heavier in the patterns the caps limited: 9 NDPS-only orders, 6 Enforcement Directorate (money-laundering) orders and 6 Allahabad exam-impersonation orders (which share one bench and nearly one wording). Two set-2 orders concern the same FIR as a set-1 order (a different applicant or an earlier order of the same applicant): rot2-15 with rot-16, rot2-29 with rot-17.

Everything else is the set-1 protocol above, unchanged:
- Same passages: the fact passages were copied for all 54 eligible orders in the same step as set 1, by the same readers, with the same rules, and checked by code against the order text. Same name replacement; every one of the 29 inputs was read in full for names before labelling, which found one advocate's name ("Mr." and a surname) left in rot2-20; it was replaced with "counsel" before labelling.
- Order: by the SHA-256 of the Indian Kanoon id (data/real_orders_test_2/passes/selection.json). 29 orders from 12 High Courts (Allahabad 8, Jammu and Kashmir 4, Punjab and Haryana 3, Madras 3, Delhi 2, Rajasthan 2, Bombay 2, and 1 each from Chhattisgarh, Himachal Pradesh, Karnataka, Calcutta, Jharkhand).
- Same label guide (data/real_orders_test_2/passes/LABEL_GUIDE.md is a copy), two new independent passes (one Claude Opus, one Claude Sonnet) that saw only the set-2 inputs and the guide; a field is gold only where both agree. Agreement: 111 of 116 fields; 5 disagreements, not scored (passes/disagreements.jsonl): sections in rot2-13 and rot2-17, custody date in rot2-21 and rot2-25, other pending cases in rot2-07.
- Gold mix: sections given 12, empty (special Act only) 15; custody date given 17, not stated 10; first offender true 11, false 1, not stated 17; other pending cases true 5, false 9, not stated 14.
- Same models (untrained Qwen3.5-4B and the final model, v2inv run 1), same private Kaggle T4 eval kernel, one run each.
- Same scorer, unchanged: scripts/score_real_orders_test_2.py only points scripts/score_real_orders_test.py at the set-2 files and adds the total over both sets.
- Results are reported for set 2 alone and for both sets together (54 orders), whatever they are. Set 1 stays the headline because it is the less clustered set.

SHA-256 of data/real_orders_test_2/labels.jsonl: `9cebdeb4b183ebb29503a08e830dd0f4abe5ef441b54154ae7f22642e444175a`

SHA-256 of data/real_orders_test_2/inputs.jsonl: `944845cb95f534378f4c51b818bd023d36771ba93d4374ccf7d5b4bc394fcb35`

SHA-256 of scripts/score_real_orders_test_2.py: `d1ef82d62dd476631710a45988c78d531c1f41d07c5cb176116ac1010f81449f` (it uses scripts/score_real_orders_test.py, `e6a082e6...` as above, unchanged)

Run: `uv run --offline python scripts/build_real_orders_test_labels.py real_orders_test_2`, then after the Kaggle run `uv run --offline python scripts/score_real_orders_test_2.py`.

## Set 2 results (added after the runs, 19 Dec 2026)

Pre-registration: public commit [a43249a](https://github.com/abhi-0404/rihai-479/commit/a43249aa4ee54e84bf04e235a170d043dcc22e14), pushed at 17:03 IST, before the models ran. Private Kaggle T4 kernel rihai-eval-rot2-4b, finished at 17:33 IST, one run each, scored with the unchanged scorer (`scripts/score_real_orders_test_2.py`). Nothing in the protocol, inputs, labels or scorer was changed. Raw answers: runs/eval/qwen3.5-4b/zero_shot/rot2/ and runs/eval/qwen3.5-4b__v2inv/zero_shot/rot2/; per-order detail: runs/eval/real_orders_test_2_results.json.

| Fact read right | Set 2: scored | Untrained 4B | Final model (run 1) | Both sets: scored | Untrained 4B | Final model (run 1) |
|---|---|---|---|---|---|---|
| IPC/BNS sections (exact set) | 27 | 15 | 23 | 52 | 22 | 40 |
| Custody start date | 27 | 24 | 25 | 52 | 42 | 49 |
| First-time offender | 29 | 23 | 27 | 54 | 40 | 46 |
| Other pending cases | 28 | 17 | 18 | 50 | 32 | 34 |
| All four facts | 111 | 79 | 93 | 208 | 136 | 169 |
| Answer could be read at all | 29 | 26 | 29 | 54 | 45 | 53 |

Strictly valid JSON on set 2: untrained 15 of 29, final model 5 of 29 (24 of its answers write a special-Act charge under its own law and are read by the product path, as in set 1).

What went wrong for the final model on set 2, read from the raw answers:
- Other pending cases (10 misses): 9 times it answered "not stated" where the order says whether there is another case (7 of these say there is none, 2 say there is one), and once it said "no other case" where the order lists other cases still open. This is the same weakness as in set 1, and the largest one on real orders.
- Sections (4 misses): one kept "r/w 34" inside a section ("506(R/W34)"), one dropped the abetment section 109, one wrote NDPS sections under BNS, and one wrote IPC sections under the code BNS.
- Custody date (2 misses): one took the date from the nominal roll (22 Dec 2020) where the order also states arrest on 15 Dec 2020; one turned "arrest in August 2019" into 2019-08-01, where only a month is stated.
- First-time offender (2 misses): "convicted before" where the order says "not a first-time offender" or "past involvement" without stating a conviction.

Reading the result: set 2 agrees with set 1. The final model reads real court text better than the untrained model on every fact, most clearly on the sections and on giving an answer that can be read, and only a little better on other pending cases, where both models are weak. Same limits as set 1: AI-written labels (two independent readings, not a lawyer), one run per model, court orders not jail notes; set 2 also repeats three fact patterns.
