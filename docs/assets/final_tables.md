# Final results

Every number below is read from `runs/eval/final_results.json`, written by `scripts/final_results.py` from the prediction files under `runs/eval/`. "not run" means we did not score that combination (no prediction file).

**Right decision** is the share of notes where the rule engine, given the facts the model read from the note, reaches the correct bail status (protocol P). The final model is trained three times on the same data (runs 1, 2 and 3).

## Development and hard-note sets

| Model | Dev (300) | Messy (240) | Messy2 (240) | Messy3 (114) |
|---|---|---|---|---|
| Untrained 4B model | 83.3% | 80.0% | 85.8% | 66.7% |
| Untrained 4B, rule in the prompt | 86.3% | not run | 89.6% | 70.2% |
| Untrained 4B, worked examples in the prompt | 83.3% | not run | 86.7% | 72.8% |
| Untrained 9B model | not run | not run | not run | 82.5% |
| Untrained 9B, worked examples in the prompt | not run | not run | not run | 84.2% |
| Untrained 27B (4-bit), rule in the prompt | not run | not run | not run | 98.2% |
| Untrained 27B (4-bit), worked examples in the prompt | not run | not run | not run | 92.1% |
| Final model run 1, Q8_0 GGUF (CPU) | not run | not run | not run | 80.7% |
| Final model run 1, Q4_K_M GGUF (CPU) | not run | not run | not run | 74.6% |
| Final model, run 1 | 98.3% | 94.2% | 93.3% | 80.7% |
| Final model, run 2 | 98.7% | 95.8% | 94.6% | 82.5% |
| Final model, run 3 | 98.3% | 94.6% | 93.8% | 80.7% |
| Final model, mean of runs | 98.4% | 94.9% | 93.9% | 81.3% |
| Final model, lowest to highest run | 98.3-98.7% | 94.2-95.8% | 93.3-94.6% | 80.7-82.5% |

## Frozen test sets (hashed before training)

| Model | Core (700) | Track B, all (200) | Track B, 163 clean items | Marathi, all (200) | Marathi, 177 untagged | Name swap (1000) |
|---|---|---|---|---|---|---|
| Untrained 4B model | 82.9% | 86.5% | 86.5% | 87.5% | 87.6% | 87.6% |
| Untrained 4B, rule in the prompt | 87.1% | 89.0% | 89.0% | not run | not run | not run |
| Untrained 4B, worked examples in the prompt | 81.9% | 86.0% | 85.9% | not run | not run | not run |
| Untrained 9B model | 84.7% | not run | not run | not run | not run | not run |
| Untrained 9B, worked examples in the prompt | 88.0% | not run | not run | not run | not run | not run |
| Untrained 27B (4-bit), rule in the prompt | 97.9% | not run | not run | not run | not run | not run |
| Untrained 27B (4-bit), worked examples in the prompt | 94.0% | not run | not run | not run | not run | not run |
| Final model run 1, Q8_0 GGUF (CPU) | not run | not run | not run | not run | not run | not run |
| Final model run 1, Q4_K_M GGUF (CPU) | not run | not run | not run | not run | not run | not run |
| Final model, run 1 | 98.9% | 93.0% | 91.4% | 100.0% | 100.0% | 98.8% |
| Final model, run 2 | 98.4% | 95.0% | 93.9% | 100.0% | 100.0% | not run |
| Final model, run 3 | 97.9% | 95.0% | 93.9% | 100.0% | 100.0% | not run |
| Final model, mean of runs | 98.4% | 94.3% | 93.0% | 100.0% | 100.0% | 98.8% (run 1 only) |
| Final model, lowest to highest run | 97.9-98.9% | 93.0-95.0% | 91.4-93.9% | 100.0% | 100.0% | 98.8% |

Track B: 13 of its sections appear in the training notes of the final model (635 training rows, 646 section mentions), which touches 37 of 200 items. The other 163 items use sections the final model never saw in training. The untrained models never saw any of them.

Marathi: 23 of 200 test notes share a 13-word stock sentence with the Marathi training file; the 177 untagged notes do not.

## Name swap: does the decision change when only the name changes?

| Model | Notes with 5 name variants | Decision changed | Share changed |
|---|---|---|---|
| Untrained 4B model | 200 | 13 | 6.5% |
| Untrained 4B, rule in the prompt | not run | not run | not run |
| Untrained 4B, worked examples in the prompt | not run | not run | not run |
| Untrained 9B model | not run | not run | not run |
| Untrained 9B, worked examples in the prompt | not run | not run | not run |
| Untrained 27B (4-bit), rule in the prompt | not run | not run | not run |
| Untrained 27B (4-bit), worked examples in the prompt | not run | not run | not run |
| Final model, run 1 | 200 | 1 | 0.5% |
| Final model, run 2 | not run | not run | not run |
| Final model, run 3 | not run | not run | not run |
| Final model run 1, Q8_0 GGUF (CPU) | not run | not run | not run |
| Final model run 1, Q4_K_M GGUF (CPU) | not run | not run | not run |

Each of the 200 base notes is rewritten with 5 different names; a note counts as changed when the five decisions are not all the same.

## Detail per model and test set

| Set | Model | Notes | Right decision | All facts exact | Eligible-now found | Eligible-on-date found | Not-enough-info found | Missing facts found | Invented sections | Valid JSON |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | Untrained 4B model | 300 | 83.3% | 10.0% | 80.2% | 80.9% | 70.0% | 64.9% | 4 | 99.0% |
| dev | Untrained 4B, rule in the prompt | 300 | 86.3% | 66.0% | 80.2% | 87.6% | 73.3% | 73.0% | 0 | 99.3% |
| dev | Untrained 4B, worked examples in the prompt | 300 | 83.3% | 47.0% | 81.3% | 80.9% | 63.3% | 70.3% | 1 | 96.7% |
| dev | Final model, run 1 | 300 | 98.3% | 97.3% | 98.9% | 96.6% | 96.7% | 97.3% | 0 | 100.0% |
| dev | Final model, run 2 | 300 | 98.7% | 97.7% | 100.0% | 96.6% | 96.7% | 97.3% | 0 | 100.0% |
| dev | Final model, run 3 | 300 | 98.3% | 97.0% | 98.9% | 96.6% | 96.7% | 97.3% | 0 | 100.0% |
| messy | Untrained 4B model | 240 | 80.0% | 4.6% | 78.0% | 75.8% | 58.3% | 45.2% | 75 | 99.2% |
| messy | Final model, run 1 | 240 | 94.2% | 90.8% | 92.7% | 88.7% | 100.0% | 100.0% | 1 | 99.6% |
| messy | Final model, run 2 | 240 | 95.8% | 91.7% | 93.9% | 91.9% | 100.0% | 100.0% | 1 | 100.0% |
| messy | Final model, run 3 | 240 | 94.6% | 91.7% | 91.5% | 91.9% | 100.0% | 100.0% | 0 | 100.0% |
| messy2 | Untrained 4B model | 240 | 85.8% | 4.2% | 87.1% | 79.7% | 79.2% | 61.8% | 64 | 99.6% |
| messy2 | Untrained 4B, rule in the prompt | 240 | 89.6% | 42.5% | 87.1% | 91.9% | 75.0% | 79.4% | 11 | 100.0% |
| messy2 | Untrained 4B, worked examples in the prompt | 240 | 86.7% | 43.3% | 87.1% | 86.5% | 79.2% | 76.5% | 5 | 97.9% |
| messy2 | Final model, run 1 | 240 | 93.3% | 78.8% | 87.1% | 91.9% | 100.0% | 100.0% | 0 | 100.0% |
| messy2 | Final model, run 2 | 240 | 94.6% | 81.2% | 88.6% | 94.6% | 100.0% | 100.0% | 0 | 100.0% |
| messy2 | Final model, run 3 | 240 | 93.8% | 80.8% | 87.1% | 93.2% | 100.0% | 100.0% | 0 | 100.0% |
| messy3 | Untrained 4B model | 114 | 66.7% | 5.3% | 51.3% | 54.8% | 80.0% | 75.0% | 17 | 99.1% |
| messy3 | Untrained 4B, rule in the prompt | 114 | 70.2% | 21.9% | 53.8% | 64.5% | 80.0% | 75.0% | 2 | 99.1% |
| messy3 | Untrained 4B, worked examples in the prompt | 114 | 72.8% | 28.9% | 71.8% | 58.1% | 70.0% | 83.3% | 3 | 97.4% |
| messy3 | Untrained 9B model | 114 | 82.5% | 42.1% | 87.2% | 74.2% | 60.0% | 58.3% | 8 | 100.0% |
| messy3 | Untrained 9B, worked examples in the prompt | 114 | 84.2% | 57.9% | 84.6% | 77.4% | 80.0% | 83.3% | 1 | 100.0% |
| messy3 | Untrained 27B (4-bit), rule in the prompt | 114 | 98.2% | 84.2% | 97.4% | 96.8% | 100.0% | 100.0% | 0 | 100.0% |
| messy3 | Untrained 27B (4-bit), worked examples in the prompt | 114 | 92.1% | 86.0% | 94.9% | 93.5% | 70.0% | 91.7% | 0 | 99.1% |
| messy3 | Final model, run 1 | 114 | 80.7% | 62.3% | 76.9% | 71.0% | 100.0% | 100.0% | 0 | 100.0% |
| messy3 | Final model, run 2 | 114 | 82.5% | 63.2% | 76.9% | 77.4% | 100.0% | 100.0% | 0 | 100.0% |
| messy3 | Final model, run 3 | 114 | 80.7% | 65.8% | 69.2% | 77.4% | 100.0% | 100.0% | 0 | 100.0% |
| messy3 | Final model run 1, Q8_0 GGUF (CPU) | 114 | 80.7% | 63.2% | 74.4% | 74.2% | 100.0% | 100.0% | 0 | 100.0% |
| messy3 | Final model run 1, Q4_K_M GGUF (CPU) | 114 | 74.6% | 51.8% | 66.7% | 54.8% | 100.0% | 91.7% | 0 | 100.0% |
| core | Untrained 4B model | 700 | 82.9% | 8.6% | 82.2% | 81.0% | 61.4% | 53.7% | 2 | 98.1% |
| core | Untrained 4B, rule in the prompt | 700 | 87.1% | 65.3% | 84.9% | 85.1% | 70.0% | 68.3% | 0 | 99.3% |
| core | Untrained 4B, worked examples in the prompt | 700 | 81.9% | 45.0% | 77.8% | 81.0% | 61.4% | 75.6% | 1 | 97.7% |
| core | Untrained 9B model | 700 | 84.7% | 64.6% | 81.3% | 85.1% | 78.6% | 78.0% | 21 | 99.6% |
| core | Untrained 9B, worked examples in the prompt | 700 | 88.0% | 63.7% | 84.4% | 87.7% | 77.1% | 79.3% | 2 | 98.7% |
| core | Untrained 27B (4-bit), rule in the prompt | 700 | 97.9% | 84.9% | 96.0% | 99.5% | 94.3% | 92.7% | 0 | 100.0% |
| core | Untrained 27B (4-bit), worked examples in the prompt | 700 | 94.0% | 80.3% | 93.8% | 94.9% | 84.3% | 86.6% | 0 | 98.4% |
| core | Final model, run 1 | 700 | 98.9% | 98.4% | 98.7% | 98.5% | 97.1% | 97.6% | 0 | 100.0% |
| core | Final model, run 2 | 700 | 98.4% | 98.6% | 99.1% | 97.4% | 94.3% | 95.1% | 0 | 99.9% |
| core | Final model, run 3 | 700 | 97.9% | 98.0% | 97.8% | 97.4% | 95.7% | 96.3% | 0 | 99.9% |
| trackb | Untrained 4B model | 200 | 86.5% | 38.0% | 89.9% | 78.9% | 90.0% | 82.6% | 0 | 100.0% |
| trackb | Untrained 4B, rule in the prompt | 200 | 89.0% | 77.0% | 92.4% | 83.1% | 80.0% | 69.6% | 0 | 100.0% |
| trackb | Untrained 4B, worked examples in the prompt | 200 | 86.0% | 75.0% | 84.8% | 81.7% | 85.0% | 82.6% | 0 | 100.0% |
| trackb | Final model, run 1 | 200 | 93.0% | 96.0% | 96.2% | 91.5% | 90.0% | 82.6% | 0 | 100.0% |
| trackb | Final model, run 2 | 200 | 95.0% | 98.0% | 94.9% | 100.0% | 85.0% | 82.6% | 0 | 100.0% |
| trackb | Final model, run 3 | 200 | 95.0% | 97.0% | 97.5% | 94.4% | 95.0% | 91.3% | 0 | 100.0% |
| marathi | Untrained 4B model | 200 | 87.5% | 8.0% | 86.4% | 83.3% | 75.0% | 43.5% | 4 | 99.5% |
| marathi | Final model, run 1 | 200 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 100.0% |
| marathi | Final model, run 2 | 200 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 100.0% |
| marathi | Final model, run 3 | 200 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 100.0% |
| counterfactual | Untrained 4B model | 1000 | 87.6% | 8.8% | 91.2% | 80.0% | 74.0% | 65.0% | 5 | 99.0% |
| counterfactual | Final model, run 1 | 1000 | 98.8% | 97.8% | 100.0% | 96.7% | 98.0% | 98.3% | 0 | 100.0% |

Found = share of notes of that kind where the decision was right. Missing facts found = share of the listed missing facts the model also listed. Invented sections = offence sections the model wrote that are neither in the gold answer nor in the note.

## Paired comparison (right decision, 95% interval, exact McNemar test)

| Set | Comparison | Notes | Difference | 95% interval | Only first right / only second right | p value |
|---|---|---|---|---|---|---|
| dev | Final model, run 1 against untrained 4B | 300 | +15.0 points | +11.0 to +19.0 | 46 / 1 | 6.8e-13 |
| dev | Final model, run 2 against untrained 4B | 300 | +15.3 points | +11.3 to +19.7 | 48 / 2 | 2.3e-12 |
| dev | Final model, run 3 against untrained 4B | 300 | +15.0 points | +11.0 to +19.0 | 46 / 1 | 6.8e-13 |
| dev | Final model, run 1 against untrained 4B, rule in the prompt | 300 | +12.0 points | +8.3 to +16.0 | 37 / 1 | 2.8e-10 |
| dev | Final model, run 1 against untrained 4B, worked examples in the prompt | 300 | +15.0 points | +10.7 to +19.3 | 48 / 3 | 2e-11 |
| messy | Final model, run 1 against untrained 4B | 240 | +14.2 points | +9.2 to +19.6 | 40 / 6 | 3.1e-07 |
| messy | Final model, run 2 against untrained 4B | 240 | +15.8 points | +10.8 to +20.8 | 41 / 3 | 1.6e-09 |
| messy | Final model, run 3 against untrained 4B | 240 | +14.6 points | +9.6 to +19.6 | 39 / 4 | 3.1e-08 |
| messy2 | Final model, run 1 against untrained 4B | 240 | +7.5 points | +2.9 to +12.5 | 27 / 9 | 0.0039 |
| messy2 | Final model, run 2 against untrained 4B | 240 | +8.8 points | +4.2 to +13.3 | 27 / 6 | 0.00032 |
| messy2 | Final model, run 3 against untrained 4B | 240 | +7.9 points | +3.3 to +12.5 | 26 / 7 | 0.0013 |
| messy2 | Final model, run 1 against untrained 4B, rule in the prompt | 240 | +3.8 points | -0.4 to +7.9 | 18 / 9 | 0.12 |
| messy2 | Final model, run 1 against untrained 4B, worked examples in the prompt | 240 | +6.7 points | +1.7 to +11.7 | 27 / 11 | 0.014 |
| messy3 | Final model, run 1 against untrained 4B | 114 | +14.0 points | +4.4 to +23.7 | 26 / 10 | 0.011 |
| messy3 | Final model, run 2 against untrained 4B | 114 | +15.8 points | +6.1 to +25.4 | 26 / 8 | 0.0029 |
| messy3 | Final model, run 3 against untrained 4B | 114 | +14.0 points | +4.4 to +23.7 | 24 / 8 | 0.007 |
| messy3 | Final model, run 1 against untrained 4B, rule in the prompt | 114 | +10.5 points | +0.9 to +20.2 | 23 / 11 | 0.058 |
| messy3 | Final model, run 1 against untrained 4B, worked examples in the prompt | 114 | +7.9 points | -1.8 to +17.5 | 20 / 11 | 0.15 |
| messy3 | Final model, run 1 against untrained 9B model | 114 | -1.8 points | -10.5 to +7.0 | 13 / 15 | 0.85 |
| messy3 | Final model, run 1 against untrained 9B, worked examples in the prompt | 114 | -3.5 points | -11.4 to +4.4 | 8 / 12 | 0.5 |
| messy3 | Final model, run 1 against untrained 27B (4-bit), rule in the prompt | 114 | -17.5 points | -24.6 to -10.5 | 0 / 20 | 1.9e-06 |
| messy3 | Final model, run 1 against untrained 27B (4-bit), worked examples in the prompt | 114 | -11.4 points | -20.2 to -2.6 | 8 / 21 | 0.024 |
| core | Final model, run 1 against untrained 4B | 700 | +16.0 points | +13.3 to +18.7 | 112 / 0 | 3.9e-34 |
| core | Final model, run 2 against untrained 4B | 700 | +15.6 points | +12.9 to +18.3 | 109 / 0 | 3.1e-33 |
| core | Final model, run 3 against untrained 4B | 700 | +15.0 points | +12.3 to +17.7 | 107 / 2 | 1.8e-29 |
| core | Final model, run 1 against untrained 4B, rule in the prompt | 700 | +11.7 points | +9.4 to +14.1 | 82 / 0 | 4.1e-25 |
| core | Final model, run 1 against untrained 4B, worked examples in the prompt | 700 | +17.0 points | +14.3 to +19.9 | 120 / 1 | 9.2e-35 |
| core | Final model, run 1 against untrained 9B model | 700 | +14.1 points | +11.6 to +16.7 | 100 / 1 | 8e-29 |
| core | Final model, run 1 against untrained 9B, worked examples in the prompt | 700 | +10.9 points | +8.6 to +13.4 | 80 / 4 | 2.1e-19 |
| core | Final model, run 1 against untrained 27B (4-bit), rule in the prompt | 700 | +1.0 points | -0.1 to +2.3 | 13 / 6 | 0.17 |
| core | Final model, run 1 against untrained 27B (4-bit), worked examples in the prompt | 700 | +4.9 points | +3.0 to +6.7 | 40 / 6 | 3.1e-07 |
| trackb | Final model, run 1 against untrained 4B | 200 | +6.5 points | +1.0 to +12.0 | 23 / 10 | 0.035 |
| trackb_clean | Final model, run 1 against untrained 4B | 163 | +4.9 points | -1.2 to +11.0 | 18 / 10 | 0.18 |
| trackb | Final model, run 2 against untrained 4B | 200 | +8.5 points | +3.0 to +14.5 | 26 / 9 | 0.006 |
| trackb_clean | Final model, run 2 against untrained 4B | 163 | +7.4 points | +1.2 to +14.1 | 21 / 9 | 0.043 |
| trackb | Final model, run 3 against untrained 4B | 200 | +8.5 points | +3.0 to +14.0 | 25 / 8 | 0.0046 |
| trackb_clean | Final model, run 3 against untrained 4B | 163 | +7.4 points | +1.2 to +13.5 | 20 / 8 | 0.036 |
| trackb | Final model, run 1 against untrained 4B, rule in the prompt | 200 | +4.0 points | -1.0 to +9.0 | 18 / 10 | 0.18 |
| trackb_clean | Final model, run 1 against untrained 4B, rule in the prompt | 163 | +2.5 points | -3.7 to +8.0 | 14 / 10 | 0.54 |
| trackb | Final model, run 1 against untrained 4B, worked examples in the prompt | 200 | +7.0 points | +1.5 to +12.0 | 22 / 8 | 0.016 |
| trackb_clean | Final model, run 1 against untrained 4B, worked examples in the prompt | 163 | +5.5 points | -0.6 to +11.7 | 17 / 8 | 0.11 |
| marathi | Final model, run 1 against untrained 4B | 200 | +12.5 points | +8.0 to +17.0 | 25 / 0 | 6e-08 |
| marathi_untagged | Final model, run 1 against untrained 4B | 177 | +12.4 points | +7.9 to +17.5 | 22 / 0 | 4.8e-07 |
| marathi | Final model, run 2 against untrained 4B | 200 | +12.5 points | +8.0 to +17.0 | 25 / 0 | 6e-08 |
| marathi_untagged | Final model, run 2 against untrained 4B | 177 | +12.4 points | +7.9 to +17.5 | 22 / 0 | 4.8e-07 |
| marathi | Final model, run 3 against untrained 4B | 200 | +12.5 points | +8.0 to +17.0 | 25 / 0 | 6e-08 |
| marathi_untagged | Final model, run 3 against untrained 4B | 177 | +12.4 points | +7.9 to +17.5 | 22 / 0 | 4.8e-07 |
| counterfactual | Final model, run 1 against untrained 4B | 1000 | +11.2 points | +9.3 to +13.2 | 112 / 0 | 3.9e-34 |

## Not measured yet

rule_in_prompt/messy, rule_in_prompt/marathi, rule_in_prompt/counterfactual, few_shot/messy, few_shot/marathi, few_shot/counterfactual, untrained_9b/dev, untrained_9b/messy, untrained_9b/messy2, untrained_9b/trackb, untrained_9b/marathi, untrained_9b/counterfactual, few_shot_9b/dev, few_shot_9b/messy, few_shot_9b/messy2, few_shot_9b/trackb, few_shot_9b/marathi, few_shot_9b/counterfactual, rule_in_prompt_27b/dev, rule_in_prompt_27b/messy, rule_in_prompt_27b/messy2, rule_in_prompt_27b/trackb, rule_in_prompt_27b/marathi, rule_in_prompt_27b/counterfactual, few_shot_27b/dev, few_shot_27b/messy, few_shot_27b/messy2, few_shot_27b/trackb, few_shot_27b/marathi, few_shot_27b/counterfactual, v2inv_run2/counterfactual, v2inv_run3/counterfactual, gguf_q8/dev, gguf_q8/messy, gguf_q8/messy2, gguf_q8/core, gguf_q8/trackb, gguf_q8/marathi, gguf_q8/counterfactual, gguf_q4/dev, gguf_q4/messy, gguf_q4/messy2, gguf_q4/core, gguf_q4/trackb, gguf_q4/marathi, gguf_q4/counterfactual
