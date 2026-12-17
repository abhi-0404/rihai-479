# Which way the mistakes go

Columns: **Wrong** is the number of notes where the decision differs from the gold status (right decision, as in the rest of the project). **Wrongly says eligible now** is a note where the model's status is ELIGIBLE_NOW but the gold status is something else (a false alarm: a person would be sent for a check who should not be). **Misses an eligible-now person** is a note where the gold status is ELIGIBLE_NOW and the model says anything else (a person the law already says can be considered for bail is not flagged); the last number in brackets is how many of those the model answered with INSUFFICIENT_INFO. **Excluded person shown as eligible** is a note whose gold status is an EXCLUDED status and the model says ELIGIBLE_NOW or ELIGIBLE_ON_DATE. All columns are counts of notes, not percentages.

Source: `runs/eval/<model>/zero_shot/<set>/.../per_item.jsonl`, built by `scripts/error_direction.py`. Frozen test sets and the hardest set (messy3).

| Set | Model | Notes | Wrong | Wrongly says eligible now | Misses an eligible-now person (of which INSUFFICIENT_INFO) | Excluded person shown as eligible |
|---|---|---|---|---|---|---|
| core | Untrained 4B | 700 | 120 | 16 | 40 (9) | 2 |
| core | Rihai-479 run 1 | 700 | 8 | 1 | 3 (1) | 0 |
| core | Rihai-479 run 2 | 700 | 11 | 4 | 2 (0) | 0 |
| core | Rihai-479 run 3 | 700 | 15 | 3 | 5 (1) | 0 |
| messy3 | Untrained 4B | 114 | 38 | 3 | 19 (15) | 0 |
| messy3 | Rihai-479 run 1 | 114 | 22 | 0 | 9 (7) | 0 |
| messy3 | Rihai-479 run 2 | 114 | 20 | 0 | 9 (7) | 0 |
| messy3 | Rihai-479 run 3 | 114 | 22 | 0 | 12 (8) | 0 |
| trackb | Untrained 4B | 200 | 27 | 4 | 8 (2) | 0 |
| trackb | Rihai-479 run 1 | 200 | 14 | 0 | 3 (0) | 0 |
| trackb | Rihai-479 run 2 | 200 | 10 | 0 | 4 (0) | 0 |
| trackb | Rihai-479 run 3 | 200 | 10 | 0 | 2 (0) | 0 |
| marathi | Untrained 4B | 200 | 25 | 4 | 9 (1) | 0 |
| marathi | Rihai-479 run 1 | 200 | 0 | 0 | 0 (0) | 0 |
| marathi | Rihai-479 run 2 | 200 | 0 | 0 | 0 (0) | 0 |
| marathi | Rihai-479 run 3 | 200 | 0 | 0 | 0 (0) | 0 |
