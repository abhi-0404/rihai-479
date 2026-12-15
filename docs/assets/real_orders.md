# The 8 real court orders: strict reading against the product path

Eight real High Court bail orders, read once by each model. The right answer is the rule engine applied to facts checked by hand from the order (see docs/REAL_SLICE.md); it is not the court's decision, and the court granted bail in 6 of the 8. Same model outputs both times, only the reading differs:

- **Strict**: if the model writes even one charge under a law that is not BNS or IPC (for example a state law written as `UP`), the whole answer counts as unusable. This is the reading used for every published benchmark score.
- **Product path**: that one charge is set aside and flagged for a lawyer, and the rest goes to the rule engine. A life or death charge still excludes the person. When nothing else decides the case, the answer becomes not enough information, because the set aside charge could carry a longer term.

**Read this with care.** The product path was designed after we saw these 8 orders fail, so 8 of 8 is not a test result: it only shows the fix works on the cases that prompted it. With 8 orders from 2 courts, 4 of them sharing one pattern, this is an audit, not a score.

Regenerate with `uv run --offline python scripts/score_real_orders.py`.

## Base model, no training (`qwen3.5-4b`)

Right answers: strict 4/8, product path 4/8.

| Order | Right answer | Strict | Product path | Why (product path) |
|---|---|---|---|---|
| DLHC010344852025_1_2026-04-13 | EXCLUDED_LIFE_OR_DEATH | INSUFFICIENT_INFO | INSUFFICIENT_INFO | facts missing |
| DLHC010375622024_1_2024-09-23 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_MULTIPLE_CASES | EXCLUDED_MULTIPLE_CASES | other cases pending |
| DLHC010504822024_1_2024-09-18 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence |
| DLHC010968402024_1_2025-09-25 | INSUFFICIENT_INFO | unusable output | EXCLUDED_MULTIPLE_CASES | other cases pending, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC014514992024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review |
| UPHC014855642024_1_2025-09-25 | EXCLUDED_LIFE_OR_DEATH | unusable output | INSUFFICIENT_INFO | facts missing, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC015282582024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review |
| UPHC015513502024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review |

## Final model, run 1 (`qwen3.5-4b__v2inv`)

Right answers: strict 4/8, product path 8/8.

| Order | Right answer | Strict | Product path | Why (product path) |
|---|---|---|---|---|
| DLHC010344852025_1_2026-04-13 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review |
| DLHC010375622024_1_2024-09-23 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence |
| DLHC010504822024_1_2024-09-18 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence |
| DLHC010968402024_1_2025-09-25 | INSUFFICIENT_INFO | INSUFFICIENT_INFO | INSUFFICIENT_INFO | facts missing |
| UPHC014514992024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC014855642024_1_2025-09-25 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC015282582024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC015513502024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |

## Final model, run 2 (`qwen3.5-4b__v2inv-r2`)

Right answers: strict 4/8, product path 8/8.

| Order | Right answer | Strict | Product path | Why (product path) |
|---|---|---|---|---|
| DLHC010344852025_1_2026-04-13 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review |
| DLHC010375622024_1_2024-09-23 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence |
| DLHC010504822024_1_2024-09-18 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence |
| DLHC010968402024_1_2025-09-25 | INSUFFICIENT_INFO | INSUFFICIENT_INFO | INSUFFICIENT_INFO | facts missing |
| UPHC014514992024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC014855642024_1_2025-09-25 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC015282582024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC015513502024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |

## Final model, run 3 (`qwen3.5-4b__v2inv-r3`)

Right answers: strict 4/8, product path 8/8.

| Order | Right answer | Strict | Product path | Why (product path) |
|---|---|---|---|---|
| DLHC010344852025_1_2026-04-13 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review |
| DLHC010375622024_1_2024-09-23 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence |
| DLHC010504822024_1_2024-09-18 | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | EXCLUDED_LIFE_OR_DEATH | a life or death offence |
| DLHC010968402024_1_2025-09-25 | INSUFFICIENT_INFO | INSUFFICIENT_INFO | INSUFFICIENT_INFO | facts missing |
| UPHC014514992024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC014855642024_1_2025-09-25 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC015282582024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
| UPHC015513502024_1_2025-08-05 | EXCLUDED_LIFE_OR_DEATH | unusable output | EXCLUDED_LIFE_OR_DEATH | a life or death offence, life term has a fixed-term option, lawyer should review, a charge under a law outside BNS and IPC, lawyer should check it |
