"""Paired comparison of the week 2 models against v2 and the template arm (protocol P).

Run: uv run --offline python scripts/week2_compare.py messy messy2 messy3
"""
import sys
from pathlib import Path

from rihai.eval.stats import compare_predictions

BENCH = {
    "dev": "data/bench_build/dev.jsonl",
    "dev4": "data/bench_dev4/dev4.jsonl",
    "messy": "data/bench_messy/messy.jsonl",
    "messy2": "data/bench_messy2/messy2.jsonl",
    "messy3": "data/bench_messy3/messy3.jsonl",
}
MODELS = ["base", "v2", "rv2", "template", "rtpl", "multi4", "narr", "nsearch", "v2inv"]


def pred(model, split):
    arm = "qwen3.5-4b" + ("" if model == "base" else f"__{model}")
    return Path(f"runs/eval/{arm}/zero_shot/{split}/predictions.jsonl")


for split in sys.argv[1:]:
    print(f"== {split}")
    for ref in ("v2", "template"):
        if not pred(ref, split).exists():
            continue
        for m in MODELS:
            if m == ref or not pred(m, split).exists():
                continue
            r = compare_predictions(BENCH[split], pred(m, split), pred(ref, split), "P",
                                    n_boot=5000, seed=479)
            print(f"  {m:9s} {r['acc_a']:.3f} vs {ref} {r['acc_b']:.3f}  {r['diff']:+.3f} "
                  f"[{r['ci_low']:+.3f},{r['ci_high']:+.3f}] "
                  f"p={r['mcnemar']['p_value']:.2g} n={int(r['n'])}")
