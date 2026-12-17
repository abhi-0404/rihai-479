"""Model card numbers: every percentage comes from runs/eval/final_results.json or a listed fact."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs" / "eval" / "final_results.json"
NOTEBOOK = ROOT / "notebooks" / "kaggle_rihai479_demo.ipynb"
DOCS_CARD = ROOT / "docs" / "MODEL_CARD.md"
LONG_DASHES = (chr(0x2013), chr(0x2014))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ct = _load("card_text_under_test", "scripts/model_release/card_text.py")
bmr = _load("build_model_release_numbers", "scripts/build_model_release.py")

# Percentages that are facts, not results (source in brackets).
FACT_PERCENTS = {
    73.5,  # undertrials share of prisoners, NCRB Prison Statistics India 2023
    18.4,  # notes in a labelled-form layout before the Adaption rewrite (dataset card)
    50.8,  # the same after the rewrite
    13.3,  # Visualize: 47 of 354 hardest test notes missed (runs/visualize/final_model_mistakes.csv)
    26.9,  # Visualize: jail welfare officer's list entries missed, 14 of 52
    80.2,  # Noisy core (686 notes): untrained 4B
    96.4,  # Noisy core: run 1
    95.9,  # Noisy core: run 2
    95.2,  # Noisy core: run 3
    83.4,  # Same 686 notes without noise: untrained 4B
    99.0,  # Same 686 notes without noise: run 1
    98.5,  # Same 686 notes without noise: run 2
    98.0,  # Same 686 notes without noise: run 3
    91.7,  # Untrained 9B on the fresh notes, zero-shot, 198 of 216
    90.3,  # Untrained 9B on the fresh notes, worked examples, 195 of 216
    91.2,  # Untrained 27B with the rule on the fresh notes, 197 of 216
    71.3,  # Fresh notes made after training (runs/tmp_bench/fresh.jsonl): untrained 4B, 154 of 216
    17.2,  # Visualize: notes with u/s, DOA, JC or PS missed, 30 of 174
    9.4,  # Visualize: the same notes without them, 17 of 180
}

PERCENT = re.compile(r"(\d+(?:\.\d+)?)%")


@pytest.fixture(scope="module")
def results() -> dict:
    if not RESULTS.exists():
        pytest.skip("runs/eval/final_results.json not built")
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def _fractions(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _fractions(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _fractions(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and 0 <= obj <= 1:
        yield float(f"{100 * obj:.1f}")
        yield float(f"{100 * obj + 1e-9:.1f}")  # the cards round half up
        yield float(
            f"{100 * (1 - obj) + 1e-9:.1f}"
        )  # "wrong decisions" in the plain-words paragraph


def render(res: dict) -> str:
    values = {
        **ct.build_values(res),
        "LORA_B_SUM": "1.0",
        "LORA_B_MODULES": "2",
        "ADAPTER_SHA256": "0" * 64,
    }
    return bmr.render_card(values)


def percents(text: str) -> set[float]:
    return {float(m) for m in PERCENT.findall(text)}


def test_every_percentage_comes_from_the_results_file_or_a_fact(results):
    allowed = set(_fractions(results)) | FACT_PERCENTS
    card = render(results)
    found = percents(card)
    assert found, "the card shows no percentages at all"
    assert not (found - allowed), sorted(found - allowed)


def test_shipped_files_use_only_known_percentages(results):
    allowed = set(_fractions(results)) | FACT_PERCENTS
    texts = []
    built = ROOT / "runs" / "hf_model_release" / "README.md"
    for path in (built, DOCS_CARD):
        if path.exists():
            texts.append(path.read_text(encoding="utf-8"))
    if NOTEBOOK.exists():
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        texts += ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"]
    for text in texts:
        assert not (percents(text) - allowed), sorted(percents(text) - allowed)


def test_null_cells_print_not_run(results):
    res = copy.deepcopy(results)
    for split in ("messy3", "core"):
        for arm in ("v2inv_run1", "v2inv_run2", "v2inv_run3", "untrained"):
            res["cells"][arm][split] = None
        res["final_model_runs"][split].update(
            {"runs": {}, "n_runs": 0, "mean": None, "min": None, "max": None}
        )
    card = render(res)
    assert ct.NOT_RUN == "not run"
    assert f"| {ct.NOT_RUN} |" in card
    assert "not measured yet" not in card
    assert '"not run" means we did not score that combination' in card
    head = card.split("---")[1]
    # no metric of a null cell reaches the model-index
    assert "messy3" not in head
    assert "core" not in head
    assert "{{" not in card and "[[" not in card


def test_model_index_values_equal_the_results_file(results):
    head = render(results).split("---")[1]
    values = [float(v) for v in re.findall(r"value: ([\d.]+)", head)]
    assert values
    allowed = set(_fractions(results))
    mean_clean = {float(f"{100 * v:.1f}") for v in _group_means(results)}
    assert not (set(values) - allowed - mean_clean), sorted(set(values) - allowed - mean_clean)
    # one named check: dev run 1 against untrained
    dev1 = float(f"{100 * results['cells']['v2inv_run1']['dev']['right_decision']:.1f}")
    dev0 = float(f"{100 * results['cells']['untrained']['dev']['right_decision']:.1f}")
    assert dev1 in values and dev0 in values


def _group_means(res):
    runs = ("v2inv_run1", "v2inv_run2", "v2inv_run3")
    for group, sub in (("trackb", "clean"), ("marathi", "untagged")):
        vals = [(res[group][sub].get(r) or {}).get("right_decision") for r in runs]
        if all(v is not None for v in vals):
            yield sum(vals) / len(vals)


def test_front_matter_parses(results):
    card = render(results)
    assert card.startswith("---\n")
    head = card.split("---\n")[1]
    assert "\t" not in head
    yaml = pytest.importorskip("yaml")
    meta = yaml.safe_load(head)
    assert meta["license"] == "apache-2.0"
    assert meta["library_name"] == "peft"
    assert meta["model-index"][0]["name"] == "rihai-479-qwen3.5-4b"
    for entry in meta["model-index"][0]["results"]:
        for metric in entry["metrics"]:
            assert metric["type"] == "accuracy"
            assert 0 <= metric["value"] <= 100


def test_front_matter_has_no_tabs_and_balanced_markers_without_yaml(results):
    """Minimal check that holds even when the yaml package is missing."""
    card = render(results)
    parts = card.split("---\n")
    assert parts[0] == "" and len(parts) >= 3
    top = [ln.split(":")[0] for ln in parts[1].splitlines() if ln and not ln.startswith(" ")]
    assert top[:3] == ["license", "base_model", "library_name"]
    assert "model-index" in top


def test_no_placeholders_dashes_or_ai_credit(results):
    card = render(results)
    assert card.count("{{") == 0 and "[[" not in card
    assert sum(card.count(d) for d in LONG_DASHES) == 0
    assert "claude" not in card.lower() and "generated with" not in card.lower()
    assert "VISUALIZE" not in card and "to be added" not in card and "will be added" not in card
    assert "```mermaid" not in card


def test_track_b_never_called_unseen_for_the_final_model(results):
    card = render(results)
    for line in card.splitlines():
        if "unseen" in line:
            assert "do not call" in line.lower(), line


def test_gguf_accuracy_reads_the_results_file(results):
    assert ct.gguf_accuracy(results) in (ct.NOT_RUN, ct.pct(_gguf_in(results)))
    res = copy.deepcopy(results)
    res["gguf"] = {"messy3": {"right_decision": 0.8070175438596491}}
    assert ct.gguf_accuracy(res) == "80.7%"
    assert "GGUF accuracy on the 114 hardest notes (messy3): 80.7%" in render(res)
    res = copy.deepcopy(results)
    res.pop("gguf", None)
    for arm in [a for a in res["cells"] if "gguf" in a]:
        res["cells"].pop(arm)
    assert ct.gguf_accuracy(res) == ct.NOT_RUN


def _gguf_in(res):
    for arm, splits in res["cells"].items():
        if "gguf" in arm and splits.get("messy3"):
            return splits["messy3"]["right_decision"]
    top = (res.get("gguf") or {}).get("messy3")
    return top["right_decision"] if isinstance(top, dict) else top


def test_notebook_sentence_matches_results(results):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert ct.notebook_dev_sentence(results) in text
    assert sum(text.count(d) for d in LONG_DASHES) == 0


def test_refresh_notebook_rewrites_only_the_sentence(tmp_path, results):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "markdown":
            c["source"] = [
                s.replace(
                    ct.notebook_dev_sentence(results),
                    "On all 300 development notes the project measured 1.0% for the "
                    "untrained model and 2.0% for Rihai-479.",
                )
                for s in c["source"]
            ]
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    assert bmr.refresh_notebook(path, RESULTS) is True
    assert bmr.refresh_notebook(path, RESULTS) is False
    after = json.loads(path.read_text(encoding="utf-8"))
    assert ct.notebook_dev_sentence(results) in "".join(
        "".join(c["source"]) for c in after["cells"] if c["cell_type"] == "markdown"
    )


def _fresh(results):
    return copy.deepcopy(results)


def test_card_has_no_not_measured_yet_and_no_all_empty_rows_or_columns(results):
    card = render(results)
    assert "not measured yet" not in card
    for line in card.splitlines():
        if line.startswith("|") and ct.NOT_RUN in line and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            # a table row with a label and only "not run" data is dropped
            assert any(c != ct.NOT_RUN for c in cells[1:]), line


def test_table_drops_all_unmeasured_rows_and_columns():
    out = ct.table(
        ["Model", "A", "B", "C"],
        [
            ["x", "1%", ct.NOT_RUN, "2%"],
            ["y", ct.NOT_RUN, ct.NOT_RUN, ct.NOT_RUN],
            ["z", "3%", ct.NOT_RUN, ct.NOT_RUN],
        ],
    )
    assert "| Model | A | C |" in out
    assert "| y |" not in out and "| B " not in out
    assert "| z | 3% | not run |" in out


def test_frozen_table_shows_measured_baselines_and_swap(results):
    tbl, missing = ct.frozen_table(results)
    assert ct.pct(ct.rd(results, "rule_in_prompt", "core")) in tbl
    assert ct.pct(ct.rd(results, "few_shot", "trackb")) in tbl
    assert "13 of 200 notes changed (6.5%)" in tbl
    assert "gguf" not in tbl.lower()
    assert missing is (ct.NOT_RUN in tbl)


def test_plain_words_leads_with_the_frozen_core_set(results):
    text = ct.plain_words(results)
    assert text.startswith("On the 700 notes of the frozen core test set")
    base, final = ct.rd(results, "untrained", "core"), ct.rd(results, "v2inv_run1", "core")
    assert f"wrong decision on {ct.pct(1 - base)} of notes" in text
    assert f"on {ct.pct(1 - final)}, so it was right on {ct.pct(final)}" in text
    runs = [ct.rd(results, r, "core") for r in ct.RUNS]
    assert f"{ct.pct(runs[0])}, {ct.pct(runs[1])} and {ct.pct(runs[2])}" in text
    assert ct.pct(ct.rd(results, "rule_in_prompt", "core")) in text
    assert text.index("frozen core") < text.index("development")


def test_9b_arms_are_optional(results):
    res = _fresh(results)
    for arm in ("untrained_9b", "few_shot_9b"):
        res["cells"].pop(arm, None)
    card = render(res)
    assert "| Untrained Qwen3.5-9B" not in card and "twice the size" not in card
    assert "| Untrained 9B" not in card
    assert ct.bigger_model_note(res) == ""
    # present: one row, one honest sentence, and no "not run" noise for the other sets
    res["cells"]["untrained_9b"] = {
        s: None for s in ("dev", "messy", "messy2", "messy3", "core", "trackb", "marathi")
    }
    res["cells"]["untrained_9b"]["messy3"] = {
        **res["cells"]["untrained"]["messy3"],
        "right_decision": 0.825,
    }
    res["cells"]["few_shot_9b"] = {
        s: None for s in ("dev", "messy", "messy2", "messy3", "core", "trackb", "marathi")
    }
    card = render(res)
    # one 9B row (its label comes from the results file when present)
    rows_9b = [ln for ln in card.splitlines() if ln.startswith("| Untrained") and "9B" in ln]
    assert len(rows_9b) == 1
    assert "where the final 4B model (run 1) scores 80.7%" in card
    assert "twice the size (Qwen3.5-9B) scores 82.5%" in card
    # the margin comes from the stored paired comparison, not a rule of thumb
    row = ct._paired(res, "v2inv_run1", "untrained_9b", "messy3")
    if row is not None and not row["excludes_zero"]:
        assert "within the margin of error" in card
    frozen = ct.frozen_table(res)[0]
    assert "9B" not in frozen
    assert "few_shot_9b" in ct.BASELINES and "few_shot_9b" in ct.DEFAULT_LABELS


def test_gguf_rows_and_speed_text(results):
    rows = ct.gguf_files_rows(results)
    q8 = [r for r in rows.splitlines() if "q8_0" in r][0]
    q4 = [r for r in rows.splitlines() if "q4_k_m" in r][0]
    assert "recommended" in q8 and "recommended" not in q4
    assert "loses accuracy on hard notes" in q4
    assert "about 109 seconds per note" in ct.laptop_speed() and "88 seconds" in ct.laptop_speed()
    card = render(results)
    assert "49 seconds" not in card
    assert "hf download" not in card and "gguf/rihai-479-q8_0.gguf --local-dir" in card
    assert "llama-server -m gguf/rihai-479-q8_0.gguf" in card
    assert "q4_k_m.gguf -c" not in card


def test_adaption_section_order_and_no_win_rate_claim(results):
    card = render(results)
    i, b, e = (
        card.index(x)
        for x in ("*Invent a Dataset", "*Rewrite with a Blueprint", "*Expand (adding languages)")
    )
    assert i < b < e
    assert "*Translate.*" not in card
    assert "win rate did not predict" not in card
