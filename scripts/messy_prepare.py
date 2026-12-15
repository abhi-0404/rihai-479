"""Step 1 of the messy realistic eval set: sample gold cases and write writer briefs.

Each brief gives a writer agent the facts of one case (and which facts to leave out), a persona and
2-3 kinds of mess. Gold labels come from the sampler and the rule engine, never from the writer.

Output (data/bench_messy/, gitignored like the rest of data/):
  cases.jsonl              one gold case per line: id, lang, persona, mess, record, verdict,
                           identity, distractors (the source of truth for step 3)
  briefs/batch_NN.json     the plain-language briefs, 30 per batch, one language per batch

Run: uv run --offline python scripts/messy_prepare.py        (v1: data/bench_messy)
     uv run --offline python scripts/messy_prepare.py v2     (harder v2: data/bench_messy2)

v2 (2026-11-28) answers the v1 audit ("notes are cleaner than real ones"): every brief gets two
HARD_MESS items (relative arrest dates, corrections, remand vs arrest dates, two dated entries,
loose offence names, past record told as a story, long rambling notes) plus one v1 item, and a
higher distractor rate. Own seed (3479), so no record is shared with v1.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from rihai.bench.build import DEFAULT_SEED, STYLES  # noqa: F401  (STYLES kept for reference)
from rihai.gen.distractors import check_consistency, sample_distractors
from rihai.gen.names_places import draw_identity, get_pools
from rihai.gen.sampler import Mix, class_of, default_pool, sample_records

ROOT = Path(__file__).resolve().parents[1]
N_PER_LANG = 60
LANGS = ("en", "hi", "hi-Latn", "mr")
BATCH = 30

PERSONAS = (
    "PLV jail-visit diary: a para-legal volunteer's quick handwritten-style notes after meeting the"
    " undertrial in jail, abbreviations, half sentences",
    "family WhatsApp: a relative (wife, brother, mother or son) messages the legal aid helpline,"
    " emotional, unstructured, facts scattered",
    "legal aid lawyer's diary: a DLSA panel lawyer's terse case-diary entry, legal shorthand"
    " (u/s, r/w, JC, UTP, NBW, PS), dates in mixed formats",
    "fellow inmate writing for him: an application drafted by another prisoner for the undertrial,"
    " semi-literate, polite, some spelling mistakes",
    "voice-note transcript: a speech-to-text transcript of a relative or PLV talking, filler words,"
    " numbers sometimes written as words, no punctuation in places",
    "jail welfare officer's list entry: a row copied from the undertrial review list plus a short"
    " remark, inconsistent spacing and capitalisation",
    "NGO intake form filled in a hurry: some labels, some free text, fields out of order, a few"
    " fields answered with irrelevant details",
)

MESS = (
    "facts out of order (the arrest is mentioned after unrelated details)",
    "dates in at least two different formats (e.g. 3/4/25, 03.04.2025, 3rd April 2025, month names"
    " in the note's language)",
    "typos and spelling mistakes in ordinary words (never in section numbers or dates)",
    "code-mixing: English legal words inside the other language (or Hindi words inside English)",
    "abbreviations: u/s, r/w, JC, FIR no., PS, UTP, DOA",
    "irrelevant life details: health, family money trouble, jail canteen, lawyer's fees,"
    " visit timing",
    "one fact said indirectly (e.g. 'no other matter going on anywhere' instead of 'no pending"
    " cases', or 'no court has ever sentenced him before' style wording)",
    "section written in a non-standard way (e.g. 'sec. 303(2)', 'dhara 303(2)', 'u/s 303 (2)',"
    " '303(2) of BNS'), but the number and sub-clause stay exactly the same",
)

HARD_MESS = (
    "arrest date given only relative to another calendar date written in the note (e.g. 'picked up"
    " two days after the FIR of 12.03.2024', 'arrested the day before his first production on"
    " 05/06/24'); offset 1 to 10 days, and the exact arrest date must follow by simple counting."
    " Skip this item if the arrest date is DO NOT MENTION",
    "a correction: the writer first gives a wrong arrest date or a wrong section number, then"
    " clearly corrects it in the next sentence ('sorry, not 5th, it was 7th'; 'not 303(1), it is"
    " 303(2)'). The corrected value is the true fact. Never correct a DO NOT MENTION fact",
    "remand vs arrest: the note also gives the first production / first remand date (1 to 3 days"
    " after the arrest); it must stay clear which date is the arrest. Skip this item if the arrest"
    " date is DO NOT MENTION",
    "two dated entries (an earlier visit and today's update, each with its own date); the later"
    " entry's date is the date the note is written, and the earlier one is before it",
    "loose offence description next to the section (e.g. 'chori wala case 303(2)', 'the dowry"
    " matter, 85 BNS'); each section number of the accused appears only once in the note",
    "past record told as a story, not a label (e.g. 'in 2019 the court acquitted him in the scooter"
    " case, and there is nothing else against him anywhere'), so the reader has to work out the"
    " conviction and pending facts. Never invent a conviction or case the facts do not give",
    "long and rambling (250 to 400 words), key facts scattered between unrelated details",
)

VARIANTS = {
    "v1": {"out": "bench_messy", "seed_extra": 2000, "rate": 0.7, "prefix": "messy", "hard": 0},
    "v2": {"out": "bench_messy2", "seed_extra": 3000, "rate": 0.9, "prefix": "messy2", "hard": 2},
    # v3: the "true hard" tier after the Opus audit of v2 (writers must not explain their own
    # traps; silent corrections; relative dates may cross a month or year). 30 per language.
    "v3": {"out": "bench_messy3", "seed_extra": 4000, "rate": 0.9, "prefix": "messy3", "hard": 2,
           "n_per_lang": 30},
}


def _offence_line(record) -> str:
    return "; ".join(f"{o.code.value} section {o.section}" for o in record.offences)


def _fact_lines(record) -> list[str]:
    r = record
    lines = [f"Date the note is written (state it clearly, any date format): {r.reference_date}"]
    lines.append(
        f"Offences charged (write every one, exact code and section): {_offence_line(r)}"
        if r.offences
        else "Offences: DO NOT MENTION any section or offence of this accused."
    )
    lines.append(
        f"Arrested / in custody since: {r.custody_start}"
        if r.custody_start
        else "Arrest or custody date: DO NOT MENTION (no date, no duration like 'for 2 years')."
    )
    if r.fir_date:
        lines.append(f"FIR registered on: {r.fir_date}")
    if r.first_time_offender is True:
        lines.append(
            "Previous conviction: he/she has NEVER been convicted before (say it clearly)."
        )
    elif r.first_time_offender is False:
        lines.append("Previous conviction: he/she WAS convicted before in an earlier case.")
    else:
        lines.append(
            "Previous conviction: DO NOT MENTION at all (no 'first time', no 'old case', no"
            " 'never sentenced')."
        )
    if r.other_pending_cases is True:
        lines.append("Other cases: ANOTHER criminal case against him/her is still PENDING.")
    elif r.other_pending_cases is False:
        lines.append("Other cases: NO other case is pending against him/her (say it clearly).")
    else:
        lines.append("Other pending cases: DO NOT MENTION at all.")
    return lines


def _distractor_line(d, lang: str) -> str:
    name = d.name_deva if lang in ("hi", "mr") else d.name_roman
    secs = ", ".join(f"{c} {s}" for c, s in d.sections)
    kinds = {
        "co_accused": f"a co-accused, {name}, is charged under {secs} (not this accused's charges)",
        "next_hearing": f"next court date is {d.date}",
        "bail_refused": f"a bail application was rejected on {d.date}",
        "remand_extended": f"judicial custody (remand) was extended on {d.date}",
        "chargesheet": f"chargesheet was filed on {d.date}",
        "old_case": f"an old case from {d.year} ended in {d.outcome} (so it is NOT pending and NOT"
        " a conviction)",
    }
    return kinds.get(d.kind, json.dumps(d.as_dict(), ensure_ascii=False))


def main() -> None:
    variant = (sys.argv[1:] or ["v1"])[0]
    cfg = VARIANTS[variant]
    out_dir = ROOT / "data" / cfg["out"]
    seed = DEFAULT_SEED + cfg["seed_extra"]
    pool = default_pool()
    pools = get_pools("test")
    n = cfg.get("n_per_lang", N_PER_LANG) * len(LANGS)
    pairs = sample_records(n, "test", seed, Mix(trackb_share=0.0), pool)
    # Deal languages round-robin over class-sorted records so every class is spread evenly.
    order = sorted(range(n), key=lambda i: (class_of(*pairs[i]), i))
    lang_of = {i: LANGS[rank % len(LANGS)] for rank, i in enumerate(order)}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "briefs").mkdir(exist_ok=True)
    cases = []
    by_lang: dict[str, list[dict]] = {lang: [] for lang in LANGS}
    for i, (record, verdict) in enumerate(pairs):
        lang = lang_of[i]
        rng = random.Random(f"rihai-messy:{seed}:{i}")
        identity = draw_identity(rng, pools, lang)
        distractors = sample_distractors(
            record, rng, pools, pool, rate=cfg["rate"], identity=identity
        )
        assert not check_consistency(record, distractors), i
        persona = PERSONAS[rng.randrange(len(PERSONAS))]
        if cfg["hard"]:
            mess = rng.sample(HARD_MESS, cfg["hard"]) + rng.sample(MESS, 1)
        else:
            mess = rng.sample(MESS, rng.choice((2, 3)))
        case_id = f"{cfg['prefix']}-{i:04d}"
        ident = identity.as_dict()
        cases.append(
            {
                "id": case_id,
                "lang": lang,
                "persona": persona,
                "mess": mess,
                "record": record.model_dump(mode="json"),
                "verdict": verdict.model_dump(mode="json"),
                "category": class_of(record, verdict),
                "identity": ident,
                "distractors": [d.as_dict() for d in distractors],
            }
        )
        deva = lang in ("hi", "mr")
        by_lang[lang].append(
            {
                "id": case_id,
                "language": lang,
                "accused": ident["name_deva"] if deva else ident["name_roman"],
                "parent": ident["father_deva"] if deva else ident["father_roman"],
                "gender": ident["gender"],
                "district": ident["district_deva"] if deva else ident["district_roman"],
                "persona": persona,
                "mess": mess,
                "facts": _fact_lines(record),
                "extra_irrelevant_facts": [_distractor_line(d, lang) for d in distractors],
            }
        )

    with (out_dir / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    batch_no = 0
    for lang in LANGS:
        items = by_lang[lang]
        for start in range(0, len(items), BATCH):
            batch_no += 1
            path = out_dir / "briefs" / f"batch_{batch_no:02d}.json"
            path.write_text(
                json.dumps(items[start : start + BATCH], ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
    cats: dict[str, int] = {}
    for c in cases:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
    print(f"{len(cases)} cases, {batch_no} batches, classes {cats}")


if __name__ == "__main__":
    main()
