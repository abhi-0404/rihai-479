# ruff: noqa: E501
"""Template-only renderers used for TRAINING (and as the Adaption input / no-Adaptive-Data arm).

27 templates: English, Hindi (Devanagari) and Roman Hindi, 9 each, in three styles:
  fir     FIR / police-station extract
  note    paralegal visit note
  family  a family member's spoken account

This module must never import templates_test (the benchmark wordings are held out); a test
enforces that. Every fact present in the record is written; facts that are not present are skipped
by the renderer, never invented. Roman Hindi words are written in one canonical spelling and
spelling noise is added at render time (rihai.gen.noise).

Wording note: "first" states whether the person was ever convicted before, "pending" whether another
case is pending. custody_start is the date of arrest.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from rihai.gen.distractors import Distractor
from rihai.gen.names_places import Identity
from rihai.gen.render_core import (
    Part,
    Rendered,
    Template,
    render_template,
    validate_templates,
    validate_wording,
)
from rihai.schema import CaseRecord


def _t(tid: str, lang: str, style: str, sep: str, parts: list[Part]) -> Template:
    return Template(id=tid, lang=lang, style=style, parts=tuple(parts), sep=sep)


def _b(true_text: str, false_text: str) -> dict[bool, str]:
    return {True: true_text, False: false_text}


# ---------------------------------------------------------------------------------- English

_EN = [
    _t(
        "en-fir-1",
        "en",
        "fir",
        " ",
        [
            ("id", "FIR extract. Accused {name}, {son_of} {father}, resident of {district}."),
            ("fir", "FIR registered on {fir}."),
            ("custody", "The accused was arrested on {custody}."),
            ("offences", "Case registered under {sec_word} {sections} of the {code}."),
            (
                "first",
                _b(
                    "Antecedents: the accused has never been convicted before.",
                    "Antecedents: the accused has a previous conviction.",
                ),
            ),
            (
                "pending",
                _b(
                    "Another case is pending against the accused.",
                    "No other case is pending against the accused.",
                ),
            ),
            ("ref", "Status as on {ref}."),
        ],
    ),
    _t(
        "en-fir-2",
        "en",
        "fir",
        " ",
        [
            ("id", "Police station extract, district {district}: {name}, {son_of} {father}."),
            ("offences", "Charged under {code}, {sec_word} {sections}."),
            ("fir", "Date of FIR: {fir}."),
            ("custody", "Date of arrest: {custody}."),
            (
                "first",
                _b(
                    "Criminal antecedents: nil (no previous conviction).",
                    "Criminal antecedents: previously convicted.",
                ),
            ),
            ("pending", _b("Other pending cases: yes.", "Other pending cases: none.")),
            ("ref", "Date of this extract: {ref}."),
        ],
    ),
    _t(
        "en-fir-3",
        "en",
        "fir",
        " ",
        [
            ("id", "Under-trial {name} ({son_of} {father}), {district}, is in judicial custody."),
            ("custody", "In custody since {custody}."),
            ("offences", "Offences: {sec_word} {sections} {code}."),
            ("fir", "FIR dated {fir}."),
            ("first", _b("{Sub} has never been convicted before.", "{Sub} was convicted earlier.")),
            (
                "pending",
                _b(
                    "A second case is pending against {obj}.",
                    "There is no second case pending against {obj}.",
                ),
            ),
            ("ref", "Today is {ref}."),
        ],
    ),
    _t(
        "en-note-1",
        "en",
        "note",
        "\n",
        [
            (
                "id",
                "Case note (paralegal visit)\nName: {name}\nFather: {father}\nDistrict: {district}",
            ),
            ("offences", "Sections: {sections} {code}"),
            ("fir", "FIR date: {fir}"),
            ("custody", "In custody since: {custody}"),
            ("first", _b("Previous conviction: no", "Previous conviction: yes")),
            ("pending", _b("Other cases pending: yes", "Other cases pending: no")),
            ("ref", "Note written on: {ref}"),
        ],
    ),
    _t(
        "en-note-2",
        "en",
        "note",
        " ",
        [
            ("id", "Met {name}, {son_of} {father} of {district}, in the lock-up."),
            ("ref", "Date of visit: {ref}."),
            ("offences", "{Sub} is accused under {sec_word} {sections} {code}."),
            ("fir", "The FIR is dated {fir}."),
            ("custody", "{Sub} has been in custody since {custody}."),
            (
                "first",
                _b(
                    "{Sub} says {sub} has never been convicted.",
                    "{Sub} says {sub} was convicted once before.",
                ),
            ),
            ("pending", _b("{Sub} has one more case pending.", "{Sub} has no other case pending.")),
        ],
    ),
    _t(
        "en-note-3",
        "en",
        "note",
        "\n",
        [
            ("id", "- Prisoner: {name}, {son_of} {father}, {district}"),
            ("custody", "- Arrested: {custody}"),
            ("offences", "- Charge: {code} {sec_word} {sections}"),
            ("first", _b("- Never convicted before", "- Has a previous conviction")),
            ("pending", _b("- Another case pending: yes", "- Another case pending: no")),
            ("fir", "- FIR: {fir}"),
            ("ref", "- Date today: {ref}"),
        ],
    ),
    _t(
        "en-family-1",
        "en",
        "family",
        " ",
        [
            ("id", "My {rel} {name} ({son_of} {father}) is from {district}."),
            ("custody", "The police picked {obj} up on {custody}."),
            ("offences", "They put {sec_word} {sections} of the {code} on {obj}."),
            ("fir", "The report was written on {fir}."),
            (
                "first",
                _b(
                    "{Sub} has never been convicted of anything before.",
                    "{Sub} was convicted once before.",
                ),
            ),
            (
                "pending",
                _b(
                    "One more case is running against {obj}.",
                    "There is no other case against {obj}.",
                ),
            ),
            ("ref", "I am telling you this on {ref}."),
        ],
    ),
    _t(
        "en-family-2",
        "en",
        "family",
        " ",
        [
            (
                "id",
                "Sir, {poss} {rel} {name} is in jail. {Pos} father is {father}, district {district}.",
            ),
            ("fir", "The FIR was filed on {fir}."),
            ("offences", "The police station made a case under {code} {sec_word} {sections}."),
            ("custody", "{Sub} was arrested on {custody}."),
            (
                "first",
                _b(
                    "No court has given {obj} a sentence before.",
                    "{Sub} has had a sentence before.",
                ),
            ),
            ("pending", _b("Another case is also going on.", "No other case is going on.")),
            ("ref", "Today's date is {ref}."),
        ],
    ),
    _t(
        "en-family-3",
        "en",
        "family",
        " ",
        [
            ("id", "I came to ask about {poss} {rel}, {name}, {son_of} {father}, from {district}."),
            ("ref", "It is {ref} today."),
            ("custody", "{Sub} has been locked up since {custody}."),
            ("offences", "The charge is {code} {sec_word} {sections}."),
            ("fir", "The case was registered on {fir}."),
            (
                "first",
                _b(
                    "{Sub} was never punished by any court earlier.",
                    "{Sub} was punished by a court once earlier.",
                ),
            ),
            (
                "pending",
                _b("{Sub} also has another case pending.", "{Sub} has no other case pending."),
            ),
        ],
    ),
]

# ---------------------------------------------------------------------------------- Hindi

_HI = [
    _t(
        "hi-fir-1",
        "hi",
        "fir",
        " ",
        [
            ("id", "प्राथमिकी सार: अभियुक्त {name}, {son_of} {father}, निवासी {district}।"),
            ("fir", "प्रथम सूचना रिपोर्ट दिनांक {fir} को दर्ज हुई।"),
            ("custody", "अभियुक्त को {custody} को गिरफ्तार किया गया।"),
            ("offences", "{code_name} ({code}) की धारा {sections} में मामला दर्ज है।"),
            ("first", _b("पूर्व में कोई सजा नहीं हुई है, कभी दोषी नहीं ठहराया गया।", "पूर्व में सजा हो चुकी है।")),
            ("pending", _b("अभियुक्त के विरुद्ध एक अन्य मामला भी लंबित है।", "कोई अन्य मामला लंबित नहीं है।")),
            ("ref", "आज की तारीख {ref} है।"),
        ],
    ),
    _t(
        "hi-fir-2",
        "hi",
        "fir",
        " ",
        [
            ("id", "थाना सार, जनपद {district}: {name}, {son_of} {father}।"),
            ("offences", "अपराध: {code} की धारा {sections}।"),
            ("fir", "एफ़आईआर की तारीख: {fir}।"),
            ("custody", "गिरफ्तारी की तारीख: {custody}।"),
            ("first", _b("पूर्व दोषसिद्धि: नहीं।", "पूर्व दोषसिद्धि: हाँ।")),
            ("pending", _b("अन्य लंबित मुकदमे: हाँ।", "अन्य लंबित मुकदमे: नहीं।")),
            ("ref", "सार की तिथि: {ref}।"),
        ],
    ),
    _t(
        "hi-fir-3",
        "hi",
        "fir",
        " ",
        [
            (
                "id",
                "विचाराधीन बंदी {name} ({son_of} {father}), निवासी {district}, न्यायिक हिरासत में है।",
            ),
            ("custody", "वह {custody} से हिरासत में है।"),
            ("offences", "मामला {code} की धारा {sections} के अंतर्गत है।"),
            ("fir", "मुकदमा {fir} को दर्ज हुआ।"),
            (
                "first",
                _b("इससे पहले उसे कभी दोषी नहीं ठहराया गया।", "इससे पहले उसे दोषी ठहराया जा चुका है।"),
            ),
            (
                "pending",
                _b("उसके विरुद्ध दूसरा मुकदमा भी लंबित है।", "उसके विरुद्ध कोई दूसरा मुकदमा लंबित नहीं है।"),
            ),
            ("ref", "आज दिनांक {ref} है।"),
        ],
    ),
    _t(
        "hi-note-1",
        "hi",
        "note",
        "\n",
        [
            ("id", "केस नोट (पैरालीगल)\nनाम: {name}\nपिता का नाम: {father}\nजिला: {district}"),
            ("offences", "धारा: {sections} ({code})"),
            ("fir", "एफ़आईआर तिथि: {fir}"),
            ("custody", "हिरासत की शुरुआत: {custody}"),
            ("first", _b("पिछली सजा: नहीं", "पिछली सजा: हाँ (पहले सजा हो चुकी है)")),
            ("pending", _b("अन्य मुकदमे लंबित: हाँ", "अन्य मुकदमे लंबित: नहीं")),
            ("ref", "नोट की तारीख: {ref}"),
        ],
    ),
    _t(
        "hi-note-2",
        "hi",
        "note",
        " ",
        [
            ("id", "जेल में {name}, {son_of} {father}, जिला {district}, से मुलाकात हुई।"),
            ("ref", "मुलाकात की तारीख {ref} है।"),
            ("custody", "वे {custody} से हिरासत में हैं।"),
            ("offences", "उन पर {code} की धारा {sections} लगी है।"),
            ("fir", "एफ़आईआर {fir} की है।"),
            ("first", _b("उन्हें पहले कभी सजा नहीं हुई।", "उन्हें पहले एक बार सजा हो चुकी है।")),
            ("pending", _b("एक और मुकदमा चल रहा है।", "कोई और मुकदमा नहीं चल रहा।")),
        ],
    ),
    _t(
        "hi-note-3",
        "hi",
        "note",
        "\n",
        [
            ("id", "- बंदी: {name}, {son_of} {father}, {district}"),
            ("custody", "- गिरफ्तारी: {custody}"),
            ("offences", "- आरोप: {code} धारा {sections}"),
            ("first", _b("- पहले कभी सजा नहीं", "- पहले सजा हो चुकी है")),
            ("pending", _b("- दूसरा मामला लंबित: हाँ", "- दूसरा मामला लंबित: नहीं")),
            ("fir", "- एफ़आईआर: {fir}"),
            ("ref", "- आज की तिथि: {ref}"),
        ],
    ),
    _t(
        "hi-family-1",
        "hi",
        "family",
        " ",
        [
            ("id", "{poss} {rel} {name} ({son_of} {father}), {district} से हैं।"),
            ("custody", "पुलिस उन्हें {custody} को पकड़कर ले गई।"),
            ("offences", "उन पर {code} की धारा {sections} लगाई है।"),
            ("fir", "रिपोर्ट {fir} को लिखी गई थी।"),
            (
                "first",
                _b("इससे पहले उन्हें कभी किसी मामले में सजा नहीं हुई।", "इससे पहले एक बार उन्हें सजा हो चुकी है।"),
            ),
            ("pending", _b("एक और मुकदमा उन पर चल रहा है।", "उन पर और कोई मुकदमा नहीं चल रहा।")),
            ("ref", "यह बात आज {ref} की है।"),
        ],
    ),
    _t(
        "hi-family-2",
        "hi",
        "family",
        " ",
        [
            ("id", "साहब, {poss} {rel} {name} जेल में हैं। पिता का नाम {father}, जिला {district}।"),
            ("custody", "{custody} को उन्हें पुलिस ने गिरफ्तार किया था।"),
            ("offences", "थाने वालों ने {code} की धारा {sections} में केस बनाया।"),
            ("fir", "एफ़आईआर {fir} की है।"),
            ("first", _b("पहले कभी कोई सजा नहीं हुई है।", "पहले एक सजा हो चुकी है।")),
            ("pending", _b("उन पर एक दूसरा केस भी चल रहा है।", "दूसरा कोई केस नहीं चल रहा है।")),
            ("ref", "आज की तारीख {ref} है।"),
        ],
    ),
    _t(
        "hi-family-3",
        "hi",
        "family",
        " ",
        [
            ("id", "{poss} {rel}, {name}, {district} के हैं। उनके पिता का नाम {father} है।"),
            ("ref", "आज {ref} है, इसलिए जानकारी चाहिए।"),
            ("fir", "पुलिस ने {fir} को रिपोर्ट दर्ज की थी।"),
            ("offences", "मुकदमा {code} की धारा {sections} का है।"),
            ("custody", "वे {custody} से जेल में बंद हैं।"),
            ("first", _b("उन्हें पहले किसी अदालत ने सजा नहीं दी।", "उन्हें पहले एक बार अदालत सजा दे चुकी है।")),
            (
                "pending",
                _b("उनका एक और मामला अदालत में चल रहा है।", "उनका और कोई मामला अदालत में नहीं है।"),
            ),
        ],
    ),
]

# ---------------------------------------------------------------------------------- Roman Hindi
# Canonical spellings; noise.noisify varies the lexicon words at render time.

_HL = [
    _t("hl-fir-1", "hi-Latn", "fir", " ", [
        ("id", "FIR ka saar. Aropi {name}, {son_of} {father}, nivasi {district}."),
        ("fir", "FIR {fir} ko darj hui."),
        ("custody", "Giraftaari ki tareekh {custody} hai."),
        ("offences", "Dhara {sections} {code} mein mukadma darj hai."),
        ("first", _b("Pehle kabhi saza nahi hui, kabhi doshi nahi thehraya gaya.", "Pehle saza ho chuki hai.")),
        ("pending", _b("Ek aur mukadma pending hai.", "Koi aur mukadma pending nahi hai.")),
        ("ref", "Aaj ki tareekh {ref} hai."),
    ]),
    _t("hl-fir-2", "hi-Latn", "fir", " ", [
        ("id", "Thana saar, zila {district}: {name} {son_of} {father}."),
        ("offences", "Jurm: {code} ki dhara {sections}."),
        ("fir", "FIR ki tareekh: {fir}."),
        ("custody", "Giraftaari: {custody}."),
        ("first", _b("Pehle ki saza: nahi.", "Pehle ki saza: haan.")),
        ("pending", _b("Aur koi mukadma: haan.", "Aur koi mukadma: nahi.")),
        ("ref", "Saar ki tareekh: {ref}."),
    ]),
    _t("hl-fir-3", "hi-Latn", "fir", " ", [
        ("id", "Bandi {name} ({son_of} {father}), {district}, jail mein hai."),
        ("custody", "Wo {custody} se hirasat mein hai."),
        ("offences", "Case {code} ki dhara {sections} ka hai."),
        ("fir", "Mukadma {fir} ko darj hua."),
        ("first", _b("Isse pehle kabhi saza nahi hui.", "Isse pehle saza ho chuki hai.")),
        ("pending", _b("Doosra mukadma bhi pending hai.", "Doosra koi mukadma pending nahi hai.")),
        ("ref", "Aaj {ref} hai."),
    ]),
    _t("hl-note-1", "hi-Latn", "note", "\n", [
        ("id", "Case note (paralegal)\nNaam: {name}\nPita: {father}\nZila: {district}"),
        ("offences", "Dhara: {sections} ({code})"),
        ("fir", "FIR tareekh: {fir}"),
        ("custody", "Hirasat shuru: {custody}"),
        ("first", _b("Pichhli saza: nahi", "Pichhli saza: haan (pehle saza ho chuki)")),
        ("pending", _b("Aur case pending: haan", "Aur case pending: nahi")),
        ("ref", "Note ki tareekh: {ref}"),
    ]),
    _t("hl-note-2", "hi-Latn", "note", " ", [
        ("id", "Aaj jail mein {name}, {son_of} {father}, zila {district}, se mile."),
        ("ref", "Mulakat ki tareekh {ref}."),
        ("custody", "Wo {custody} se hirasat mein hain."),
        ("offences", "Un par {code} ki dhara {sections} lagi hai."),
        ("fir", "FIR {fir} ki hai."),
        ("first", _b("Pehle kabhi saza nahi hui.", "Pehle ek baar saza ho chuki hai.")),
        ("pending", _b("Ek aur mukadma chal raha hai.", "Koi aur mukadma nahi chal raha.")),
    ]),
    _t("hl-note-3", "hi-Latn", "note", "; ", [
        ("id", "Bandi: {name} ({son_of} {father}), {district}"),
        ("custody", "giraftaari {custody}"),
        ("offences", "dhara {sections} {code}"),
        ("first", _b("pehle saza nahi", "pehle saza ho chuki")),
        ("pending", _b("doosra case pending hai", "doosra case pending nahi")),
        ("fir", "FIR {fir}"),
        ("ref", "aaj ki tareekh {ref}"),
    ]),
    _t("hl-family-1", "hi-Latn", "family", " ", [
        ("id", "{poss} {rel} {name} ({son_of} {father}) {district} se hain."),
        ("custody", "Police unhe {custody} ko pakad kar le gayi."),
        ("offences", "Un par {code} ki dhara {sections} lagayi hai."),
        ("fir", "Report {fir} ko likhi gayi thi."),
        ("first", _b("Isse pehle unhe kabhi saza nahi hui.", "Isse pehle ek baar saza ho chuki hai.")),
        ("pending", _b("Ek aur mukadma un par chal raha hai.", "Un par aur koi mukadma nahi hai.")),
        ("ref", "Ye baat aaj {ref} ki hai."),
    ]),
    _t("hl-family-2", "hi-Latn", "family", " ", [
        ("id", "Sahab, {poss} {rel} {name} jail mein hain. Pita ka naam {father}, zila {district}."),
        ("custody", "{custody} ko unhe police ne pakad liya tha."),
        ("offences", "Thane walon ne {code} ki dhara {sections} mein case banaya."),
        ("fir", "FIR {fir} ki hai."),
        ("first", _b("Pehle kabhi koi saza nahi hui hai.", "Pehle ek saza ho chuki hai.")),
        ("pending", _b("Un par ek doosra case bhi chal raha hai.", "Doosra koi case nahi chal raha hai.")),
        ("ref", "Aaj ki tareekh {ref} hai."),
    ]),
    _t("hl-family-3", "hi-Latn", "family", " ", [
        ("id", "{poss} {rel}, {name}, {district} ke hain. Unke pita ka naam {father} hai."),
        ("ref", "Aaj {ref} hai, isliye jaankari chahiye."),
        ("fir", "Police ne {fir} ko report darj ki thi."),
        ("offences", "Mukadma {code} ki dhara {sections} ka hai."),
        ("custody", "Wo {custody} se jail mein band hain."),
        ("first", _b("Unhe pehle kisi adalat ne saza nahi di.", "Unhe pehle ek baar adalat saza de chuki hai.")),
        ("pending", _b("Unka ek aur case adalat mein chal raha hai.", "Unka aur koi case adalat mein nahi hai.")),
    ]),
]  # fmt: skip


# ---------------------------------------------------------------------------------- distractors
# Sentences for the true-but-irrelevant facts of rihai.gen.distractors (next hearing, bail refused,
# remand extended, chargesheet, a co-accused, an old case that ended in acquittal or discharge).
# They are style-neutral (no pronouns), carry no "pending" or "convicted" words, and share no
# sentence with templates_test.DISTRACTOR_WORDING (a test enforces that).

DISTRACTOR_WORDING: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "next_hearing": (
            "The next hearing is fixed for {date}.",
            "Next date in court: {date}.",
            "The matter is listed again on {date}.",
        ),
        "bail_rejected": (
            "The bail application was rejected on {date}.",
            "Bail was refused by the court on {date}.",
        ),
        "remand_extended": (
            "Judicial remand was extended on {date}.",
            "The court extended the remand on {date}.",
        ),
        "chargesheet": (
            "The chargesheet was filed on {date}.",
            "Police submitted the final report on {date}.",
        ),
        "co_accused": (
            "Co-accused {name} is booked under {code} {sec_word} {sections}.",
            "A co-accused, {name}, faces {sec_word} {sections} of the {code}.",
        ),
        "old_case_acquitted": (
            "In {year}, an old case under {code} {sec_word} {sections} ended in acquittal.",
            "An old case from {year} under {code} {sec_word} {sections} ended with an acquittal.",
        ),
        "old_case_discharged": (
            "In {year}, an old case under {code} {sec_word} {sections} ended in discharge.",
            "An old case from {year} under {code} {sec_word} {sections} was closed with a discharge.",
        ),
    },
    "hi": {
        "next_hearing": (
            "अगली सुनवाई {date} को है।",
            "मामले की अगली तारीख {date} लगी है।",
        ),
        "bail_rejected": (
            "जमानत अर्जी {date} को खारिज हो गई।",
            "अदालत ने {date} को जमानत से इनकार किया।",
        ),
        "remand_extended": (
            "{date} को न्यायिक रिमांड बढ़ाई गई।",
            "रिमांड की अवधि {date} को आगे बढ़ाई गई।",
        ),
        "chargesheet": (
            "आरोप पत्र {date} को दाखिल हुआ।",
            "पुलिस ने {date} को चार्जशीट पेश की।",
        ),
        "co_accused": (
            "सह-अभियुक्त {name} पर {code_name} ({code}) की धारा {sections} लगी है।",
            "सह-अभियुक्त {name} के विरुद्ध {code} की धारा {sections} में मुकदमा है।",
        ),
        "old_case_acquitted": (
            "वर्ष {year} का एक पुराना मामला, {code} की धारा {sections} का, बरी होने के साथ खत्म हुआ।",
            "{year} का एक पुराना मामला ({code} की धारा {sections}) बरी होने पर समाप्त हुआ।",
        ),
        "old_case_discharged": (
            "वर्ष {year} का एक पुराना मामला, {code} की धारा {sections} का, आरोपमुक्त होने पर खत्म हुआ।",
            "{year} का एक पुराना मामला ({code} की धारा {sections}) आरोपमुक्ति के साथ बंद हुआ।",
        ),
    },
    "hi-Latn": {
        "next_hearing": (
            "Agli sunwai {date} ko hai.",
            "Case ki agli tareekh {date} lagi hai.",
        ),
        "bail_rejected": (
            "Zamanat arzi {date} ko khaarij ho gayi.",
            "{date} ko adalat ne zamanat dene se mana kar diya.",
        ),
        "remand_extended": (
            "{date} ko judicial remand badhayi gayi.",
            "Remand ki avadhi {date} ko aage badhayi gayi.",
        ),
        "chargesheet": (
            "Chargesheet {date} ko dakhil hui.",
            "Police ne {date} ko chargesheet pesh ki.",
        ),
        "co_accused": (
            "Saath ke aropi {name} par {code} ki dhara {sections} lagi hai.",
            "Co-accused {name} ke khilaf {code} ki dhara {sections} mein mukadma hai.",
        ),
        "old_case_acquitted": (
            "{year} ka ek purana case, {code} ki dhara {sections} ka, bari hone par khatam hua.",
            "{year} ka ek purana mukadma ({code} ki dhara {sections}) bari hone ke saath khatam hua.",
        ),
        "old_case_discharged": (
            "{year} ka ek purana case, {code} ki dhara {sections} ka, aaropmukt hone par band hua.",
            "{year} ka ek purana mukadma ({code} ki dhara {sections}) aaropmukti ke saath band hua.",
        ),
    },
}
validate_wording(DISTRACTOR_WORDING, ("en", "hi", "hi-Latn"))

TEMPLATES: tuple[Template, ...] = (*_EN, *_HI, *_HL)
validate_templates(TEMPLATES)

LANGS = ("en", "hi", "hi-Latn")
_BY_KEY: dict[tuple[str, str], tuple[Template, ...]] = {}
for _tpl in TEMPLATES:
    _BY_KEY.setdefault((_tpl.lang, _tpl.style), ())
    _BY_KEY[(_tpl.lang, _tpl.style)] += (_tpl,)

NOISE_P = 0.5
NOISE_LOWER = 0.15


def render(
    record: CaseRecord,
    identity: Identity,
    *,
    lang: str,
    style: str,
    rng: random.Random,
    stated_max: bool = False,
    distractors: Sequence[Distractor] = (),
) -> Rendered:
    """Render `record` with a random training template of (lang, style).

    `distractors` are written with DISTRACTOR_WORDING (none by default).
    """
    template = rng.choice(_BY_KEY[(lang, style)])
    return render_template(
        template,
        record,
        identity,
        rng,
        stated_max=stated_max,
        noise_p=NOISE_P,
        noise_lower=NOISE_LOWER,
        distractors=distractors,
        wording=DISTRACTOR_WORDING,
    )
