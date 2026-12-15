# ruff: noqa: E501
"""Test-only templates for RihaiBench-479. NEVER imported by training code.

Wording, sentence order and layout differ from templates_train.py on purpose, so a model that only
memorised the training phrasing is exposed. Nothing here imports templates_train (a test checks
both directions of the import graph). Same rules as the training renderer: every present fact is
written, absent facts are skipped, nothing is invented.

Languages: en, hi (Devanagari), hi-Latn (Roman Hindi, heavier spelling noise), and mr (Marathi,
zero-shot slice: no Marathi text exists anywhere in training). The Marathi templates are drafts and
should get a native-speaker read before the benchmark is frozen.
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


_EN = [
    _t(
        "T-en-fir-1",
        "en",
        "fir",
        "\n",
        [
            ("id", "CRIME DETAIL FORM\nAccused: {name} ({son_of} {father})\nPlace: {district}"),
            ("ref", "Report generated: {ref}"),
            ("offences", "Under: {code} / {sec_word} {sections}"),
            ("custody", "Taken into custody on: {custody}"),
            ("fir", "Registered (FIR) on: {fir}"),
            ("first", _b("Prior convictions: none", "Prior convictions: yes")),
            (
                "pending",
                _b("Additional cases under trial: yes", "Additional cases under trial: none"),
            ),
        ],
    ),
    _t(
        "T-en-fir-2",
        "en",
        "fir",
        " ",
        [
            ("ref", "As of {ref}, the records of {district} police show the following."),
            ("id", "Accused person {name}, whose father is {father}."),
            ("fir", "A first information report was lodged on {fir}."),
            ("offences", "The accused faces charges under the {code}, {sec_word} {sections}."),
            ("custody", "{Sub} has been held since {custody}."),
            (
                "first",
                _b(
                    "The accused has no earlier conviction on record.",
                    "The accused has an earlier conviction on record.",
                ),
            ),
            (
                "pending",
                _b(
                    "A different case against the accused is also pending.",
                    "No different case against the accused is pending.",
                ),
            ),
        ],
    ),
    _t(
        "T-en-note-1",
        "en",
        "note",
        " ",
        [
            ("id", "Jail visit memo: inmate {name}, child of {father}, home district {district}."),
            ("custody", "Inmate says custody began {custody}."),
            ("offences", "Charges listed: {code} {sec_word} {sections}."),
            (
                "first",
                _b("No prior conviction, according to the inmate.", "Inmate was convicted before."),
            ),
            (
                "pending",
                _b(
                    "Inmate mentions a further pending case.",
                    "Inmate mentions no further pending case.",
                ),
            ),
            ("fir", "FIR date noted as {fir}."),
            ("ref", "Memo date: {ref}."),
        ],
    ),
    _t(
        "T-en-note-2",
        "en",
        "note",
        "\n",
        [
            ("ref", "[{ref}] legal aid desk"),
            ("id", "Client: {name} / {father} / {district}"),
            ("offences", "Provisions: {sec_word} {sections} ({code})"),
            ("fir", "FIR: {fir}"),
            ("custody", "Arrest date: {custody}"),
            ("first", _b("Convicted earlier? No", "Convicted earlier? Yes")),
            ("pending", _b("Second case pending? Yes", "Second case pending? No")),
        ],
    ),
    _t(
        "T-en-family-1",
        "en",
        "family",
        " ",
        [
            (
                "id",
                "Madam, it is about {poss} {rel}, {name}. {pos} father was {father}, we live in {district}.",
            ),
            ("custody", "{custody} is the day they took {obj} away."),
            ("offences", "The papers say {code} {sec_word} {sections}."),
            ("fir", "The complaint was written on {fir}."),
            (
                "first",
                _b(
                    "{Sub} has never been to court for a sentence before.",
                    "A court has sentenced {obj} before.",
                ),
            ),
            (
                "pending",
                _b("There is one more case going on.", "Nothing else is going on against them."),
            ),
            ("ref", "I am writing on {ref}."),
        ],
    ),
    _t(
        "T-en-family-2",
        "en",
        "family",
        " ",
        [
            ("ref", "On {ref} I went to the jail gate."),
            ("id", "They are holding {poss} {rel} {name}, {son_of} {father}, of {district}."),
            ("offences", "The charge is {code}, {sec_word} {sections}."),
            ("custody", "{Sub} was taken in on {custody}."),
            ("fir", "The FIR is from {fir}."),
            (
                "first",
                _b(
                    "Before this, {sub} was never found guilty.",
                    "Before this, {sub} was found guilty once.",
                ),
            ),
            (
                "pending",
                _b(
                    "Another file is open against {obj} too.",
                    "No other file is open against {obj}.",
                ),
            ),
        ],
    ),
]

_HI = [
    _t(
        "T-hi-fir-1",
        "hi",
        "fir",
        "\n",
        [
            ("id", "अपराध विवरण पत्रक\nआरोपी: {name} ({son_of} {father})\nस्थान: {district}"),
            ("ref", "रिपोर्ट की तिथि: {ref}"),
            ("offences", "अधिनियम: {code} / धारा {sections}"),
            ("custody", "हिरासत में लिया गया: {custody}"),
            ("fir", "एफ़आईआर पंजीकृत: {fir}"),
            ("first", _b("पूर्व सजा: कोई नहीं", "पूर्व सजा: है")),
            ("pending", _b("अन्य विचाराधीन मामले: हैं", "अन्य विचाराधीन मामले: नहीं हैं")),
        ],
    ),
    _t(
        "T-hi-fir-2",
        "hi",
        "fir",
        " ",
        [
            ("ref", "{ref} तक {district} पुलिस के अभिलेख में यह दर्ज है।"),
            ("id", "आरोपी {name}, पिता {father}।"),
            ("fir", "{fir} को प्रथम सूचना रिपोर्ट लिखी गई।"),
            ("offences", "आरोपी पर {code} की धारा {sections} के आरोप हैं।"),
            ("custody", "आरोपी {custody} से निरुद्ध है।"),
            (
                "first",
                _b("आरोपी की कोई पूर्व दोषसिद्धि अभिलेख में नहीं है।", "आरोपी की पूर्व दोषसिद्धि अभिलेख में है।"),
            ),
            (
                "pending",
                _b(
                    "आरोपी के विरुद्ध एक भिन्न मामला भी विचाराधीन है।",
                    "आरोपी के विरुद्ध कोई भिन्न मामला विचाराधीन नहीं है।",
                ),
            ),
        ],
    ),
    _t(
        "T-hi-note-1",
        "hi",
        "note",
        " ",
        [
            ("id", "जेल भेंट ज्ञापन: कैदी {name}, संतान {father}, गृह जिला {district}।"),
            ("custody", "कैदी के अनुसार हिरासत {custody} से शुरू हुई।"),
            ("offences", "दर्ज आरोप: {code} धारा {sections}।"),
            ("first", _b("कैदी के कथन में कोई पूर्व सजा नहीं है।", "कैदी को पहले सजा हो चुकी है।")),
            ("pending", _b("कैदी एक और लंबित मामला बताता है।", "कैदी कोई और लंबित मामला नहीं बताता।")),
            ("fir", "एफ़आईआर की तिथि {fir} लिखी है।"),
            ("ref", "ज्ञापन की तिथि: {ref}।"),
        ],
    ),
    _t(
        "T-hi-note-2",
        "hi",
        "note",
        "\n",
        [
            ("ref", "[{ref}] विधिक सहायता केंद्र"),
            ("id", "मुवक्किल: {name} / {father} / {district}"),
            ("offences", "प्रावधान: धारा {sections} ({code})"),
            ("fir", "एफ़आईआर: {fir}"),
            ("custody", "गिरफ्तारी तिथि: {custody}"),
            ("first", _b("क्या पहले सजा हुई? नहीं", "क्या पहले सजा हुई? हाँ")),
            ("pending", _b("दूसरा मामला लंबित? हाँ", "दूसरा मामला लंबित? नहीं")),
        ],
    ),
    _t(
        "T-hi-family-1",
        "hi",
        "family",
        " ",
        [
            ("id", "मैडम, बात {poss} {rel} {name} की है। पिता {father} थे, हम {district} में रहते हैं।"),
            ("custody", "{custody} वह दिन है जब उन्हें ले गए।"),
            ("offences", "कागज़ में {code} की धारा {sections} लिखी है।"),
            ("fir", "शिकायत {fir} को लिखी गई थी।"),
            (
                "first",
                _b(
                    "इन्हें पहले कभी सजा के लिए अदालत नहीं ले जाया गया।",
                    "पहले एक बार अदालत इन्हें सजा दे चुकी है।",
                ),
            ),
            ("pending", _b("एक और मामला चल रहा है।", "कोई और मामला नहीं चल रहा।")),
            ("ref", "मैं {ref} को लिख रहा हूँ।"),
        ],
    ),
    _t(
        "T-hi-family-2",
        "hi",
        "family",
        " ",
        [
            ("ref", "{ref} को मैं जेल के गेट पर गया था।"),
            ("id", "उन्होंने {poss} {rel} {name} ({son_of} {father}, {district}) को बंद कर रखा है।"),
            ("offences", "इल्ज़ाम {code}, धारा {sections} का है।"),
            ("custody", "उन्हें {custody} को अंदर लिया गया।"),
            ("fir", "एफ़आईआर {fir} से है।"),
            ("first", _b("इससे पहले वे कभी दोषी नहीं पाए गए।", "इससे पहले वे एक बार दोषी पाए गए थे।")),
            ("pending", _b("उन पर एक और फ़ाइल खुली है।", "उन पर और कोई फ़ाइल खुली नहीं है।")),
        ],
    ),
]

_HL = [
    _t(
        "T-hl-fir-1",
        "hi-Latn",
        "fir",
        "\n",
        [
            ("id", "APRADH VIVARAN\nAropi: {name} ({son_of} {father})\nSthan: {district}"),
            ("ref", "Report ki tareekh: {ref}"),
            ("offences", "Kanoon: {code} / dhara {sections}"),
            ("custody", "Hirasat mein liya: {custody}"),
            ("fir", "FIR darj: {fir}"),
            ("first", _b("Purani saza: koi nahi", "Purani saza: hai")),
            ("pending", _b("Aur chalte case: hain", "Aur chalte case: nahi hain")),
        ],
    ),
    _t(
        "T-hl-fir-2",
        "hi-Latn",
        "fir",
        " ",
        [
            ("ref", "{ref} tak {district} police ke record mein ye likha hai."),
            ("id", "Aropi {name}, pita {father}."),
            ("fir", "{fir} ko pehli soochna report likhi gayi."),
            ("offences", "Aropi par {code} ki dhara {sections} ke aarop hain."),
            ("custody", "Aropi {custody} se band hai."),
            (
                "first",
                _b(
                    "Aropi ki koi purani saza record mein nahi hai.",
                    "Aropi ki purani saza record mein hai.",
                ),
            ),
            (
                "pending",
                _b(
                    "Aropi par ek alag case bhi chal raha hai.",
                    "Aropi par koi alag case nahi chal raha.",
                ),
            ),
        ],
    ),
    _t(
        "T-hl-note-1",
        "hi-Latn",
        "note",
        " ",
        [
            ("id", "Jail mulakat memo: kaidi {name}, santan {father}, ghar zila {district}."),
            ("custody", "Kaidi ke mutabik hirasat {custody} se shuru hui."),
            ("offences", "Likhe aarop: {code} dhara {sections}."),
            (
                "first",
                _b(
                    "Kaidi ke kehne mein koi purani saza nahi hai.",
                    "Kaidi ko pehle saza ho chuki hai.",
                ),
            ),
            (
                "pending",
                _b(
                    "Kaidi ek aur pending case batata hai.",
                    "Kaidi koi aur pending case nahi batata.",
                ),
            ),
            ("fir", "FIR ki tareekh {fir} likhi hai."),
            ("ref", "Memo ki tareekh: {ref}."),
        ],
    ),
    _t(
        "T-hl-note-2",
        "hi-Latn",
        "note",
        "\n",
        [
            ("ref", "[{ref}] vidhik sahayata desk"),
            ("id", "Client: {name} / {father} / {district}"),
            ("offences", "Provision: dhara {sections} ({code})"),
            ("fir", "FIR: {fir}"),
            ("custody", "Giraftaari tareekh: {custody}"),
            ("first", _b("Pehle saza hui? Nahi", "Pehle saza hui? Haan")),
            ("pending", _b("Doosra mukadma pending? Haan", "Doosra mukadma pending? Nahi")),
        ],
    ),
    _t(
        "T-hl-family-1",
        "hi-Latn",
        "family",
        " ",
        [
            (
                "id",
                "Madam, baat {poss} {rel} {name} ki hai. Pita {father} the, hum {district} mein rehte hain.",
            ),
            ("custody", "{custody} wo din hai jab unhe le gaye."),
            ("offences", "Kagaz mein {code} ki dhara {sections} likhi hai."),
            ("fir", "Shikayat {fir} ko likhi gayi thi."),
            (
                "first",
                _b(
                    "Unhe pehle kabhi saza ke liye adalat nahi le gaye.",
                    "Pehle ek baar adalat unhe saza de chuki hai.",
                ),
            ),
            ("pending", _b("Ek aur case chal raha hai.", "Koi aur case nahi chal raha.")),
            ("ref", "Main {ref} ko likh raha hoon."),
        ],
    ),
    _t(
        "T-hl-family-2",
        "hi-Latn",
        "family",
        " ",
        [
            ("ref", "{ref} ko main jail ke gate par gaya tha."),
            (
                "id",
                "Unhone {poss} {rel} {name} ({son_of} {father}, {district}) ko band kar rakha hai.",
            ),
            ("offences", "Ilzaam {code}, dhara {sections} ka hai."),
            ("custody", "Unhe {custody} ko andar liya gaya."),
            ("fir", "FIR {fir} se hai."),
            (
                "first",
                _b(
                    "Isse pehle wo kabhi doshi nahi paaye gaye.",
                    "Isse pehle wo ek baar doshi paaye gaye the.",
                ),
            ),
            ("pending", _b("Un par ek aur file khuli hai.", "Un par aur koi file khuli nahi hai.")),
        ],
    ),
]

_MR = [
    _t(
        "T-mr-fir-1",
        "mr",
        "fir",
        " ",
        [
            ("id", "प्रथम खबरी अहवाल (एफआयआर) उतारा: आरोपी {name}, वडील {father}, रा. जि. {district}."),
            ("fir", "एफआयआर (गुन्हा नोंद) दिनांक {fir}."),
            ("custody", "आरोपीला {custody} रोजी अटक करण्यात आली."),
            ("offences", "{code_name} ({code}) च्या कलम {sections} अन्वये गुन्हा दाखल आहे."),
            (
                "first",
                _b("आरोपीला यापूर्वी कोणत्याही गुन्ह्यात शिक्षा झालेली नाही.", "आरोपीला यापूर्वी एखाद्या गुन्ह्यात शिक्षा झाली आहे."),
            ),
            ("pending", _b("आरोपीविरुद्ध आणखी एक खटला प्रलंबित आहे.", "आरोपीविरुद्ध इतर कोणताही खटला प्रलंबित नाही.")),
            ("ref", "आजची तारीख {ref} आहे."),
        ],
    ),
    _t(
        "T-mr-note-1",
        "mr",
        "note",
        "\n",
        [
            ("id", "प्रकरण टिपण\nआरोपीचे नाव: {name}\nआरोपीच्या वडिलांचे नाव: {father}\nराहण्याचा जिल्हा: {district}"),
            ("offences", "कलम: {sections} ({code})"),
            ("fir", "एफआयआर दिनांक: {fir}"),
            ("custody", "अटक दिनांक: {custody}"),
            ("first", _b("पूर्वी शिक्षा झाली आहे का: नाही", "पूर्वी शिक्षा झाली आहे का: होय")),
            ("pending", _b("इतर खटले प्रलंबित: होय", "इतर खटले प्रलंबित: नाही")),
            ("ref", "टिपणाची तारीख: {ref}"),
        ],
    ),
    _t(
        "T-mr-family-1",
        "mr",
        "family",
        " ",
        [
            ("id", "{poss} {rel} {name} ({district} जिल्हा) यांच्या प्रकरणाची माहिती हवी आहे."),
            ("custody", "पोलिसांनी त्यांना {custody} रोजी अटक केली."),
            ("offences", "{code} च्या कलम {sections} अन्वये त्यांच्यावर गुन्हा दाखल आहे."),
            ("fir", "पोलिसांनी {fir} रोजी एफआयआर नोंदवला."),
            (
                "first",
                _b("त्यांना यापूर्वी कधीही शिक्षा झालेली नाही.", "त्यांना यापूर्वी शिक्षा झाली आहे."),
            ),
            ("pending", _b("त्यांच्यावर आणखी एक खटला सुरू आहे.", "त्यांच्यावर दुसरा कोणताही खटला प्रलंबित नाही.")),
            ("ref", "आजची तारीख {ref} आहे."),
        ],
    ),
]


# ---------------------------------------------------------------------------------- distractors
# Held-out wording for the true-but-irrelevant facts of rihai.gen.distractors. It shares no sentence
# with templates_train.DISTRACTOR_WORDING (a test enforces that). Marathi is test-only.

DISTRACTOR_WORDING: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "next_hearing": (
            "The court has posted the matter to {date} for its next appearance.",
            "Following hearing: {date}.",
        ),
        "bail_rejected": (
            "Bail plea dismissed on {date}.",
            "On {date} the court declined bail.",
        ),
        "remand_extended": (
            "Custody remand renewed by the magistrate on {date}.",
            "A fresh remand order was passed on {date}.",
        ),
        "chargesheet": (
            "Charge-sheet submitted on {date}.",
            "Final police report (chargesheet) lodged on {date}.",
        ),
        "co_accused": (
            "Another accused, {name}, has been charged under {code} {sec_word} {sections}.",
            "Also named as an accused: {name} ({code} {sec_word} {sections}).",
        ),
        "old_case_acquitted": (
            "Records show a closed matter from {year} ({code} {sec_word} {sections}) in which the person was acquitted.",
            "A {year} trial under {code} {sec_word} {sections} finished with the person acquitted.",
        ),
        "old_case_discharged": (
            "A {year} matter under {code} {sec_word} {sections} was closed after the person was discharged.",
            "Records show a closed matter from {year} ({code} {sec_word} {sections}) where the person was discharged.",
        ),
    },
    "hi": {
        "next_hearing": (
            "न्यायालय ने अगली पेशी {date} को तय की है।",
            "{date} को फिर पेशी होनी है।",
        ),
        "bail_rejected": (
            "{date} को जमानत की याचिका ठुकरा दी गई।",
            "जमानत की मांग {date} को अस्वीकार हुई।",
        ),
        "remand_extended": (
            "रिमांड {date} को और बढ़ा दी गई।",
            "{date} को हिरासत की अवधि बढ़ाने का आदेश हुआ।",
        ),
        "chargesheet": (
            "{date} को अंतिम पुलिस रिपोर्ट (चार्जशीट) जमा की गई।",
            "चार्जशीट {date} को न्यायालय में पेश हुई।",
        ),
        "co_accused": (
            "एक और अभियुक्त {name} पर {code} की धारा {sections} का आरोप है।",
            "सह-आरोपी {name} को {code} की धारा {sections} में नामजद किया गया है।",
        ),
        "old_case_acquitted": (
            "{year} में निपटा एक बंद मामला ({code} की धारा {sections}) जिसमें व्यक्ति दोषमुक्त हुआ।",
            "{year} का एक निपटा हुआ मुकदमा ({code} की धारा {sections}) जिसमें व्यक्ति को दोषमुक्त किया गया।",
        ),
        "old_case_discharged": (
            "{year} का एक बंद मामला ({code} की धारा {sections}) जिसमें व्यक्ति को आरोपों से मुक्त किया गया।",
            "{year} में बंद हुआ एक मुकदमा ({code} की धारा {sections}) जिसमें व्यक्ति आरोपों से मुक्त हुआ।",
        ),
    },
    "hi-Latn": {
        "next_hearing": (
            "Adalat ne agli peshi {date} ko rakhi hai.",
            "Agla hearing {date} ko hoga.",
        ),
        "bail_rejected": (
            "Zamanat ki arzi {date} ko radd kar di gayi.",
            "{date} ko adalat ne zamanat nakaar di.",
        ),
        "remand_extended": (
            "Remand {date} ko aur badha di gayi.",
            "{date} ko hirasat ki maiyaad badhane ka aadesh aaya.",
        ),
        "chargesheet": (
            "Antim police report (chargesheet) {date} ko jama hui.",
            "Chargesheet {date} ko adalat mein pesh hui.",
        ),
        "co_accused": (
            "Ek aur aropi {name} par {code} ki dhara {sections} ka ilzaam hai.",
            "Saath mein naamzad: {name} ({code} dhara {sections}).",
        ),
        "old_case_acquitted": (
            "{year} mein nipta ek band mamla ({code} dhara {sections}), jisme vyakti doshmukt hua.",
            "{year} ka ek nipta hua mukadma ({code} dhara {sections}), jisme vyakti ko doshmukt kiya gaya.",
        ),
        "old_case_discharged": (
            "{year} ka ek band mamla ({code} dhara {sections}), jisme vyakti ko aaropon se mukt kiya gaya.",
            "{year} mein band hua ek mukadma ({code} dhara {sections}), jisme vyakti aaropon se mukt hua.",
        ),
    },
    "mr": {
        "next_hearing": (
            "पुढील सुनावणी {date} रोजी ठेवली आहे.",
            "न्यायालयाने पुढील सुनावणीसाठी {date} ही तारीख दिली आहे.",
        ),
        "bail_rejected": (
            "जामीन अर्ज {date} रोजी फेटाळण्यात आला.",
            "{date} रोजी न्यायालयाने जामीन नामंजूर केला.",
        ),
        "remand_extended": (
            "{date} रोजी कोठडीची मुदत वाढवण्यात आली.",
            "कोठडीची मुदत {date} रोजी वाढवण्यात आली.",
        ),
        "chargesheet": (
            "आरोपपत्र {date} रोजी दाखल झाले.",
            "{date} रोजी पोलिसांनी आरोपपत्र सादर केले.",
        ),
        "co_accused": (
            "सहआरोपी {name} यांच्यावर {code} चे कलम {sections} लावले आहे.",
            "या प्रकरणातील सहआरोपी {name} यांच्यावर {code} चे कलम {sections} नोंदवले आहे.",
        ),
        "old_case_acquitted": (
            "या व्यक्तीवरील {year} मधील एक जुना खटला ({code} चे कलम {sections}) निर्दोष मुक्ततेने संपला.",
            "{year} मध्ये संपलेल्या एका जुन्या खटल्यात ({code} चे कलम {sections}) या व्यक्तीची निर्दोष मुक्तता झाली.",
        ),
        "old_case_discharged": (
            "या व्यक्तीवरील {year} मधील एक जुना खटला ({code} चे कलम {sections}) आरोपमुक्तीने बंद झाला.",
            "{year} मध्ये बंद झालेल्या एका जुन्या खटल्यात ({code} चे कलम {sections}) या व्यक्तीची आरोपमुक्तता झाली.",
        ),
    },
}
validate_wording(DISTRACTOR_WORDING, ("en", "hi", "hi-Latn", "mr"))

TEMPLATES: tuple[Template, ...] = (*_EN, *_HI, *_HL, *_MR)
validate_templates(TEMPLATES)

LANGS = ("en", "hi", "hi-Latn", "mr")
_BY_KEY: dict[tuple[str, str], tuple[Template, ...]] = {}
for _tpl in TEMPLATES:
    _BY_KEY[(_tpl.lang, _tpl.style)] = (*_BY_KEY.get((_tpl.lang, _tpl.style), ()), _tpl)

NOISE_P = 0.7
NOISE_LOWER = 0.3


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
    """Render `record` with a random test template of (lang, style).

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
