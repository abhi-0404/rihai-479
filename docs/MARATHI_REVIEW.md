# Marathi review: rihai/gen/templates_test.py and rihai/gen/noise.py

Reviewer lens: Maharashtra police / jail / court register. Placeholders in every proposed string are
identical to the current string. Nothing in the code was edited.

## Scope

- 27 Marathi template strings (3 templates x 9 variants: T-mr-fir-1, T-mr-note-1, T-mr-family-1; the
  `first` and `pending` parts count twice because of the True/False texts).
- 14 Marathi distractor strings (7 keys x 2 variants).
- 15 rendered items read from `bench_frozen/marathi.jsonl` (rows 1, 13, 28, 38, 55, 63, 82, 88, 109,
  113, 136, 138, 163, 188, 190 of the file).
- `noise.py`: `MONTHS_MR`, the shared numeric formats and the three `mr` date variants.
- Total reviewed: 41 strings, plus the date formats. Proposed changes: 25 strings.

## Overall verdict

Usable as a zero-shot Marathi slice, with no Hindi leakage. Vocabulary is genuinely Marathi:
आहे / नाही / होय, जामीन (not जमानत), सुनावणी, कोठडी, प्रलंबित, रोजी, तारीख, आरोपीविरुद्ध, सहआरोपी. Month
names in `MONTHS_MR` are all correct. Grammar after substitution is correct in every sampled row (the
relation words in `_RELATIONS` agree with `{poss}`: माझे वडील, माझा भाऊ, माझी आई, माझी पत्नी).

It is not yet safe to freeze, for these reasons:

1. The `first = True` wording "हा पहिला गुन्हा आहे" / "पहिला गुन्हा: होय" states a different fact from "no
   earlier conviction". It contradicts the pending-case line when `pending = True` (see issue 3 and 8
   below). In the frozen file this can already happen.
2. Several labels leave a fact ambiguous: "कोठडी सुरू" (arrest date versus remand), "नाव" (accused or
   informant), "पकडले" (caught, not arrested), "तक्रार" (complaint, not FIR).
3. The FIR title has a spelling slip (प्रथम खबर अहवाल, should be प्रथम खबरी अहवाल).
4. Several distractor sentences do not say whose case they describe, and one uses a gendered pronoun
   for a name that may be female.

After the fixes below, a native-speaker pass is still recommended (the file header already says so).

## Issues

Format: id / current string / problem / proposed replacement (same placeholders). Severity H, M, L.

| # | Where | Current string | Problem | Proposed string |
|---|-------|----------------|---------|-----------------|
| 1 | T-mr-fir-1 `id` (M) | `प्रथम खबर अहवाल उतारा: आरोपी {name}, वडील {father}, रा. {district}.` | FIR is "प्रथम खबरी अहवाल" in Maharashtra (the word "खबरी" is missing its ी). The acronym is also never expanded. `रा.` normally precedes a village or town, the slot is a district. | `प्रथम खबरी अहवाल (एफआयआर) उतारा: आरोपी {name}, वडील {father}, रा. जि. {district}.` |
| 2 | T-mr-fir-1 `fir` (L) | `गुन्हा नोंद दिनांक {fir}.` | Correct but does not say this is the FIR date, and a model may read it as the crime date or the arrest date. | `एफआयआर (गुन्हा नोंद) दिनांक {fir}.` |
| 3 | T-mr-fir-1 `first` True (H) | `यापूर्वी कोणतीही शिक्षा झालेली नाही; हा पहिला गुन्हा आहे.` | The fact is "no earlier conviction". "हा पहिला गुन्हा आहे" says this is the first offence ever, which contradicts the `pending` True line "आणखी एक खटला प्रलंबित आहे" in the same note. The two facts are independent in the record. | `आरोपीला यापूर्वी कोणत्याही गुन्ह्यात शिक्षा झालेली नाही.` |
| 4 | T-mr-fir-1 `first` False (L) | `यापूर्वी शिक्षा झालेली आहे.` | Subject missing, "झालेली आहे" is stiff, and "शिक्षा" alone could be read as this case's sentence. | `आरोपीला यापूर्वी एखाद्या गुन्ह्यात शिक्षा झाली आहे.` |
| 5 | T-mr-fir-1 `pending` False (M) | `इतर कोणताही खटला प्रलंबित नाही.` | No subject, so it can be read as "no other trial pending in the court". | `आरोपीविरुद्ध इतर कोणताही खटला प्रलंबित नाही.` |
| 6 | T-mr-note-1 `id` (M) | `प्रकरण टिपण\nनाव: {name}\nवडिलांचे नाव: {father}\nजिल्हा: {district}` | "नाव" could be the informant or the lawyer. "जिल्हा" could be the police or court district. | `प्रकरण टिपण\nआरोपीचे नाव: {name}\nआरोपीच्या वडिलांचे नाव: {father}\nराहण्याचा जिल्हा: {district}` |
| 7 | T-mr-note-1 `custody` (H) | `कोठडी सुरू: {custody}` | The fact is the arrest date. "कोठडी सुरू" can be read as the start of police or judicial custody, and it clashes with the remand distractor ("कोठडीची मुदत वाढवण्यात आली"). | `अटक दिनांक: {custody}` |
| 8 | T-mr-note-1 `first` True (H) | `पहिला गुन्हा: होय` | Same problem as 3: "first offence: yes" is not "no earlier conviction", and it contradicts `pending` "होय". | `पूर्वी शिक्षा झाली आहे का: नाही` |
| 9 | T-mr-note-1 `first` False (H) | `पहिला गुन्हा: नाही (पूर्वी शिक्षा)` | The parenthesis "(पूर्वी शिक्षा)" is cryptic, and "नाही" for "first offence" is a double negative to a reader. | `पूर्वी शिक्षा झाली आहे का: होय` |
| 10 | T-mr-family-1 `id` (L) | `{poss} {rel} {name} ({district} जिल्हा) यांची माहिती हवी आहे.` | Grammatical, but "यांची माहिती" is terse and the brackets do not say the district is where the family lives. | `{poss} {rel} {name} ({district} जिल्हा) यांच्या प्रकरणाची माहिती हवी आहे.` |
| 11 | T-mr-family-1 `custody` (H) | `पोलिसांनी त्यांना {custody} रोजी पकडले.` | "पकडले" means caught or picked up, not formally arrested. The fact is an arrest date. | `पोलिसांनी त्यांना {custody} रोजी अटक केली.` |
| 12 | T-mr-family-1 `offences` (M) | `त्यांच्यावर {code} चे कलम {sections} लावले आहे.` | With two or more sections ("कलम 97 आणि 106(1) लावले आहे") the verb does not agree (the plural would be "लावली आहेत"). | `{code} च्या कलम {sections} अन्वये त्यांच्यावर गुन्हा दाखल आहे.` |
| 13 | T-mr-family-1 `fir` (H) | `तक्रार {fir} रोजी नोंदवली.` | "तक्रार" is the complaint, not the FIR. The fact is the FIR date. | `पोलिसांनी {fir} रोजी एफआयआर नोंदवला.` |
| 14 | T-mr-family-1 `first` False (M) | `त्यांना यापूर्वी एकदा शिक्षा झाली आहे.` | "एकदा" (once) invents a count that the record does not hold. | `त्यांना यापूर्वी शिक्षा झाली आहे.` |
| 15 | T-mr-family-1 `pending` False (M) | `त्यांच्यावर दुसरा कोणताही खटला नाही.` | "खटला नाही" can mean "never had one" instead of "none pending". | `त्यांच्यावर दुसरा कोणताही खटला प्रलंबित नाही.` |
| 16 | T-mr-family-1 `ref` (L) | `आजची तारीख {ref}.` | Verb dropped, which is odd at the end of a spoken-style family note. | `आजची तारीख {ref} आहे.` |
| 17 | DIST mr `next_hearing` v2 (L) | `न्यायालयाने पुढची तारीख {date} दिली आहे.` | Understandable, but "पुढची तारीख {date} दिली" is vague about what the date is for. | `न्यायालयाने पुढील सुनावणीसाठी {date} ही तारीख दिली आहे.` |
| 18 | DIST mr `bail_rejected` v1 (L) | `जामीन अर्ज {date} रोजी फेटाळला गेला.` | "फेटाळला गेला" is a passive calque of English. | `जामीन अर्ज {date} रोजी फेटाळण्यात आला.` |
| 19 | DIST mr `bail_rejected` v2 (L) | `{date} रोजी न्यायालयाने जामीन नाकारला.` | Fine in speech. In a court note the usual term is "नामंजूर केला". | `{date} रोजी न्यायालयाने जामीन नामंजूर केला.` |
| 20 | DIST mr `remand_extended` v2 (L) | `कोठडी {date} रोजी पुन्हा वाढवली गेली.` | Passive calque, and "पुन्हा" (again) adds a fact the English does not state. | `कोठडीची मुदत {date} रोजी वाढवण्यात आली.` |
| 21 | DIST mr `co_accused` v2 (M) | `आणखी एक आरोपी {name} याच्यावर {code} चे कलम {sections} नोंदवले आहे.` | "याच्यावर" assumes a male name. "आणखी एक आरोपी" can be read as "one more charge on the same accused". | `या प्रकरणातील सहआरोपी {name} यांच्यावर {code} चे कलम {sections} नोंदवले आहे.` |
| 22 | DIST mr `old_case_acquitted` v1 (M) | `{year} मधील एक जुना खटला ({code} चे कलम {sections}) निर्दोष मुक्ततेने संपला.` | Does not say whose old case it is. A reader may attach the sections to the main accused's current charge. | `या व्यक्तीवरील {year} मधील एक जुना खटला ({code} चे कलम {sections}) निर्दोष मुक्ततेने संपला.` |
| 23 | DIST mr `old_case_acquitted` v2 (M) | `{year} मध्ये संपलेला एक जुना खटला ({code} चे कलम {sections}) ज्यात व्यक्तीची निर्दोष सुटका झाली.` | A sentence fragment (no main verb), and the subject is vague. | `{year} मध्ये संपलेल्या एका जुन्या खटल्यात ({code} चे कलम {sections}) या व्यक्तीची निर्दोष मुक्तता झाली.` |
| 24 | DIST mr `old_case_discharged` v1 (M) | `{year} मधील एक जुना खटला ({code} चे कलम {sections}) आरोपमुक्तीने बंद झाला.` | Same missing subject as 22. | `या व्यक्तीवरील {year} मधील एक जुना खटला ({code} चे कलम {sections}) आरोपमुक्तीने बंद झाला.` |
| 25 | DIST mr `old_case_discharged` v2 (M) | `{year} मध्ये बंद झालेला एक जुना खटला ({code} चे कलम {sections}) ज्यात व्यक्ती आरोपमुक्त झाली.` | Fragment, as in 23. | `{year} मध्ये बंद झालेल्या एका जुन्या खटल्यात ({code} चे कलम {sections}) या व्यक्तीची आरोपमुक्तता झाली.` |

Note on 22 to 25: in a note whose subject is "आरोपी", "या व्यक्तीवरील" is deliberately neutral so it
works for male and female names. Acquittal ("निर्दोष मुक्तता") and discharge ("आरोपमुक्ती") are the
correct and distinct Marathi terms, so the two keys stay distinguishable.

## Date and number formats in noise.py

- `MONTHS_MR` (जानेवारी, फेब्रुवारी, मार्च, एप्रिल, मे, जून, जुलै, ऑगस्ट, सप्टेंबर, ऑक्टोबर, नोव्हेंबर,
  डिसेंबर) is correct and uses real Marathi spellings (जुलै, नोव्हेंबर, not the Hindi जुलाई, नवंबर).
- Variants produced: dd-mm-yyyy, dd/mm/yyyy, dd.mm.yyyy, d/m/yy, d-m-yyyy (Latin digits),
  `23 मे 2026`, `२३/०५/२०२६`, `२३ मे २०२६`. All are day first and plausible for Maharashtra notes.
  Every date in the sampled rows is read unambiguously as dd/mm because of the "रोजी" or "दिनांक"
  context, so no change is required.
- Optional (L) additions for realism: Devanagari digits with hyphen or dot (`२३-०५-२०२६`,
  `२३.०५.२०२६`), and a "दि." prefix. If added, `date_variants` must list them so the verifier can find
  the date again.
- Two-digit years (`28/9/24`) are ambiguous only to a human, since the benchmark dates are 2021 to 2027.
  Keep them, but they are the first thing to check if a Marathi row is ever mis-scored.
- Section numbers always use Latin digits, even inside Devanagari text ("कलम 106(1)"). That is realistic
  for typed police documents and keeps the verifier simple.

## Other observations (no change proposed)

- `_SON_OF` for `mr` (मुलगा / मुलगी) is defined but no Marathi template uses `{son_of}`. Harmless.
- Names in the frozen rows are Hindi-belt spellings (पांडेय, प्रजापति, अंसारी, मंसूरी). Marathi would
  write पांडे, प्रजापती, अन्सारी, मन्सुरी. This does not matter for the task but may look odd to a
  native reader.
- Plural of "कलम" after two or more sections ("कलम 97 आणि 106(1)") is common in real Marathi police
  writing ("कलम 302, 34 अन्वये"), so the fir-1 and note-1 forms are acceptable. A strict reader would
  prefer "कलमे" or "कलमांन्वये", but the `{sec_word}` slot is English only, so this cannot be switched
  without adding a Marathi slot.
- `max_clause` for `mr` (outside the requested scope, in render_core.py): "कमाल शिक्षा", "वर्षे",
  "जन्मठेप किंवा फाशी" are correct. "1 वर्षे" should be "1 वर्ष" for a value of 1.
- IPC / BNS are written in Latin letters ("BNS चे कलम"). Marathi forms are भा.दं.वि. (भारतीय दंड संहिता)
  and भारतीय न्याय संहिता. The mixed form is realistic and `{code}` must stay Latin for the verifier.

## Strings that are fine

Template T-mr-fir-1:
- `आरोपीला {custody} रोजी अटक करण्यात आली.`
- `{code_name} ({code}) च्या कलम {sections} अन्वये गुन्हा दाखल आहे.` (see plural note above)
- `आरोपीविरुद्ध आणखी एक खटला प्रलंबित आहे.`
- `आजची तारीख {ref} आहे.`

Template T-mr-note-1:
- `कलम: {sections} ({code})`
- `एफआयआर दिनांक: {fir}`
- `इतर खटले प्रलंबित: होय`
- `इतर खटले प्रलंबित: नाही`
- `टिपणाची तारीख: {ref}`

Template T-mr-family-1:
- `त्यांना यापूर्वी कधीही शिक्षा झालेली नाही.`
- `त्यांच्यावर आणखी एक खटला सुरू आहे.`

Distractors:
- `पुढील सुनावणी {date} रोजी ठेवली आहे.`
- `{date} रोजी कोठडीची मुदत वाढवण्यात आली.`
- `आरोपपत्र {date} रोजी दाखल झाले.` (the Maharashtra form "दोषारोपपत्र" is equally valid)
- `{date} रोजी पोलिसांनी आरोपपत्र सादर केले.`
- `सहआरोपी {name} यांच्यावर {code} चे कलम {sections} लावले आहे.`

That is 16 strings fine, 25 with proposed changes, 41 reviewed.

## Rendered rows checked

Rows read: 1, 13, 28, 38, 55, 63, 82, 88, 109, 113, 136, 138, 163, 188, 190. Observations:

- Agreement between {poss} and {rel} is correct in all family rows (माझे पती, माझा भाऊ, माझे वडील,
  माझी मुलगी).
- Rows 163 and 13 show the old-case sentence with no subject (issues 22 and 24).
- Row 163 shows the co-accused line sitting between "जिल्हा" and "कलम", which makes the section list
  easy to misattribute (issue 21; the "सहआरोपी" label in variant 1 already helps).
- Row 82 and 163 and 188 show "पहिला गुन्हा: नाही (पूर्वी शिक्षा)" next to "इतर खटले प्रलंबित: होय/नाही"
  (issues 8 and 9).
- No Hindi words (है, नहीं, जमानत, मुकदमा, पेशी) appear in any Marathi row.
