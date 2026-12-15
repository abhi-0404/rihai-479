# Error analysis of the final model

Per-note view over the three training runs of the final model. A note is wrong when the rule engine, given the facts the model read, reaches the wrong bail status (the right decision metric). The root cause of a mistake is the first of these that applies: the output could not be used, read a wrong or missing offence section, took the wrong date as the start of custody, read the wrong date for today (the date of the note), did not find the custody start date, got the first-time-offender answer wrong, got the other-pending-cases answer wrong, gave a decision although facts were missing, another mistake; "said not enough information" is counted last because it usually follows from a fact the model could not find.

## messy3

114 notes. Wrong in all three runs: **17** (14.9%).

| Runs in which the note is wrong | Notes |
|---|---|
| 0 | 86 |
| 1 | 9 |
| 2 | 2 |
| 3 | 17 |

Mistakes by root cause (a wrong decision in one run counts once):

| What went wrong | Wrong decisions (3 runs) | Share | Notes wrong in all 3 runs | Times present (any cause) |
|---|---|---|---|---|
| read a wrong or missing offence section | 3 | 5% | 1 | 3 |
| took the wrong date as the start of custody | 11 | 17% | 2 | 11 |
| read the wrong date for today (the date of the note) | 3 | 5% | 1 | 5 |
| did not find the custody start date | 22 | 34% | 6 | 22 |
| got the first-time-offender answer wrong | 10 | 16% | 3 | 14 |
| got the other-pending-cases answer wrong | 15 | 23% | 4 | 25 |

"Times present" counts every mistake a wrong decision contains, so it adds up to more than the number of wrong decisions.

### Examples from messy3 (wrong in all three runs)

- **messy3-0028** (hi): did not find the custody start date.
  - Correct decision: ELIGIBLE_NOW. Model decisions in runs 1, 2, 3: INSUFFICIENT_INFO, INSUFFICIENT_INFO, INSUFFICIENT_INFO.
  - Correct facts: sections BNS 134, BNS 308(2); custody start 2024-09-16; today's date 2027-01-16; first offender True; other pending cases False.
  - Run 1 read: sections BNS 134, BNS 308(2); custody start None; today's date 2027-01-16; first offender True; other pending cases False.
  - Note starts: "क्र. 41 SANTOSH ORAON s/o जगदीश उरांव Moradabad u/s BNS 134 और BNS 308(3) ... सुधार: 308(3) गलत लिखा गया था, chargesheet की कॉपी में BNS 308(2) है। FIR 31 अगस्त 2024 ; DOA 16.09.2024 ; chargesheet 10/05/2025 को दाखिल हुआ। 04-06..."
- **messy3-0016** (hi-Latn): got the other-pending-cases answer wrong.
  - Correct decision: ELIGIBLE_ON_DATE. Model decisions in runs 1, 2, 3: INSUFFICIENT_INFO, INSUFFICIENT_INFO, INSUFFICIENT_INFO.
  - Correct facts: sections BNS 197(1); custody start 2026-03-20; today's date 2027-02-24; first offender True; other pending cases False.
  - Run 1 read: sections BNS 197(1); custody start 2026-03-20; today's date 2027-02-24; first offender True; other pending cases None.
  - Note starts: "24.02.27 | Bhagwan Pandey s/o Sanjay Pandey | Prayagraj | Naini jail visit PS Khuldabad, FIR dt 14/3/26, u/s BNS 197(1). Bhagwan ko 20 March 2026 ko uthaya, agle din 21.03.26 ACJM ke saamne production, JC. Sessions mein bail ap..."
- **messy3-0001** (mr): got the first-time-offender answer wrong.
  - Correct decision: ELIGIBLE_ON_DATE. Model decisions in runs 1, 2, 3: INSUFFICIENT_INFO, INSUFFICIENT_INFO, INSUFFICIENT_INFO.
  - Correct facts: sections BNS 75(2), BNS 115(2); custody start 2026-08-18; today's date 2027-02-24; first offender True; other pending cases False.
  - Run 1 read: sections BNS 75(2), BNS 115(2); custody start 2026-08-18; today's date 2027-02-24; first offender None; other pending cases False.
  - Note starts: "इंटेक फॉर्म - कोल्हापूर केंद्र (भरायला वेळ कमी होता) नाव - ब्रजेश मिश्रा, वडील रमेश मिश्रा राहतो - शिवाजी पेठ जवळ, भाड्याच्या खोलीत. फोन बायकोचा (भाऊ पण करतो) धंदा - पाणीपुरीची गाडी, आता बंद पडली रेशन कार्ड - पिवळं आहे बहुतेक,..."
- **messy3-0035** (hi-Latn): took the wrong date as the start of custody.
  - Correct decision: ELIGIBLE_NOW. Model decisions in runs 1, 2, 3: ELIGIBLE_ON_DATE, ELIGIBLE_ON_DATE, no usable decision.
  - Correct facts: sections BNS 304(2); custody start 2025-12-13; today's date 2026-12-14; first offender True; other pending cases False.
  - Run 1 read: sections BNS 304(2); custody start 2026-01-10; today's date 2026-12-14; first offender True; other pending cases False.
  - Note starts: "14.12.26 diary - Bhagwan Khatik s/o Anil Khatik, Varanasi, Dist jail u/s BNS 304(2), PS Lanka. FIR 3.12.2025. Family ne bataya FIR ke 8 din baad uthaya, lekin arrest memo ki copy dekhi to FIR ke 10 din baad ka hai. Tab se JC me..."
- **messy3-0036** (hi): read a wrong or missing offence section.
  - Correct decision: EXCLUDED_LIFE_OR_DEATH. Model decisions in runs 1, 2, 3: EXCLUDED_MULTIPLE_CASES, EXCLUDED_MULTIPLE_CASES, EXCLUDED_MULTIPLE_CASES.
  - Correct facts: sections BNS 331(8); custody start None; today's date 2027-02-26; first offender False; other pending cases True.
  - Run 1 read: sections BNS 331(6); custody start None; today's date 2027-02-26; first offender False; other pending cases True.
  - Note starts: "UTP list / Kolhapur dist. / क्र. 17 प्रमोद मिश्रा, पिता भगवान मिश्रा. धारा BNS 331(6) ... सुधार 331(8) है, chargesheet की कापी से देखा, पहले गलत टाईप हो गया था. FIR 29.08.2025 ; chargesheet 07/11/2025 को दाखील हुआ. नईम मंसूरी भ..."

## messy2

240 notes. Wrong in all three runs: **11** (4.6%).

| Runs in which the note is wrong | Notes |
|---|---|
| 0 | 221 |
| 1 | 5 |
| 2 | 3 |
| 3 | 11 |

Mistakes by root cause (a wrong decision in one run counts once):

| What went wrong | Wrong decisions (3 runs) | Share | Notes wrong in all 3 runs | Times present (any cause) |
|---|---|---|---|---|
| took the wrong date as the start of custody | 11 | 25% | 3 | 11 |
| read the wrong date for today (the date of the note) | 6 | 14% | 2 | 6 |
| did not find the custody start date | 17 | 39% | 3 | 17 |
| got the first-time-offender answer wrong | 1 | 2% | 0 | 1 |
| got the other-pending-cases answer wrong | 9 | 20% | 3 | 9 |

"Times present" counts every mistake a wrong decision contains, so it adds up to more than the number of wrong decisions.

### Examples from messy2 (wrong in all three runs)

- **messy2-0003** (hi): took the wrong date as the start of custody.
  - Correct decision: ELIGIBLE_NOW. Model decisions in runs 1, 2, 3: ELIGIBLE_ON_DATE, ELIGIBLE_ON_DATE, ELIGIBLE_ON_DATE.
  - Correct facts: sections BNS 191(2); custody start 2026-04-06; today's date 2026-12-22; first offender True; other pending cases False.
  - Run 1 read: sections BNS 191(2); custody start 2026-11-19; today's date 2026-12-22; first offender True; other pending cases False.
  - Note starts: "माननीय महोदय, जय हिंद। मैं इसी जेल का एक बंदी हूँ। सचिन सैनी (पिता अजय सैनी, जिला बेगूसराय) पढ़ना लिखना ज्यादा नही जानता इसलिये उसके कहने पर ये अर्जी मैं लिख रहा हूँ। कोई गलती हो तो छमा करें। सचिन पर थाने ने धारा 191(1) बीएनएस..."
- **messy2-0058** (hi): did not find the custody start date.
  - Correct decision: ELIGIBLE_NOW. Model decisions in runs 1, 2, 3: INSUFFICIENT_INFO, INSUFFICIENT_INFO, INSUFFICIENT_INFO.
  - Correct facts: sections BNS 308(3); custody start 2026-02-19; today's date 2027-02-20; first offender False; other pending cases False.
  - Run 1 read: sections BNS 308(3); custody start None; today's date 2027-02-20; first offender False; other pending cases False.
  - Note starts: "DLSA diary 20/02/2027 UTP अजय प्रसाद s/o ओमप्रकाश प्रसाद, पूर्णिया वसूली वाला केस (extortion), u/s 308(3) BNS FIR 19.02.2026, उसी दिन पुलिस ने उठाया, arrest 19 February 2026. पहली production/remand 21/02/2026 को, ये arrest डेट..."
- **messy2-0031** (en): got the other-pending-cases answer wrong.
  - Correct decision: ELIGIBLE_ON_DATE. Model decisions in runs 1, 2, 3: INSUFFICIENT_INFO, INSUFFICIENT_INFO, INSUFFICIENT_INFO.
  - Correct facts: sections IPC 399; custody start 2022-01-09; today's date 2026-11-04; first offender False; other pending cases False.
  - Run 1 read: sections IPC 399; custody start 2022-01-09; today's date 2026-11-04; first offender False; other pending cases None.
  - Note starts: "PLV diary - Aligarh dist jail #1 - 14/09/26 met Ajay Bairwa s/o Pramod Bairwa. looks thin. in jail since 9 Jan 2022 (that is his arrest). case dhara 399 IPC. says his lawyer never comes. wants me to check status. #2 - 04.11.202..."
- **messy2-0181** (hi): read the wrong date for today (the date of the note).
  - Correct decision: ELIGIBLE_ON_DATE. Model decisions in runs 1, 2, 3: ELIGIBLE_NOW, ELIGIBLE_NOW, ELIGIBLE_NOW.
  - Correct facts: sections BNS 127(3); custody start 2025-09-13; today's date 2027-02-25; first offender False; other pending cases False.
  - Run 1 read: sections BNS 127(3); custody start 2025-09-13; today's date 2029-02-25; first offender False; other pending cases False.
  - Note starts: "हाँ तो अम्म रिकॉर्डिंग चालू है ना ठीक है मैं संतोष त्रिपाठी के बारे में बोल रहा हूँ अमरावती वाले उनके पिताजी का नाम सुनील त्रिपाठी है मैं उनका चचेरा भाई हूँ आज की तारीख है पच्चीस फरवरी दो हज़ार सत्ताईस देखिए पहले एक बात बता दूँ..."
