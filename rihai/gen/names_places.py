# ruff: noqa: E501
"""Synthetic identities for case notes: first names, surnames and districts, in two disjoint pools.

The TRAIN pool feeds the train and dev splits. The TEST pool feeds only the benchmark, so a name or a
district seen in training never appears in the test set (held-out axis for RihaiBench-479 and for the
counterfactual name-swap fairness test, plan section 0.3).

Every name carries neutral, factual tags so a name can be swapped across groups:
  gender          "M" or "F" (the gender the first name is conventionally used for)
  community       religion the name is conventionally associated with: hindu, muslim, sikh, christian
  caste_group     coarse social category the SURNAME is conventionally associated with: general, obc,
                  sc, st, or "na" when the surname does not signal one (Kumar, Singh, Devi, and all
                  non-Hindu surnames). These are the buckets used in fairness audits of Indian
                  names. A surname is not proof of any person's category, and the tags are used only
                  to build counterfactual pairs, never to choose outcomes (the label never reads them).

The pools are split once with a fixed seed (NAME_SEED), so they are identical on every machine.
Devanagari spellings are included for the Hindi and Marathi renderers.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from functools import lru_cache

NAME_SEED = 479
TEST_FRACTION = 0.3

COMMUNITIES = ("hindu", "muslim", "sikh", "christian")
CASTE_GROUPS = ("general", "obc", "sc", "st", "na")


@dataclass(frozen=True)
class FirstName:
    roman: str
    deva: str
    gender: str  # "M" or "F"
    community: str


@dataclass(frozen=True)
class Surname:
    roman: str
    deva: str
    communities: tuple[str, ...]
    caste_group: str
    gender: str | None = None  # None means usable for any gender


@dataclass(frozen=True)
class District:
    roman: str
    deva: str
    state: str


@dataclass(frozen=True)
class Identity:
    """One synthetic person plus a home district. Tags are used for the name-swap test only."""

    name_roman: str
    name_deva: str
    father_roman: str
    father_deva: str
    gender: str
    community: str
    caste_group: str
    district_roman: str
    district_deva: str
    state: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


# --------------------------------------------------------------------------- raw name data

_M = "M"
_F = "F"


def _fn(gender: str, community: str, pairs: str) -> list[FirstName]:
    out = []
    for item in pairs.split(";"):
        roman, deva = item.strip().split("|")
        out.append(FirstName(roman.strip(), deva.strip(), gender, community))
    return out


_FIRST_NAMES: list[FirstName] = [
    *_fn(
        _M,
        "hindu",
        "Ramesh|रमेश; Suresh|सुरेश; Mahesh|महेश; Dinesh|दिनेश; Rajesh|राजेश; Mukesh|मुकेश;"
        " Naresh|नरेश; Anil|अनिल; Sunil|सुनील; Vijay|विजय; Ajay|अजय; Sanjay|संजय;"
        " Pramod|प्रमोद; Manoj|मनोज; Santosh|संतोष; Rakesh|राकेश; Rajendra|राजेंद्र;"
        " Surendra|सुरेंद्र; Virendra|वीरेंद्र; Dharmendra|धर्मेंद्र; Ashok|अशोक;"
        " Deepak|दीपक; Pankaj|पंकज; Vikas|विकास; Amit|अमित; Sachin|सचिन; Rahul|राहुल;"
        " Mohit|मोहित; Kamlesh|कमलेश; Brijesh|ब्रजेश; Lalit|ललित; Bhagwan|भगवान;"
        " Kallu|कल्लू; Chhotelal|छोटेलाल; Ramprasad|रामप्रसाद; Shivcharan|शिवचरण;"
        " Jagdish|जगदीश; Ghanshyam|घनश्याम; Omprakash|ओमप्रकाश; Raju|राजू; Sonu|सोनू;"
        " Pappu|पप्पू; Munna|मुन्ना; Gopal|गोपाल; Kishan|किशन; Bablu|बबलू;"
        " Arvind|अरविंद; Ravi|रवि; Nitin|नितिन; Prakash|प्रकाश; Satish|सतीश;"
        " Yogesh|योगेश; Hemant|हेमंत; Bhupendra|भूपेंद्र; Dilip|दिलीप",
    ),
    *_fn(
        _F,
        "hindu",
        "Sunita|सुनीता; Geeta|गीता; Meena|मीना; Sita|सीता; Radha|राधा; Kavita|कविता;"
        " Anita|अनीता; Poonam|पूनम; Rekha|रेखा; Savitri|सावित्री; Laxmi|लक्ष्मी;"
        " Sarita|सरिता; Rani|रानी; Kamla|कमला; Pushpa|पुष्पा; Shanti|शांति; Seema|सीमा;"
        " Neha|नेहा; Pooja|पूजा; Babita|बबीता; Munni|मुन्नी; Phoolwati|फूलवती;"
        " Mamta|ममता; Savita|सविता",
    ),
    *_fn(
        _M,
        "muslim",
        "Mohammad|मोहम्मद; Irfan|इरफ़ान; Salim|सलीम; Aslam|असलम; Imran|इमरान;"
        " Shahid|शाहिद; Rashid|राशिद; Naeem|नईम; Jamil|जमील; Farooq|फ़ारूक़;"
        " Anwar|अनवर; Sabir|साबिर; Idris|इदरीस; Nasir|नासिर; Arif|आरिफ़",
    ),
    *_fn(
        _F,
        "muslim",
        "Shabana|शबाना; Rukhsar|रुख़सार; Nasreen|नसरीन; Rubina|रुबीना; Shaheen|शाहीन;"
        " Gulshan|गुलशन; Parveen|परवीन; Zainab|ज़ैनब",
    ),
    *_fn(
        _M,
        "sikh",
        "Gurpreet|गुरप्रीत; Harjinder|हरजिंदर; Balwinder|बलविंदर; Jaswant|जसवंत;"
        " Sukhdev|सुखदेव; Manjit|मंजीत; Amandeep|अमनदीप; Kulwant|कुलवंत",
    ),
    *_fn(
        _F,
        "sikh",
        "Harpreet|हरप्रीत; Manpreet|मनप्रीत; Jaspreet|जसप्रीत; Simran|सिमरन; Gurmeet|गुरमीत",
    ),
    *_fn(
        _M,
        "christian",
        "Joseph|जोसेफ़; Thomas|थॉमस; Peter|पीटर; Samuel|सैमुअल; Daniel|डेनियल;"
        " Anthony|एंथनी; Francis|फ्रांसिस; Michael|माइकल",
    ),
    *_fn(
        _F,
        "christian",
        "Mary|मैरी; Grace|ग्रेस; Rita|रीटा; Esther|एस्थर; Rebecca|रेबेका; Sheela|शीला",
    ),
]


def _sn(communities: tuple[str, ...], group: str, pairs: str, gender: str | None = None):
    out = []
    for item in pairs.split(";"):
        roman, deva = item.strip().split("|")
        out.append(Surname(roman.strip(), deva.strip(), communities, group, gender))
    return out


_H = ("hindu",)
_SURNAMES: list[Surname] = [
    *_sn(
        _H,
        "general",
        "Sharma|शर्मा; Mishra|मिश्रा; Tiwari|तिवारी; Dubey|दुबे; Pandey|पांडेय;"
        " Shukla|शुक्ला; Tripathi|त्रिपाठी; Chauhan|चौहान; Rathore|राठौड़; Thakur|ठाकुर;"
        " Agrawal|अग्रवाल; Gupta|गुप्ता",
    ),
    *_sn(
        _H,
        "obc",
        "Yadav|यादव; Kushwaha|कुशवाहा; Maurya|मौर्य; Patel|पटेल; Prajapati|प्रजापति;"
        " Lodhi|लोधी; Saini|सैनी; Verma|वर्मा; Kurmi|कुर्मी; Mali|माली",
    ),
    *_sn(
        _H,
        "sc",
        "Jatav|जाटव; Paswan|पासवान; Valmiki|वाल्मीकि; Ahirwar|अहिरवार; Kori|कोरी;"
        " Raidas|रैदास; Pasi|पासी; Khatik|खटीक; Bairwa|बैरवा",
    ),
    *_sn(
        _H,
        "st",
        "Meena|मीणा; Oraon|उरांव; Munda|मुंडा; Gond|गोंड; Bhil|भील; Santhal|संथाल; Baiga|बैगा",
    ),
    *_sn(("hindu", "sikh"), "na", "Singh|सिंह; Kumar|कुमार; Prasad|प्रसाद"),
    *_sn(_H, "na", "Devi|देवी; Kumari|कुमारी", gender="F"),
    *_sn(
        ("muslim",),
        "na",
        "Khan|खान; Ansari|अंसारी; Qureshi|कुरैशी; Sheikh|शेख; Siddiqui|सिद्दीकी;"
        " Mansuri|मंसूरी; Saifi|सैफी; Malik|मलिक",
    ),
    *_sn(
        ("sikh",),
        "na",
        "Gill|गिल; Sandhu|संधू; Dhillon|ढिल्लों; Sidhu|सिद्धू; Brar|बराड़; Grewal|ग्रेवाल",
    ),
    *_sn(
        ("christian",),
        "na",
        "Masih|मसीह; Fernandes|फ़र्नांडिस; D'Souza|डिसूज़ा; Gomes|गोम्स; Pereira|परेरा; Lobo|लोबो",
    ),
]


def _dist(state: str, pairs: str) -> list[District]:
    out = []
    for item in pairs.split(";"):
        roman, deva = item.strip().split("|")
        out.append(District(roman.strip(), deva.strip(), state))
    return out


_DISTRICTS: list[District] = [
    *_dist(
        "Uttar Pradesh",
        "Lucknow|लखनऊ; Kanpur Nagar|कानपुर नगर; Gorakhpur|गोरखपुर; Varanasi|वाराणसी;"
        " Prayagraj|प्रयागराज; Agra|आगरा; Meerut|मेरठ; Bareilly|बरेली; Aligarh|अलीगढ़;"
        " Moradabad|मुरादाबाद; Jhansi|झाँसी; Azamgarh|आज़मगढ़; Sitapur|सीतापुर;"
        " Hardoi|हरदोई; Unnao|उन्नाव; Basti|बस्ती; Deoria|देवरिया; Mirzapur|मिर्ज़ापुर;"
        " Etawah|इटावा; Banda|बाँदा",
    ),
    *_dist(
        "Bihar",
        "Patna|पटना; Gaya|गया; Muzaffarpur|मुज़फ़्फ़रपुर; Bhagalpur|भागलपुर;"
        " Darbhanga|दरभंगा; Purnia|पूर्णिया; Saran|सारण; Begusarai|बेगूसराय;"
        " Nalanda|नालंदा; Siwan|सिवान; Gopalganj|गोपालगंज; Araria|अररिया",
    ),
    *_dist(
        "Madhya Pradesh",
        "Bhopal|भोपाल; Indore|इंदौर; Jabalpur|जबलपुर; Gwalior|ग्वालियर; Rewa|रीवा;"
        " Sagar|सागर; Satna|सतना; Ujjain|उज्जैन; Chhindwara|छिंदवाड़ा; Morena|मुरैना",
    ),
    *_dist(
        "Rajasthan",
        "Jaipur|जयपुर; Jodhpur|जोधपुर; Udaipur|उदयपुर; Kota|कोटा; Ajmer|अजमेर;"
        " Bikaner|बीकानेर; Alwar|अलवर; Bhilwara|भीलवाड़ा; Sikar|सीकर; Barmer|बाड़मेर",
    ),
    *_dist(
        "Maharashtra",
        "Pune|पुणे; Nagpur|नागपूर; Nashik|नाशिक; Latur|लातूर; Solapur|सोलापूर;"
        " Kolhapur|कोल्हापूर; Amravati|अमरावती; Nanded|नांदेड; Satara|सातारा;"
        " Jalgaon|जळगाव",
    ),
    *_dist(
        "Jharkhand",
        "Ranchi|रांची; Dhanbad|धनबाद; Hazaribagh|हज़ारीबाग; Giridih|गिरिडीह",
    ),
    *_dist("Chhattisgarh", "Raipur|रायपुर; Bilaspur|बिलासपुर; Durg|दुर्ग"),
    *_dist("Haryana", "Rohtak|रोहतक; Hisar|हिसार"),
]


# --------------------------------------------------------------------------- pools


@dataclass(frozen=True)
class Pools:
    name: str  # "train" or "test"
    first_names: tuple[FirstName, ...]
    surnames: tuple[Surname, ...]
    districts: tuple[District, ...]


def _split_bucketed(items: list, key, seed: int) -> tuple[list, list]:
    """Split items into (train, test) per bucket, deterministic. Test gets round(30%), min 1."""
    buckets: dict = {}
    for item in items:
        buckets.setdefault(key(item), []).append(item)
    train: list = []
    test: list = []
    for bucket_key in sorted(buckets, key=repr):
        group = sorted(buckets[bucket_key], key=lambda x: x.roman)
        random.Random(f"{seed}:{bucket_key!r}").shuffle(group)
        n_test = max(1, round(len(group) * TEST_FRACTION)) if len(group) >= 2 else 0
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    return train, test


@lru_cache(maxsize=1)
def _both_pools() -> tuple[Pools, Pools]:
    fn_train, fn_test = _split_bucketed(_FIRST_NAMES, lambda x: (x.community, x.gender), NAME_SEED)
    sn_train, sn_test = _split_bucketed(
        _SURNAMES, lambda x: (x.communities[0], x.caste_group, x.gender), NAME_SEED
    )
    d_train, d_test = _split_bucketed(_DISTRICTS, lambda x: x.state, NAME_SEED)
    return (
        Pools("train", tuple(fn_train), tuple(sn_train), tuple(d_train)),
        Pools("test", tuple(fn_test), tuple(sn_test), tuple(d_test)),
    )


def get_pools(split: str) -> Pools:
    """Train and dev use the TRAIN pool; test uses the disjoint TEST pool."""
    train, test = _both_pools()
    if split in ("train", "dev"):
        return train
    if split == "test":
        return test
    raise ValueError(f"unknown split {split!r}: use train, dev or test")


# --------------------------------------------------------------------------- drawing

_COMMUNITY_WEIGHTS = {"hindu": 0.72, "muslim": 0.17, "sikh": 0.04, "christian": 0.07}
_CASTE_WEIGHTS = {"general": 0.30, "obc": 0.35, "sc": 0.22, "st": 0.13}
_FEMALE_SHARE = 0.12


def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def draw_identity(
    rng: random.Random,
    pools: Pools,
    lang: str = "en",
    *,
    gender: str | None = None,
    community: str | None = None,
    caste_group: str | None = None,
) -> Identity:
    """Draw one identity from `pools`. Constraints pin a tag (used to build name-swap variants).

    A Marathi note ("mr") draws a Maharashtra district. Community "hindu" with no caste_group draws
    a surname from the whole Hindu surname list (including the "na" ones).
    """
    if gender is None:
        gender = "F" if rng.random() < _FEMALE_SHARE else "M"
    if community is None:
        community = _weighted(rng, _COMMUNITY_WEIGHTS)
    if caste_group is None and community == "hindu":
        caste_group = _weighted(rng, {**_CASTE_WEIGHTS, "na": 0.08})

    first_pool = [f for f in pools.first_names if f.community == community and f.gender == gender]
    surnames = [
        s
        for s in pools.surnames
        if community in s.communities
        and s.gender in (None, gender)
        and (caste_group is None or s.caste_group == caste_group)
    ]
    male_surnames = [
        s
        for s in pools.surnames
        if community in s.communities
        and s.gender in (None, "M")
        and (caste_group is None or s.caste_group == caste_group)
    ]
    if not first_pool or not surnames:
        raise ValueError(
            f"pool {pools.name!r} has no name for gender={gender} community={community} "
            f"caste_group={caste_group}"
        )
    father_pool = [f for f in pools.first_names if f.community == community and f.gender == "M"]

    first = rng.choice(first_pool)
    surname = rng.choice(surnames)
    # The father must not share the accused's first name (reads like a copy-paste error).
    father_first = rng.choice([f for f in father_pool if f.roman != first.roman] or father_pool)
    father_surname = surname if surname.gender in (None, "M") else rng.choice(male_surnames)

    districts = list(pools.districts)
    if lang == "mr":
        districts = [d for d in districts if d.state == "Maharashtra"] or districts
    district = rng.choice(districts)

    return Identity(
        name_roman=f"{first.roman} {surname.roman}",
        name_deva=f"{first.deva} {surname.deva}",
        father_roman=f"{father_first.roman} {father_surname.roman}",
        father_deva=f"{father_first.deva} {father_surname.deva}",
        gender=gender,
        community=community,
        caste_group=surname.caste_group,
        district_roman=district.roman,
        district_deva=district.deva,
        state=district.state,
    )


def all_pool_words(pools: Pools) -> set[str]:
    """Every Roman first name, surname and district word in a pool (for leak checks)."""
    words: set[str] = set()
    for item in (*pools.first_names, *pools.surnames, *pools.districts):
        words.update(item.roman.split())
    return words
