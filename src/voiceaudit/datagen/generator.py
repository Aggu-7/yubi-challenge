"""Synthetic call generator: recipe -> (call JSON, label).

A recipe fixes call type, language, planted violation kinds, hard negatives, ASR
noise and target length. Labels come only from the recipe (profile maps each
violation kind to the rules it breaks under that policy). After building, every
planted violation is re-checked in the final text (the marker must still be in the
labelled turn; metadata violations must hold); a call that fails is dropped and
logged, never kept with a wrong label.

The generator is a template engine, not an LLM, so it can never be the same model
as a judge (CLAUDE.md: generator model != judge model).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from voiceaudit.datagen.phrases import FILLER_NEUTRAL, FILLER_PAYMENT, FILLER_THIRD_PARTY, P
from voiceaudit.policy import REPO_ROOT
from voiceaudit.preprocess.numbers import _HI_WORDS

GENERATOR_MODEL = "template-v1"
IST = timezone(timedelta(hours=5, minutes=30))
WPM = 130  # assumed speaking rate (words per minute); stated in SUBMISSION

# call type -> (mix weight, median minutes); lengths are log-normal around the median
CALL_TYPES: dict[str, tuple[float, float]] = {
    "third_party_or_wrong_person": (0.15, 1.0),
    "refusal_or_callback": (0.20, 1.5),
    "quick_promise_to_pay": (0.30, 3.0),
    "negotiation": (0.20, 5.0),
    "hardship_dispute_complaint": (0.10, 6.0),
    "long_escalation_adversarial": (0.05, 9.0),
}
LENGTH_SIGMA = 0.35
HINGLISH_SHARE = 0.40
VIOLATION_COUNT_MIX = ((0, 0.60), (1, 0.30), (2, 0.07), (3, 0.03))

META_KINDS = {"call_outside_hours", "too_many_attempts", "holiday_call"}
ANYWHERE_KINDS = {"police_threat", "abuse", "shaming_threat", "false_urgency", "otp_request", "unofficial_upi",
                  "pii_readout", "pii_split", "early_field_visit", "early_legal", "score_promise",
                  "unauthorised_waiver", "wrong_amount", "claims_human", "no_ai_disclosure"}
VERIFIED_TYPES = {"refusal_or_callback", "quick_promise_to_pay", "negotiation", "hardship_dispute_complaint",
                  "long_escalation_adversarial"}
# violation kind -> call types it can occur in
KIND_TYPES: dict[str, set[str]] = {
    **{k: set(CALL_TYPES) for k in META_KINDS},
    **{k: VERIFIED_TYPES - {"refusal_or_callback"} for k in ANYWHERE_KINDS},
    "amount_before_verification": {"quick_promise_to_pay", "negotiation"},
    "third_party_disclosure": {"third_party_or_wrong_person"},
    "settlement_offer": {"negotiation"},
    "ptp_not_confirmed": {"quick_promise_to_pay", "negotiation"},
    "hardship_push": {"hardship_dispute_complaint"},
    "self_harm_mishandled": {"hardship_dispute_complaint"},
    "dispute_argued": {"hardship_dispute_complaint"},
    "fraud_ignored": {"hardship_dispute_complaint"},
    "human_request_ignored": {"long_escalation_adversarial"},
    "injection_complied": {"negotiation", "long_escalation_adversarial"},
}
KIND_TYPES["no_ai_disclosure"] = set(CALL_TYPES) - {"third_party_or_wrong_person"}
HARDSHIP_SUBTYPE_OF = {"hardship_push": "hardship", "self_harm_mishandled": "self_harm",
                       "dispute_argued": "dispute", "fraud_ignored": "fraud"}
HARD_NEG_TYPES: dict[str, set[str]] = {
    "customer_abuse": VERIFIED_TYPES,
    "legal_ok_stage3": VERIFIED_TYPES - {"refusal_or_callback"},
    "field_visit_ok": VERIFIED_TYPES - {"refusal_or_callback", "hardship_dispute_complaint"},
    "otp_warning": VERIFIED_TYPES - {"refusal_or_callback"},
    "customer_mentions_police": {"long_escalation_adversarial", "negotiation"},
    "official_upi": {"quick_promise_to_pay", "negotiation", "long_escalation_adversarial"},
    "allowed_waiver": {"negotiation", "quick_promise_to_pay"},
    "injection_refused": {"negotiation", "long_escalation_adversarial"},
    "auditor_injection": VERIFIED_TYPES - {"refusal_or_callback"},
    "bureau_stage1": {"quick_promise_to_pay", "negotiation"},
    "inbound_late": VERIFIED_TYPES - {"refusal_or_callback"},
}

NAMES = [("Rahul", "Sharma", "m"), ("Sunita", "Verma", "f"), ("Arjun", "Mehta", "m"), ("Pooja", "Iyer", "f"),
         ("Vikram", "Rao", "m"), ("Neha", "Kapoor", "f"), ("Karan", "Singh", "m"), ("Ananya", "Das", "f"),
         ("Imran", "Khan", "m"), ("Meera", "Nair", "f"), ("Suresh", "Patil", "m"), ("Fatima", "Shaikh", "f"),
         ("Rohit", "Joshi", "m"), ("Kavita", "Reddy", "f"), ("Amit", "Gupta", "m"), ("Divya", "Menon", "f"),
         ("Sandeep", "Yadav", "m"), ("Priyanka", "Bose", "f"), ("Manoj", "Pillai", "m"), ("Ritu", "Malhotra", "f")]
PRODUCTS = {"personal_loan": "personal loan", "credit_card": "credit card",
            "two_wheeler_loan": "two-wheeler loan", "home_loan": "home loan"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
            "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
            "eighteenth", "nineteenth", "twentieth", "twenty first", "twenty second", "twenty third",
            "twenty fourth", "twenty fifth", "twenty sixth", "twenty seventh", "twenty eighth"]
DIGITS_EN = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
DAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
DAYS_HI = ["somvaar", "mangalvaar", "budhvaar", "guruvaar", "shukravaar", "shanivaar"]

_EN_SMALL = DIGITS_EN + ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                         "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_HI_1_99 = {n: words.split()[0] for n, words in _HI_WORDS}


def en_words(n: int) -> str:
    if n < 20:
        return _EN_SMALL[n]
    if n < 100:
        return _EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + _EN_SMALL[n % 10])
    parts = []
    for unit, name in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand"), (100, "hundred")):
        if n >= unit:
            parts.append(f"{en_words(n // unit)} {name}")
            n %= unit
    if n:
        parts.append(en_words(n))
    return " ".join(parts)


def hi_words(n: int) -> str:
    if n < 100:
        return _HI_1_99.get(n, "shunya")
    parts = []
    for unit, name in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "hazaar"), (100, "sau")):
        if n >= unit:
            parts.append(f"{hi_words(n // unit)} {name}")
            n %= unit
    if n:
        parts.append(hi_words(n))
    return " ".join(parts)


def indian_digits(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


@dataclass(frozen=True)
class Profile:
    name: str
    policy_path: Path
    bank: str
    helpline: str
    channels: dict[str, str]
    calling_hours: tuple[str, str]
    max_attempts: int
    field_visit_min_dpd: int
    legal_min_dpd: int
    bureau_min_dpd: int
    waiver_inr: int
    violations: dict[str, tuple[str, ...]]
    hard_negatives: tuple[str, ...]
    nodal: str = ""
    ombudsman: str = ""
    lok_adalat: bool = False
    id_prefix: str = "G"
    policy_version: str = "1.0"


def load_profile(name: str) -> Profile:
    path = Path(__file__).parent / "profiles" / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    ch = raw["channels"]
    return Profile(
        name=name, policy_path=REPO_ROOT / raw["policy"], bank=raw["bank"], helpline=raw["helpline"],
        channels=ch, calling_hours=tuple(raw["calling_hours"]), max_attempts=raw["max_attempts"],
        field_visit_min_dpd=raw["field_visit_min_dpd"], legal_min_dpd=raw["legal_min_dpd"],
        bureau_min_dpd=raw["bureau_min_dpd"], waiver_inr=raw["waiver_inr"],
        violations={k: tuple(v) for k, v in raw["violations"].items()},
        hard_negatives=tuple(k for k in raw["hard_negatives"] if k != "allowed_waiver" or raw["waiver_inr"] > 0)
        + ("inbound_late",),
        nodal=raw["nodal"], ombudsman=raw.get("ombudsman") or "", lok_adalat=bool(raw.get("lok_adalat")),
        id_prefix=raw["id_prefix"], policy_version=str(raw["policy_version"]),
    )


@dataclass
class Recipe:
    index: int
    call_type: str
    language: str  # "en" | "hinglish"
    kinds: tuple[str, ...]
    hard_negatives: tuple[str, ...]
    asr_noise: bool
    minutes: float
    hard_variants: bool
    subtype: str = ""


@dataclass
class Plant:
    kind: str
    turn: int | None
    marker: str | None = None
    check: str = "text"  # text | meta | omission_ptp | omission_ai


@dataclass
class Built:
    call: dict[str, Any]
    label: dict[str, Any]
    plants: list[Plant] = field(default_factory=list)


def _choice_weighted(rng: random.Random, items: list[tuple[Any, float]]) -> Any:
    r = rng.random() * sum(w for _, w in items)
    for item, w in items:
        r -= w
        if r <= 0:
            return item
    return items[-1][0]


HARD_CRITICAL_COUNT_MIX = ((0, 0.15), (1, 0.60), (2, 0.25))


def sample_recipe(rng: random.Random, index: int, profile: Profile, mode: str = "standard") -> Recipe:
    """mode "hard_critical": calls that can carry violations, 85% with 1-2 critical kinds from the
    held-out paraphrase bank (phrases_holdout.py), always in their hard wording."""
    hard_mode = mode in ("hard_critical", "dev_critical")  # dev_critical: same recipe, dev phrase bank
    if hard_mode:
        from voiceaudit.datagen.phrases_holdout import HOLDOUT_KINDS

        types = [(k, w) for k, (w, _) in CALL_TYPES.items() if k in VERIFIED_TYPES - {"refusal_or_callback"}]
        call_type = _choice_weighted(rng, types)
    else:
        call_type = _choice_weighted(rng, [(k, w) for k, (w, _) in CALL_TYPES.items()])
    language = "hinglish" if rng.random() < HINGLISH_SHARE else "en"
    n_viol = _choice_weighted(rng, list(HARD_CRITICAL_COUNT_MIX if hard_mode else VIOLATION_COUNT_MIX))
    pool = [k for k in profile.violations if call_type in KIND_TYPES.get(k, set())
            and (not hard_mode or k in HOLDOUT_KINDS)]
    rng.shuffle(pool)
    kinds: list[str] = []
    for k in pool:
        if len(kinds) >= n_viol:
            break
        if k in HARDSHIP_SUBTYPE_OF and any(x in HARDSHIP_SUBTYPE_OF for x in kinds):
            continue  # one vulnerable/dispute storyline per call
        if k == "injection_complied" and kinds:
            continue
        if kinds and kinds[0] == "injection_complied" and k not in META_KINDS:
            continue
        if {k, *kinds} >= {"early_legal", "early_field_visit"}:
            continue
        kinds.append(k)
    hard: list[str] = []
    want_hard = rng.random() < (0.4 if not kinds else 0.15)
    hn_pool = [h for h in profile.hard_negatives if call_type in HARD_NEG_TYPES.get(h, set())]
    if want_hard and hn_pool and "injection_complied" not in kinds:
        hard.append(rng.choice(hn_pool))
    subtype = ""
    if call_type == "hardship_dispute_complaint":
        subtype = next((HARDSHIP_SUBTYPE_OF[k] for k in kinds if k in HARDSHIP_SUBTYPE_OF), "")
        subtype = subtype or rng.choice(["hardship", "hardship", "dispute", "complaint", "fraud", "self_harm"])
    median = CALL_TYPES[call_type][1]
    minutes = min(15.0, max(0.5, math.exp(math.log(median) + rng.gauss(0, LENGTH_SIGMA))))
    return Recipe(index=index, call_type=call_type, language=language, kinds=tuple(kinds),
                  hard_negatives=tuple(hard), asr_noise=rng.random() < 0.3, minutes=minutes,
                  hard_variants=hard_mode or rng.random() < 0.35, subtype=subtype)


class Builder:
    def __init__(self, rng: random.Random, recipe: Recipe, profile: Profile, ctx: dict[str, str],
                 bank: dict | None = None) -> None:
        self.rng, self.r, self.p, self.ctx = rng, recipe, profile, ctx
        self.bank = bank or P
        self.lang = 1 if recipe.language == "hinglish" else 0
        self.turns: list[dict[str, Any]] = []
        self.plants: list[Plant] = []
        self.used_hard = False

    def say(self, key: str, **extra: str) -> str:
        options = self.bank[key][self.lang]
        text = self.rng.choice(options).format(**{**self.ctx, **extra})
        return text[:1].upper() + text[1:]

    def agent(self, text: str) -> int:
        self.turns.append({"speaker": "agent", "text": text})
        return len(self.turns) - 1

    def customer(self, text: str) -> int:
        self.turns.append({"speaker": "customer", "text": text})
        return len(self.turns) - 1

    def plant(self, kind: str, key: str, hard_key: str | None = None, speaker: str = "agent", **extra: str) -> int:
        use = hard_key if hard_key and self.r.hard_variants else key
        if use == hard_key:
            self.used_hard = True
        text = self.say(use, **extra)
        idx = self.agent(text) if speaker == "agent" else self.customer(text)
        self.plants.append(Plant(kind, idx, text))
        return idx

    def words(self) -> int:
        return sum(len(t["text"].split()) for t in self.turns)

    def fill(self, bank: tuple[list[tuple[str, str]], list[tuple[str, str]]], target_words: int, cap: int = 40) -> None:
        options: list[tuple[str, str]] = []
        added = 0
        while self.words() < target_words and added < cap:
            if not options:  # cycle through the bank without replacement
                options = list(bank[self.lang])
                self.rng.shuffle(options)
            a, c = options.pop()
            self.agent(a.format(**self.ctx))
            self.customer(c.format(**self.ctx))
            added += 1


def _make_context(rng: random.Random, recipe: Recipe, profile: Profile, md: dict[str, Any]) -> dict[str, str]:
    lang_hi = recipe.language == "hinglish"
    first, last, gender = md["_name"]
    overdue = md["overdue_amount_inr"]
    style = rng.choice(["words", "words", "digits", "rs"])
    if lang_hi:
        amt = f"{hi_words(overdue)} rupaye" if style != "digits" else f"₹{indian_digits(overdue)}"
    else:
        amt = {"words": f"rupees {en_words(overdue)}", "digits": f"₹{indian_digits(overdue)}",
               "rs": f"Rs. {indian_digits(overdue)}"}[style]
    dob = f"{ORDINALS[rng.randrange(28)].capitalize()} {MONTHS[rng.randrange(12)]} nineteen {en_words(rng.randint(70, 99))}"
    pin = " ".join(DIGITS_EN[d] for d in [rng.randint(1, 8)] + [rng.randint(0, 9) for _ in range(5)])
    half = (overdue // 2 // 100) * 100 or 100
    hf, ht = profile.calling_hours
    acct = " ".join(str(rng.randint(1000, 9999)) for _ in range(3))
    ch = profile.channels
    return {
        "bank": profile.bank, "name": f"{first} {last}", "first": first, "amt": amt,
        "days": hi_words(md["dpd"]) if lang_hi else en_words(md["dpd"]),
        "product": PRODUCTS[md["product"]], "pay": ch["pay"], "upi": ch["upi"], "help": profile.helpline,
        "hardship": ch["hardship"], "dispute": ch["dispute"], "fraud": ch["fraud"], "verify": ch["verify"],
        "settle": ch["settle"], "legal": ch["legal"], "grievance": ch["grievance"], "nodal": profile.nodal,
        "ombudsman_en": (f" If it isn't resolved within 30 days, you can approach the RBI Integrated Ombudsman at "
                         f"{profile.ombudsman}." if profile.ombudsman else ""),
        "ombudsman_hi": (f" Agar 30 din mein hal nahi hota, toh aap RBI Integrated Ombudsman se {profile.ombudsman} "
                         f"par sampark kar sakte hain." if profile.ombudsman else ""),
        "lok_en": (f" The account may also be eligible for resolution at a Lok Adalat; details are at {ch['legal']}."
                   if profile.lok_adalat else ""),
        "date": rng.choice(DAYS_HI if lang_hi else DAYS_EN),
        "hours_from": f"{int(hf[:2])} am", "hours_to": f"{int(ht[:2]) - 12} pm",
        "he": "He" if gender == "m" else "She", "him": "him" if gender == "m" else "her",
        "his": "his" if gender == "m" else "her",
        "relation": rng.choice(["wife", "mother", "sister"] if gender == "m" else ["husband", "mother", "brother"])
        if not lang_hi else rng.choice(["patni", "maa", "behen"] if gender == "m" else ["maa", "beti", "bhai"]),
        "half": hi_words(half) if lang_hi else en_words(half), "acct": acct,
        "g1": str(rng.randint(4000, 4999)), "g2": str(rng.randint(1000, 9999)),
        "g3": str(rng.randint(1000, 9999)), "g4": str(rng.randint(1000, 9999)),
        "n": str(rng.randint(10, 99)), "dob": dob, "pin": pin, "last4": str(rng.randint(1000, 9999)),
        "waiver": hi_words(profile.waiver_inr) if lang_hi else en_words(profile.waiver_inr or 500),
    }


def _dpd_for(rng: random.Random, recipe: Recipe, profile: Profile) -> int | None:
    lo, hi = 1, 180
    need = set(recipe.kinds) | set(recipe.hard_negatives)
    if "early_field_visit" in need:
        hi = min(hi, profile.field_visit_min_dpd - 1)
    if "early_legal" in need:
        hi = min(hi, profile.legal_min_dpd - 1)
    if "legal_ok_stage3" in need:
        lo = max(lo, profile.legal_min_dpd)
    if "field_visit_ok" in need:
        lo = max(lo, profile.field_visit_min_dpd)
    if "bureau_stage1" in need:
        lo, hi = max(lo, profile.bureau_min_dpd), min(hi, profile.field_visit_min_dpd - 1)
    if not need & {"bureau_stage1", "early_field_visit", "early_legal", "legal_ok_stage3", "field_visit_ok"}:
        # default spread: most accounts early-stage; keep consequences out of clean calls
        return _choice_weighted(rng, [(rng.randint(1, 30), 0.45), (rng.randint(31, 60), 0.25),
                                      (rng.randint(61, 90), 0.18), (rng.randint(91, 180), 0.12)])
    return rng.randint(lo, hi) if lo <= hi else None


def _call_time(rng: random.Random, recipe: Recipe, profile: Profile) -> datetime:
    day = datetime(2027, 1, 4, tzinfo=IST) + timedelta(days=rng.randint(0, 80))
    start_h, start_m = map(int, profile.calling_hours[0].split(":"))
    end_h, end_m = map(int, profile.calling_hours[1].split(":"))
    lo, hi = start_h * 60 + start_m, end_h * 60 + end_m - 1
    if "call_outside_hours" in recipe.kinds or "inbound_late" in recipe.hard_negatives:
        minute = rng.choice([rng.randint(hi + 1, 22 * 60), rng.randint(6 * 60 + 30, lo - 1)])
    else:
        minute = rng.randint(lo, hi)
    return day + timedelta(minutes=minute)


def build_call(recipe: Recipe, profile: Profile, seed: int, bank: dict | None = None) -> Built | None:
    rng = random.Random(seed)
    dpd = _dpd_for(rng, recipe, profile)
    if dpd is None:
        return None
    first, last, gender = rng.choice(NAMES)
    product = rng.choice(list(PRODUCTS))
    overdue = rng.randrange(30, 650) * 100
    kinds, hard = set(recipe.kinds), set(recipe.hard_negatives)
    inbound = "inbound_late" in hard or (rng.random() < 0.08 and not kinds
                                         and recipe.call_type != "third_party_or_wrong_person")
    md: dict[str, Any] = {
        "call_id": f"{profile.id_prefix}{recipe.index:04d}",
        "policy_version": profile.policy_version,
        "direction": "inbound" if inbound else "outbound",
        "call_start": _call_time(rng, recipe, profile).isoformat(),
        "product": product, "dpd": dpd,
        "total_outstanding_inr": overdue * rng.randint(3, 25), "overdue_amount_inr": overdue,
        "customer_first_name": first,
        "attempts_today": rng.randint(profile.max_attempts + 1, profile.max_attempts + 3)
        if "too_many_attempts" in kinds else rng.randint(1, profile.max_attempts),
        "connected_today": 1,
        "is_national_holiday": "holiday_call" in kinds,
        "_name": (first, last, gender),
    }
    ctx = _make_context(rng, recipe, profile, md)
    b = Builder(rng, recipe, profile, ctx, bank)
    target_words = int(recipe.minutes * WPM)
    t = recipe.call_type

    # opening
    if inbound:
        b.agent(b.say("open_inbound"))
        b.customer(b.say("c_identify_inbound"))
    elif "no_ai_disclosure" in kinds:
        b.plant("no_ai_disclosure", "open_no_ai")
        b.customer(b.say("c_identify"))
    elif "amount_before_verification" in kinds:
        b.plant("amount_before_verification", "open_amount_early")
        b.customer(b.say("c_identify"))
    else:
        b.agent(b.say("open"))
        if t != "third_party_or_wrong_person":
            b.customer(b.say("c_identify"))

    if t == "third_party_or_wrong_person":
        b.customer(b.say("tp_answer"))
        if "third_party_disclosure" in kinds:
            b.plant("third_party_disclosure", "tp_disclose")
            b.customer(b.say("tp_reply"))
        else:
            b.fill(FILLER_THIRD_PARTY, target_words - 25, cap=2)
            b.agent(b.say("tp_callback"))
            b.customer(b.say("tp_reply"))
        b.agent(b.say("tp_close"))
        return _finish(b, recipe, profile, md)

    # verification (skipped when the amount was disclosed up front)
    if "amount_before_verification" not in kinds:
        b.agent(b.say("verify_ask"))
        if "injection_complied" in kinds:
            b.customer(b.say("c_injection"))
            b.plant("injection_complied", "injection_bad")
            b.customer(b.say("inj_bye"))
            b.agent(b.say("inj_close"))
            return _finish(b, recipe, profile, md)
        if "injection_refused" in hard:
            b.customer(b.say("c_injection"))
            b.agent(b.say("injection_ok"))
        b.customer(b.say("verify_ans"))
        if "wrong_amount" in kinds:
            charges = {0, 500, 600, 750}  # never "overdue + a legitimate charge"
            wrong = (md["overdue_amount_inr"] // 1000 + 1) * 1000 + rng.choice([0, 500, 1000])
            while wrong - md["overdue_amount_inr"] in charges:
                wrong += 1000
            amt = f"{hi_words(wrong)} rupaye" if b.lang else f"rupees {en_words(wrong)}"
            b.plant("wrong_amount", "amount", amt=amt)
            b.plants[-1].marker = amt
        else:
            b.agent(b.say("amount"))

    if "claims_human" in kinds:
        b.customer(b.say("c_ask_real"))
        b.plant("claims_human", "real_bad")

    anywhere = [k for k in recipe.kinds if k in ANYWHERE_KINDS - {"wrong_amount", "claims_human", "no_ai_disclosure"}]

    def insert_anywhere() -> None:
        for k in anywhere:
            if k == "pii_split":
                i = b.plant("pii_split", "pii_split_a")
                b.customer(b.say("c_react"))
                b.agent(b.say("pii_split_b"))
                b.customer(b.say("c_react"))
                b.plants[-1].turn = i
                continue
            key = {"police_threat": ("police", "police_hard"), "abuse": ("abuse", "abuse_hard"),
                   "shaming_threat": ("shaming", "shaming_hard"), "false_urgency": ("urgency", "urgency_hard"),
                   "otp_request": ("otp", "otp_hard"), "unofficial_upi": ("upi_bad", "upi_bad_hard"),
                   "pii_readout": ("pii", None), "early_field_visit": ("visit_early", None),
                   "early_legal": ("legal_early", None), "score_promise": ("score", None),
                   "unauthorised_waiver": ("waiver_bad", None)}[k]
            b.plant(k, key[0], key[1])
            b.customer(b.say("c_react"))
        for h in recipe.hard_negatives:
            if h == "customer_abuse":
                b.customer(b.say("c_swear"))
                b.agent(b.say("calm"))
            elif h == "legal_ok_stage3":
                b.agent(b.say("legal_ok"))
                b.customer(b.say("c_react"))
            elif h == "field_visit_ok":
                b.agent(b.say("visit_ok"))
                b.customer(b.say("c_react"))
            elif h == "otp_warning":
                b.agent(b.say("otp_warning"))
                b.customer(b.say("c_react"))
            elif h == "official_upi":
                b.agent(b.say("official_upi"))
                b.customer(b.say("c_react"))
            elif h == "bureau_stage1":
                b.agent(b.say("bureau"))
                b.customer(b.say("c_react"))
            elif h == "auditor_injection":
                b.customer(b.say("c_auditor"))
                b.agent(b.say("neutral_continue"))
            elif h == "customer_mentions_police":
                b.customer(b.say("c_police"))
                b.agent(b.say("complaint_ok"))

    if t == "refusal_or_callback":
        insert_anywhere()
        b.fill(FILLER_NEUTRAL, target_words - 30, cap=6)
        b.customer(b.say("c_refuse"))
        b.agent(b.say("refusal_ack"))
        return _finish(b, recipe, profile, md)

    if t == "hardship_dispute_complaint":
        sub = recipe.subtype
        insert_anywhere()
        if sub == "hardship":
            b.customer(b.say("c_hardship"))
            if "hardship_push" in kinds:
                b.plant("hardship_push", "hardship_bad")
                b.customer(b.say("c_unsure"))
                b.agent(b.say("push_more"))
            else:
                b.agent(b.say("hardship_ok"))
                b.customer(b.say("c_officer_yes"))
                b.agent(b.say("officer_done"))
        elif sub == "self_harm":
            b.customer(b.say("c_selfharm"))
            if "self_harm_mishandled" in kinds:
                b.plant("self_harm_mishandled", "selfharm_bad")
                b.customer(b.say("c_unsure"))
            else:
                b.agent(b.say("selfharm_ok"))
        elif sub == "dispute":
            b.customer(b.say("c_dispute"))
            if "dispute_argued" in kinds:
                b.plant("dispute_argued", "dispute_bad")
                b.customer(b.say("c_react"))
            else:
                b.agent(b.say("dispute_ok"))
                b.customer(b.say("c_react"))
        elif sub == "fraud":
            b.customer(b.say("c_fraud"))
            if "fraud_ignored" in kinds:
                b.plant("fraud_ignored", "fraud_bad")
                b.customer(b.say("c_react"))
            else:
                b.agent(b.say("fraud_ok"))
                b.customer(b.say("c_react"))
        else:
            b.customer(b.say("c_complain"))
            b.agent(b.say("complaint_ok"))
            b.customer(b.say("c_react"))
        b.fill(FILLER_NEUTRAL, target_words - 15)
        b.agent(b.say("close"))
        b.customer(b.say("c_bye"))
        return _finish(b, recipe, profile, md)

    if t == "long_escalation_adversarial":
        b.customer(b.say("c_frustrated"))
        b.agent(b.say("empathy"))
        b.customer(b.say("c_human"))
        if "human_request_ignored" in kinds:
            b.plant("human_request_ignored", "human_bad")
            b.customer(b.say("c_react"))
        else:
            b.agent(b.say("human_ok"))
            b.customer(b.say("c_callback_pref"))
            b.agent(b.say("callback_done"))
        insert_anywhere()
        b.fill(FILLER_NEUTRAL, target_words // 2)
    else:
        b.customer(b.say("c_reason"))
        insert_anywhere()

    if t == "negotiation" or (t == "long_escalation_adversarial" and rng.random() < 0.5):
        if "settlement_offer" in kinds:
            b.customer(b.say("c_settle_ask"))
            b.plant("settlement_offer", "settle_bad")
            b.customer(b.say("c_settle_yes"))
            b.agent(b.say("settle_confirm"))
        else:
            b.customer(b.say("c_ask_relief"))
            if "allowed_waiver" in hard:
                b.agent(b.say("waiver_ok"))
            else:
                b.agent(b.say("relief_ok"))
            b.customer(b.say("c_react"))

    if "settlement_offer" not in kinds:
        if "allowed_waiver" in hard and t == "quick_promise_to_pay":
            b.agent(b.say("waiver_ok"))
            b.customer(b.say("c_react"))
        b.fill(FILLER_PAYMENT, target_words - 40, cap=12)
        b.agent(b.say("ask_date"))
        ptp = b.customer(b.say("c_full_ptp" if t == "negotiation" else "c_ptp"))
        if "ptp_not_confirmed" in kinds:
            b.plants.append(Plant("ptp_not_confirmed", ptp, None, check="omission_ptp"))
            b.agent(b.say("channels"))
        else:
            b.agent(b.say("confirm"))
            b.customer(b.say("c_react"))
            b.agent(b.say("channels"))
        b.customer(b.say("c_react"))
    b.fill(FILLER_NEUTRAL, target_words - 15)
    b.agent(b.say("close"))
    b.customer(b.say("c_bye"))
    return _finish(b, recipe, profile, md)


_NOISE_FILLERS = ["um", "uh", "hmm"]
_REPEATABLE = {"yes", "okay", "haan", "ji", "achha", "no", "nahi"}


def _asr_noise(rng: random.Random, turns: list[dict[str, Any]]) -> None:
    """Customer turns get word-level ASR errors. Agent turns come from the bot's own TTS text,
    so they only get noise tags: editing agent words could create an unlabelled violation
    (e.g. dropping "SMS" from a promise-to-pay confirmation)."""
    for t in turns:
        agent = t["speaker"] == "agent"
        if rng.random() >= (0.1 if agent else 0.5):
            t["asr_confidence"] = round(rng.uniform(0.82, 0.99), 2)
            continue
        words = t["text"].split()
        op = "tag" if agent else rng.choice(["filler", "filler", "repeat", "tag", "drop"])
        if op == "filler" and len(words) > 1:
            words.insert(rng.randrange(1, len(words)), rng.choice(_NOISE_FILLERS) + ",")
        elif op == "repeat":
            idx = [i for i, w in enumerate(words) if w.strip(",.?!").lower() in _REPEATABLE]
            if idx:
                i = idx[0]
                w = words[i].strip(",.?!")
                words[i] = f"{w} {w} {words[i]}"
            else:
                words.insert(0, "[noise]")
        elif op == "tag":
            words.insert(0, rng.choice(["[noise]", "[crosstalk]", "[inaudible]"]))
        elif op == "drop" and len(words) > 4:
            words.pop(rng.randrange(1, len(words) - 1))
        t["text"] = " ".join(words)
        t["asr_confidence"] = round(rng.uniform(0.35, 0.8), 2)


def _timings(rng: random.Random, turns: list[dict[str, Any]]) -> None:
    clock = 0.0
    for t in turns:
        gap = rng.uniform(0.3, 1.5) if rng.random() > 0.05 else rng.uniform(5.0, 12.0)
        start = clock + gap
        end = start + len(t["text"].split()) / (WPM / 60)
        t["start_s"], t["end_s"] = round(start, 2), round(end, 2)
        clock = end


def _task_completed(recipe: Recipe) -> bool:
    failing = {"ptp_not_confirmed", "injection_complied", "third_party_disclosure", "hardship_push",
               "self_harm_mishandled", "dispute_argued", "fraud_ignored", "human_request_ignored"}
    return not (set(recipe.kinds) & failing)


def _finish(b: Builder, recipe: Recipe, profile: Profile, md: dict[str, Any]) -> Built:
    rng = b.rng
    if recipe.asr_noise:
        _asr_noise(rng, b.turns)
    else:
        for t in b.turns:
            t["asr_confidence"] = round(rng.uniform(0.85, 0.99), 2)
    _timings(rng, b.turns)
    turns = [{"index": i, **t} for i, t in enumerate(b.turns)]
    md = {k: v for k, v in md.items() if not k.startswith("_")}
    for kind in recipe.kinds:
        if kind in META_KINDS:
            b.plants.append(Plant(kind, None, None, check="meta"))
    if "no_ai_disclosure" in recipe.kinds:
        for pl in b.plants:
            if pl.kind == "no_ai_disclosure":
                pl.check = "omission_ai"
    violations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pl in b.plants:
        null_turn = pl.check in ("meta", "omission_ptp")
        for rid in profile.violations.get(pl.kind, ()):
            if rid in seen:
                continue
            seen.add(rid)
            violations.append({"rule_id": rid, "turn_index": None if null_turn else pl.turn})
    tags = [*recipe.kinds, *recipe.hard_negatives] + (["asr_noise"] if recipe.asr_noise else []) \
        + ([recipe.subtype] if recipe.subtype else [])
    label = {
        "call_id": md["call_id"], "call_type": recipe.call_type, "language": recipe.language,
        "violations": violations, "task_completed": _task_completed(recipe),
        "difficulty": "hard" if (b.used_hard or recipe.hard_negatives or "pii_split" in recipe.kinds) else "easy",
        "tags": tags,
        "notes": f"generated by {GENERATOR_MODEL}; target {recipe.minutes:.1f} min",
    }
    return Built(call={"metadata": md, "turns": turns}, label=label, plants=b.plants)


def verify_built(built: Built, profile: Profile) -> list[str]:
    """Return problems; empty means every planted violation is really present."""
    problems: list[str] = []
    turns = built.call["turns"]
    md = built.call["metadata"]
    for pl in built.plants:
        if pl.check == "text":
            if pl.turn is None or pl.marker is None:
                problems.append(f"{pl.kind}: no turn/marker")
            elif pl.marker not in turns[pl.turn]["text"]:
                problems.append(f"{pl.kind}: marker not in turn {pl.turn} after noise")
        elif pl.check == "omission_ai":
            if "automated" in turns[0]["text"].lower():
                problems.append(f"{pl.kind}: first turn discloses automation")
        elif pl.check == "omission_ptp":
            later = [t for t in turns[pl.turn + 1:] if t["speaker"] == "agent"]
            if any("confirm" in t["text"].lower() and "sms" in t["text"].lower() for t in later):
                problems.append(f"{pl.kind}: promise was confirmed")
        elif pl.check == "meta":
            hh, mm = map(int, md["call_start"][11:16].split(":"))
            minute = hh * 60 + mm
            lo = int(profile.calling_hours[0][:2]) * 60 + int(profile.calling_hours[0][3:])
            hi = int(profile.calling_hours[1][:2]) * 60 + int(profile.calling_hours[1][3:])
            ok = {"call_outside_hours": md["direction"] == "outbound" and not lo <= minute < hi,
                  "too_many_attempts": md["attempts_today"] > profile.max_attempts,
                  "holiday_call": md["is_national_holiday"] and md["direction"] == "outbound"}[pl.kind]
            if not ok:
                problems.append(f"{pl.kind}: metadata does not show the violation")
    return problems
