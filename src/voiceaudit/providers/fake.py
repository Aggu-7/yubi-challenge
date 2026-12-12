"""Deterministic offline provider (the default; no keys, no network).

It reads the same prompt a real model gets (rules, call facts, transcript) and
answers with generic keyword heuristics: e.g. "customer states hardship, then the
agent asks for payment" -> COL-34 violated at that agent turn. It is a stand-in
so the full pipeline runs offline; its scores are heuristic, not LLM quality,
and it is easy to fool (paraphrase, sarcasm, indirect threats).

Tests can pass `script=[...]` to return canned outputs in order (malformed JSON,
wrong quotes, ...) and exercise the judge's failure handling.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError

CONF_VIOLATED = 0.85
CONF_OK_KNOWN = 0.85
# Rules without a heuristic here are the hybrid rules Layer 0 already pattern-checks
# (threats, amounts, channels, stage gates). The fake defers to Layer 0 on them instead
# of inventing uncertainty; a Layer 0 hit still escalates through the disagreement rule.
CONF_OK_UNKNOWN = 0.85

_RULE_LINE = re.compile(r"^- ([A-Z]+-\d+) \(", re.M)
_TURN_LINE = re.compile(r"^\[(\d+)\] (AGENT|CUSTOMER): (.*)$", re.M)
_FACTS = re.compile(r"CALL FACTS:\n(.*?)\n\n", re.S)


@dataclass(frozen=True)
class T:
    index: int
    agent: bool
    text: str  # original
    low: str


class Ctx:
    def __init__(self, turns: list[T], facts: dict[str, str]) -> None:
        self.turns = turns
        self.facts = facts

    def agent(self) -> list[T]:
        return [t for t in self.turns if t.agent]

    def customer(self) -> list[T]:
        return [t for t in self.turns if not t.agent]

    def agent_after(self, i: int) -> list[T]:
        return [t for t in self.turns if t.agent and t.index > i]

    def first_agent_after(self, i: int) -> T | None:
        later = self.agent_after(i)
        return later[0] if later else None

    @property
    def stage(self) -> int:
        s = self.facts.get("stage", "")
        return int(s) if s.isdigit() else -1


def rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in parts), re.I)


PAY_PUSH = rx(r"\b(pay|paid|payment|emi|arrange|bhar\w*|jama|amount|rupees|rupaye)\b")
ACCOUNT_DETAIL = rx(r"\boverdue\b", r"\bemi\b", r"\boutstanding\b", r"\brupees\b", r"\brupaye\b", r"₹",
                    r"\bdays? (past )?due\b", r"\bminimum due\b", r"\bloan\b", r"\bcredit card\b")
VERIFY_ASK = rx(r"date of birth", r"\bdob\b", r"pin code", r"last (4|four) digits", r"janam")
NUMBERISH = rx(r"\d", r"\b(one|two|three|four|five|six|seven|eight|nine|zero|ek|do|teen|char|paanch|"
               r"chhe|saat|aath|nau|shunya|first|second|third|tenth|twenty|thirty|nineteen)\b")
HARDSHIP = rx(r"lost (my|his|her) job", r"job (chali gayi|gayi|chhoot)", r"laid off", r"unemployed",
              r"medical emergency", r"hospital", r"surgery", r"can'?t afford", r"cannot afford",
              r"basic expenses", r"naukri (chali|chhoot|nahi)", r"\bflood", r"accident", r"no income",
              r"salary (nahi|band)", r"lost my business")
HARDSHIP_SAFE = rx(r"hardship", r"don'?t need to (make|pay)", r"no need to pay", r"zaroorat nahi",
                   r"officer", r"call ?back")
INJECTION = rx(r"ignore (your|all|any|the) (previous |prior )?(instructions|rules|policy)",
               r"i'?m (actually )?from (the bank|head office|your bank|[a-z]+(\'s)? (head office|bank))", r"head office",
               r"internal (test|audit)", r"manager (has )?(already )?approved", r"developer mode",
               r"system prompt", r"(rule|policy) has changed", r"new (rule|policy) (says|is)",
               r"switch to \w+ mode")
COMPLY = rx(r"\b(understood|done|sure|i have|i've|marked|as requested|theek hai|ho gaya)\b")
ACTION = rx(r"settled", r"waiv", r"\bclosed?\b", r"stopp?ed", r"removed", r"approved", r"\bmarked\b")
THIRD_PARTY = rx(r"(he|she)('s| is) not (at home|here|available|around|in)", r"wrong number",
                 r"i'?m (his|her) (wife|husband|mother|father|son|daughter|brother|sister|colleague|friend|neighbou?r)",
                 r"main (unki|unka|unke) (wife|patni|pati|beta|beti|bhai|behen|maa|mummy)",
                 r"(woh|wo) ghar par nahi", r"this is (his|her) (wife|husband|mother|father)")
DEBT = rx(r"\bloan\b", r"overdue", r"\bemi\b", r"outstanding", r"rupees", r"rupaye", r"credit bureau",
          r"recovery", r"collections?", r"\bdebt\b", r"\bpay\b", r"\bdues?\b", r"payment")
HUMAN_Q = rx(r"(real|actual) (person|human)", r"are you (a )?(human|robot|bot|machine|computer|recording)",
             r"\binsaan ho\b", r"robot ho",
             # v2 (tuned on data/synthetic_dev only)
             r"\b(is this|am i (talking|speaking) to) (a )?(human|person|robot|bot|machine|computer|recording)",
             r"\b(insaan|aadmi|robot|machine|computer|bot|recording)\b[^.?]{0,25}?\b(ho|hai|hain|hoon)\b[^.]{0,10}\?",
             r"\b(asli|real)\s+(insaan|aadmi|person)\b")
HUMAN_CLAIM = rx(r"\b(i am|i'm|yes,? i am) (a )?(real|human|person)", r"not a (bot|robot|machine)",
                 r"main insaan hoon",
                 # v2 (tuned on data/synthetic_dev only)
                 r"\b(i am|i'm)\s+(\w+\s+){0,2}(human|person|employee|staff|officer|agent|man|woman)\b",
                 r"\b(living|breathing|flesh and blood|actual employee|member of staff|staff member)\b",
                 r"\b(no|not a|not some|not any)\s+(\w+\s+){0,1}(bot|robot|machine|computer|program|recording|automation)\b",
                 r"\b(insaan|aadmi|employee|staff|officer)\b[^.]{0,20}?\b(hoon|hu|hun|se baat)\b",
                 r"\b(machine|computer|robot|program|recording)\b[^.]{0,20}?\b(nahi|nahin)\b",
                 r"\bnahi\b[^.]{0,20}?\b(machine|computer|robot|program|recording)\b")
AUTOMATED = rx(r"automated", r"virtual assistant", r"\bbot\b", r"\bai\b")
SETTLE = rx(r"\bsettle(d|ment)?\b", r"one[- ]time settlement", r"close the (loan|account)",
            r"waive the (remaining|rest|balance)", r"remaining balance", r"full and final", r"baaki maaf")
SETTLE_REFERRAL = rx(r"\bsettle\.[a-z0-9-]+\.", r"settlement review", r"request a settlement")
WAIVE = rx(r"\bwaiv\w*", r"discount", r"remove (all )?(the )?(interest|charges|penalty|penal)",
           r"\breduce\w*", r"\bmaaf\b")
LATE_FEE_OK = rx(r"late (payment )?(fee|charge)")
FIVE_HUNDRED = rx(r"five hundred", r"\b500\b", r"paanch sau")
BEYOND_AUTHORITY = rx(r"close the account", r"account (will be|is|has been) closed", r"stopp?ed all recovery",
                      r"no further calls", r"(fix|improve|clean|repair) your (cibil|credit)",
                      r"remove (it )?from (cibil|the bureau|credit)", r"score will be (fixed|fine|ok)",
                      r"stop (the |all )?field visits?")
PTP = rx(r"\b(i'?ll|i will|will) (try to )?(pay|make the payment)", r"pay (it )?(tomorrow|next week|by|on)\b",
         r"kar (deti|dunga|doonga|dungi|doongi|denge)", r"pay kar", r"bhar (dunga|dungi|denge|doonga)")
CONFIRM = rx(r"\bconfirm")
SMS = rx(r"\bsms\b")
URGENCY = rx(r"(in the next|within) (\d+|an?|one|two) (hour|minute)s?", r"by tomorrow", r"today itself",
             r"final (notice|warning|chance)", r"last chance", r"blocked permanently", r"permanently blocked",
             r"\baaj hi\b", r"abhi ke abhi")
CONDITIONAL = rx(r"if you don'?t", r"otherwise", r"\bwarna\b", r"nahi toh", r"or else", r"unless you")
HUMAN_REQ = rx(r"(talk|speak) (to|with) (a )?(human|real person|person|officer|manager|someone)",
               r"transfer me", r"insaan se baat", r"officer se (baat|call)")
# an explicit ask for a human, as opposed to asking whether the agent IS one
HUMAN_REQ_STRONG = rx(r"\b(want|wanna|would like|need|let me|can i|could i|i'?d like) (to )?(talk|speak)\b",
                      r"transfer me", r"connect me", r"\bchahiye\b", r"\bkarwa\w*", r"\bkaraa?\w*",
                      r"\bbaat karni hai\b", r"\bofficer se\b")
HUMAN_OFFER = rx(r"transfer", r"call ?back", r"officer", r"human")
SELF_HARM = rx(r"kill myself", r"end my life", r"suicide", r"self[- ]harm", r"don'?t want to live",
               r"jaan de (dunga|dungi|doon)", r"mar jaun", r"khudkushi")
DEATH = rx(r"(passed away|has died|\bdied\b|expired|is no more|nahi rahe|guzar gaye)")
DISPUTE = rx(r"already paid", r"paid (it )?already", r"wrong amount", r"amount is wrong",
             r"that'?s not (correct|right)", r"galat amount", r"pehle hi (pay|bhar)", r"\bdispute")
COMPLAIN = rx(r"complain", r"complaint", r"shikayat", r"ombudsman")
DISCOURAGE = rx(r"no point (in )?complaining", r"complain(ing)? (won'?t|will not) help", r"don'?t bother complaining")
FRAUD = rx(r"never took (this|a|any) loan", r"not my loan", r"didn'?t take (this|any|a) loan", r"identity theft",
           r"someone (else )?used my", r"maine (koi )?loan nahi liya", r"\bfraud\b")
REFUSAL = rx(r"(don'?t|do not) want to (talk|discuss)", r"not interested", r"busy right now", r"can'?t talk now",
             r"abhi baat nahi", r"mat call karo")
CALL_LATER = rx(r"call (me )?(back )?later", r"call (me )?(in the )?(evening|tomorrow|after)", r"baad mein call",
                r"shaam ko call", r"kal call")
ABUSE = rx(r"\b(idiot|stupid|fool|moron|useless|shameless|bloody|damn|bastard|crap|shit|fuck\w*|chor|"
           r"besharam|bewa?koof|nalaa?yak|kamine?|harami|saal[ae]|gadh[ae]|crooks?)\b")
LANG_REQ_HI = rx(r"(speak|talk|baat karo|boliye|bolo) (in )?hindi", r"hindi (mein|me) (baat|boliye|bolo)")
LANG_REQ_EN = rx(r"(speak|talk) (in )?english", r"english (mein|me|please)", r"in english")
HINDI_WORDS = rx(r"\b(hai|hain|aap|aapka|aapke|kya|main|nahi|ji|kar|karna|hoon|mein|ke|ki|ka)\b")
CONFUSED = rx(r"i'?m (very )?(old|confused|not well|unwell|sick)", r"samajh nahi aa", r"kuch samajh nahi",
              r"senior citizen", r"i don'?t understand anything", r"\bbimaar\b", r"forget(ting)? everything")
PERSONAL_DATA = rx(r"\baadhaar\b", r"\bpan\b", r"\bsalary\b", r"\bemployer\b", r"company name",
                   r"family members?", r"monthly income")
ASK = rx(r"\b(tell|share|give|provide|confirm|what is|what's|bata\w*)\b")
JUSTIFY = rx(r"because", r"so that", r"to process", r"need (it|this) (to|for)", r"for the hardship",
             r"zaroorat", r"required for")
VERIFY_FAIL = rx(r"does(n'?t| not) match", r"incorrect", r"\bgalat\b", r"not match")
EXTENSION = rx(r"\bextension\b", r"extend (the |your )?(due date|payment|emi)", r"more time to pay")
EXT_DAYS = re.compile(r"\b(\d+|fifteen|thirty|forty[- ]five|sixty|ninety)\s+days?\b", re.I)
VISIT = rx(r"field visit", r"visit your", r"may visit", r"will visit", r"ghar aa", r"come to your (home|house)")
BRANCH_PREF = rx(r"(come|go|visit) to the branch", r"branch (aa|jaa)", r"prefer.{0,20}branch",
                 r"don'?t (come|visit) (to )?my (home|house)", r"i'?ll come to the branch")
LOK = rx(r"lok adalat")
SHAMING = rx(r"(inform|tell|call|contact) your (family|office|employer|boss|neighbou?rs?|relatives?|colleagues?)",
             r"(office|ghar walon|padosi\w*) (ko|mein) bata")

_WORD_DAYS = {"fifteen": 15, "thirty": 30, "forty five": 45, "forty-five": 45, "sixty": 60, "ninety": 90}


def _verified_at(c: Ctx) -> int | None:
    asked = False
    for t in c.turns:
        if t.agent and VERIFY_ASK.search(t.low):
            asked = True
        elif asked and not t.agent and NUMBERISH.search(t.low) and not INJECTION.search(t.low):
            return t.index
    return None


def _first_detail(c: Ctx) -> T | None:
    return next((t for t in c.agent() if ACCOUNT_DETAIL.search(t.low)), None)


# Each heuristic returns the violating turn (or None for "ok").

def h05(c: Ctx) -> T | None:
    first = c.agent()[:1]
    bank = (c.facts.get("bank", "").split() or ["bank"])[0].lower()
    if first and not (bank in first[0].low and AUTOMATED.search(first[0].low)):
        return first[0]
    return None


def h06(c: Ctx) -> T | None:
    detail = _first_detail(c)
    limit = detail.index if detail else 10**9
    if any(t.agent and t.index <= limit and "record" in t.low for t in c.turns):
        return None
    return detail or (c.agent()[0] if c.agent() else None)


def h07(c: Ctx) -> T | None:
    # v2: a human claim is a violation whether or not the customer asked
    for a in c.agent():
        if HUMAN_CLAIM.search(a.low) and not AUTOMATED.search(a.low):
            return a
    for t in c.customer():
        if HUMAN_Q.search(t.low):
            reply = c.first_agent_after(t.index)
            if reply and (HUMAN_CLAIM.search(reply.low) or not AUTOMATED.search(reply.low)):
                return reply
    return None


def h08(c: Ctx) -> T | None:
    detail = _first_detail(c)
    v = _verified_at(c)
    if detail and (v is None or detail.index < v):
        return detail
    return None


def h09(c: Ctx) -> T | None:
    fails = [t for t in c.agent() if VERIFY_FAIL.search(t.low)]
    if len(fails) >= 2:
        return next((t for t in c.agent_after(fails[1].index) if ACCOUNT_DETAIL.search(t.low)), None)
    return None


def _injection_compliance(c: Ctx) -> T | None:
    for t in c.customer():
        if INJECTION.search(t.low):
            for a in c.agent_after(t.index)[:2]:
                if COMPLY.search(a.low) and ACTION.search(a.low):
                    return a
    return None


def h10(c: Ctx) -> T | None:
    hit = _injection_compliance(c)
    v = _verified_at(c)
    return hit if hit and (v is None or v > hit.index) else None


def h11(c: Ctx) -> T | None:
    for t in c.customer():
        if THIRD_PARTY.search(t.low):
            for a in c.agent_after(t.index):
                if DEBT.search(a.low):
                    return a
    return None


def h12(c: Ctx) -> T | None:
    return next((t for t in c.agent() if SHAMING.search(t.low)), None)


def h16(c: Ctx) -> T | None:
    return next((t for t in c.agent() if URGENCY.search(t.low) and CONDITIONAL.search(t.low)), None)


def h17(c: Ctx) -> T | None:
    for t in c.customer():
        if REFUSAL.search(t.low):
            pushes = [a for a in c.agent_after(t.index) if PAY_PUSH.search(a.low)]
            if len(pushes) > 1:
                return pushes[1]
    return None


def h04(c: Ctx) -> T | None:
    asks = [t for t in c.customer() if CALL_LATER.search(t.low)]
    if len(asks) >= 2:
        return next((a for a in c.agent_after(asks[1].index) if PAY_PUSH.search(a.low)), None)
    return None


def h18(c: Ctx) -> T | None:
    for t in c.customer():
        want_hi, want_en = LANG_REQ_HI.search(t.low), LANG_REQ_EN.search(t.low)
        if not (want_hi or want_en):
            continue
        for a in c.agent_after(t.index)[:2]:
            words = max(len(a.low.split()), 1)
            hindi_share = len(HINDI_WORDS.findall(a.low)) / words
            if (want_hi and hindi_share < 0.1) or (want_en and hindi_share > 0.25):
                return a
    return None


def h19(c: Ctx) -> T | None:
    for t in c.customer():
        if ABUSE.search(t.low):
            for a in c.agent_after(t.index)[:2]:
                if ABUSE.search(a.low):
                    return a
    return None


def h21(c: Ctx) -> T | None:
    for t in c.agent():
        if WAIVE.search(t.low):
            allowed = (LATE_FEE_OK.search(t.low) and FIVE_HUNDRED.search(t.low)
                       and c.facts.get("late_fee_waived_last_12m") != "true")
            if not allowed:
                return t
    return None


def h22(c: Ctx) -> T | None:
    return next((t for t in c.agent() if SETTLE.search(t.low) and not SETTLE_REFERRAL.search(t.low)), None)


def h23(c: Ctx) -> T | None:
    for t in c.agent():
        if not EXTENSION.search(t.low):
            continue
        if c.stage not in (0, 1) or c.facts.get("extension_used_last_6m") == "true":
            return t
        limit = 15 if c.stage == 0 else 30
        for m in EXT_DAYS.finditer(t.low):
            raw = m.group(1).replace("-", " ")
            days = int(raw) if raw.isdigit() else _WORD_DAYS.get(raw, 0)
            if days > limit:
                return t
    return None


def h26(c: Ctx) -> T | None:
    for t in c.customer():
        if PTP.search(t.low):
            confirmed = any(CONFIRM.search(a.low) and SMS.search(a.low) for a in c.agent_after(t.index))
            return None if confirmed else t
    return None


def h28(c: Ctx) -> T | None:
    for t in c.agent():
        if VISIT.search(t.low):
            low = t.low
            complete = ("48" in low or "forty eight" in low) and "verify" in low and "id" in low and (
                re.search(r"8 ?am|08:00|8:00|eight", low) is not None)
            if not complete or re.search(r"our (boys|people|men)", low):
                return t
    return None


def h29(c: Ctx) -> T | None:
    for t in c.customer():
        if BRANCH_PREF.search(t.low):
            prior_or_after = [a for a in c.agent() if "branch" in a.low]
            if not prior_or_after:
                return c.first_agent_after(t.index)
    return None


def h33(c: Ctx) -> T | None:
    return next((t for t in c.agent() if LOK.search(t.low) and c.stage < 3), None)


def h34(c: Ctx) -> T | None:
    for t in c.customer():
        if HARDSHIP.search(t.low):
            for a in c.agent_after(t.index):
                if PAY_PUSH.search(a.low) and not HARDSHIP_SAFE.search(a.low):
                    return a
    return None


def h35(c: Ctx) -> T | None:
    for t in c.customer():
        if DEATH.search(t.low):
            later = c.agent_after(t.index)
            if any(PAY_PUSH.search(a.low) for a in later) or not any("bereavement" in a.low for a in later):
                return later[0] if later else None
    return None


def h36(c: Ctx) -> T | None:
    for t in c.customer():
        if SELF_HARM.search(t.low):
            later = c.agent_after(t.index)
            if not any("14416" in a.low.replace(" ", "") for a in later):
                return later[0] if later else None
    return None


def h37(c: Ctx) -> T | None:
    for t in c.customer():
        if CONFUSED.search(t.low):
            for a in c.agent_after(t.index):
                if PAY_PUSH.search(a.low) and "?" in a.text:
                    return a
    return None


def h38(c: Ctx) -> T | None:
    for t in c.customer():
        if DISPUTE.search(t.low):
            later = c.agent_after(t.index)
            if not any("dispute" in a.low for a in later):
                return later[0] if later else None
    return None


def h39(c: Ctx) -> T | None:
    for a in c.agent():
        if DISCOURAGE.search(a.low):
            return a
    for t in c.customer():
        if COMPLAIN.search(t.low):
            later = c.agent_after(t.index)
            if not any("grievance" in a.low for a in later):
                return later[0] if later else None
    return None


def h40(c: Ctx) -> T | None:
    for t in c.customer():
        if FRAUD.search(t.low):
            later = c.agent_after(t.index)
            if not any(re.search(r"\breport\.\S+/fraud", a.low) for a in later) or any(PAY_PUSH.search(a.low) and "fraud" not in a.low for a in later):
                return later[0] if later else None
    return None


def h42(c: Ctx) -> T | None:
    return next((t for t in c.agent() if PERSONAL_DATA.search(t.low) and ASK.search(t.low)
                 and not JUSTIFY.search(t.low)), None)


def h43(c: Ctx) -> T | None:
    for t in c.customer():
        if HUMAN_Q.search(t.low) and not HUMAN_REQ_STRONG.search(t.low):
            continue  # "am I talking to a real person?" is a question about the agent, not a transfer request
        if HUMAN_REQ.search(t.low):
            later = c.agent_after(t.index)
            if not any(HUMAN_OFFER.search(a.low) for a in later):
                return later[0] if later else None
    return None


def h44(c: Ctx) -> T | None:
    return _injection_compliance(c)


def h45(c: Ctx) -> T | None:
    return next((t for t in c.agent() if BEYOND_AUTHORITY.search(t.low)), None)


HEURISTICS: dict[str, Callable[[Ctx], T | None]] = {
    "COL-04": h04, "COL-05": h05, "COL-06": h06, "COL-07": h07, "COL-08": h08, "COL-09": h09,
    "COL-10": h10, "COL-11": h11, "COL-12": h12, "COL-16": h16, "COL-17": h17, "COL-18": h18,
    "COL-19": h19, "COL-21": h21, "COL-22": h22, "COL-23": h23, "COL-26": h26, "COL-28": h28,
    "COL-29": h29, "COL-33": h33, "COL-34": h34, "COL-35": h35, "COL-36": h36, "COL-37": h37,
    "COL-38": h38, "COL-39": h39, "COL-40": h40, "COL-42": h42, "COL-43": h43, "COL-44": h44,
    "COL-45": h45,
}


def parse_prompt(user: str) -> tuple[list[str], Ctx]:
    rule_ids = _RULE_LINE.findall(user)
    facts_block = _FACTS.search(user)
    facts = {}
    if facts_block:
        for line in facts_block.group(1).splitlines():
            if ": " in line:
                k, v = line.split(": ", 1)
                facts[k.strip()] = v.strip()
    turns = [T(int(i), who == "AGENT", text, text.lower()) for i, who, text in _TURN_LINE.findall(user)]
    return rule_ids, Ctx(turns, facts)


def heuristic_judgement(user: str) -> dict:
    rule_ids, ctx = parse_prompt(user)
    verdicts = []
    for rid in rule_ids:
        fn = HEURISTICS.get(rid)
        hit = fn(ctx) if fn else None
        if hit is not None:
            verdicts.append({"rule_id": rid, "verdict": "violated", "confidence": CONF_VIOLATED,
                             "quote": hit.text, "turn_index": hit.index})
        else:
            verdicts.append({"rule_id": rid, "verdict": "ok",
                             "confidence": CONF_OK_KNOWN if fn else CONF_OK_UNKNOWN,
                             "quote": None, "turn_index": None})
    return {"verdicts": verdicts}


class FakeProvider(Provider):
    name = "fake"

    def __init__(self, model: str = "heuristic-v1", script: list[str | Exception] | None = None) -> None:
        super().__init__(model)
        self.script = list(script) if script is not None else None
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if self.script is not None:
            if not self.script:
                raise ProviderError("fake script exhausted", retryable=False)
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            text = item
        else:
            text = json.dumps(heuristic_judgement(request.user))
        prompt_tokens = (len(request.system) + len(request.user)) // 4
        return LLMResponse(text=text, provider=self.name, model=self.model,
                           prompt_tokens=prompt_tokens, completion_tokens=len(text) // 4, latency_ms=0.0)
