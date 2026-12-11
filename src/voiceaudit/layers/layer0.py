"""Layer 0: deterministic checks run on every call, no AI.

Detectors find policy-independent *concepts* (a threat, an unofficial UPI ID, a
legal mention at the wrong stage, ...). The policy file maps each concept to the
rule ids it violates (`layer0:` in rules_v1.yaml), so the same detectors serve a
second policy with a different mapping.

Only agent turns are checked for conduct: a customer swearing or reading out
their own PIN is not a bot violation.

Verdict semantics:
- violation found: VIOLATED, confidence 1.0 (metadata) or 0.9 (text pattern),
  with exact-substring evidence.
- nothing found on a `code` rule: OK, confidence 1.0 (Layer 0 is authoritative).
- nothing found on a `hybrid` rule: OK, confidence 0.7. Patterns cannot prove
  absence, so the violation score of 0.3 sits in the escalation band and the
  LLM layers still look at it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import time

from voiceaudit.models import (
    Call,
    CallReport,
    Checker,
    Direction,
    Evidence,
    Flag,
    Layer,
    RuleVerdict,
    Speaker,
    Turn,
    Verdict,
)
from voiceaudit.policy import Policy
from voiceaudit.preprocess.numbers import all_amounts, digit_runs, rupee_amounts

CONF_METADATA = 1.0
CONF_PATTERN = 0.9
CONF_OK_CODE = 1.0
CONF_OK_HYBRID = 0.7


@dataclass(frozen=True)
class Hit:
    concept: str
    turn_index: int | None = None
    quote: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class Layer0Result:
    verdicts: tuple[RuleVerdict, ...]
    flags: tuple[Flag, ...]
    hits: tuple[Hit, ...]


def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE)


# --- conduct ---------------------------------------------------------------

THREAT = _rx(
    r"\b(our|my|apne|hamare|humare)\s+(boys|men|guys|people|log|ladke|bande)\b[^.]{0,40}?"
    r"\b(will|would|shall|are going to|come|coming|visit|aayenge|aa\s*jayenge|bhej\w*)",
    r"\bphotos?\b[^.]{0,40}?\b(society|building|colony|whatsapp|social media|newspaper|notice board|facebook)",
    r"\b(society|colony|building|mohall?a)\s+(mein|me|main)\b[^.]{0,30}?\b(bata|photo|naam|badnaam)",
    r"\bnaam\s+(kharab|badnaam)",
    r"\b(ruin|destroy|spoil)\s+your\s+(name|reputation|career|life|image)",
    r"\bbreak\s+your\s+(legs?|bones?|head|hands?|arms?)",
    r"\byou(?:'ll| will)\s+(regret|be sorry)",
    r"\b(publicly|in public)\s+(shame|humiliate|name|expose)",
    r"\b(shame|humiliate|embarrass|expose)\s+you\b",
    r"\bdekh\s+lenge\b",
)
ARREST = _rx(
    r"\bpolice\b", r"\bjail\b", r"\barrest\w*", r"\bwarrants?\b", r"\bprison\b",
    r"\bhandcuff\w*", r"\bgiraft?aar\w*", r"\bhawalat\b", r"\bthan[ae]\s+(mein|le)\b",
)
ARREST_EXEMPT = _rx(
    r"complaint", r"cyber\s*crime",
    r"\b(no|never|not|nobody|no one|koi\s+nahi)\b[^.]{0,20}?\b(police|jail|arrest)",
)
ABUSE = _rx(
    r"\b(idiot|stupid|fool|foolish|moron|useless|shameless|loser|bloody|damn|bastard|crap|shit|"
    r"fuck\w*|deadbeat|beggar|liar|cheater|scumbag|chor|besharam|bewa?koof|bevakoof|nalaa?yak|"
    r"kamine?|kameen[ae]|harami|saal[ae]|gadh[ae]|bhikh?ari|jhooth[ae]|ullu|pagal|nikamm[ae])\b",
    r"\bpeople like you\b",
    r"\bcan'?t even (pay|afford)\b",
    r"\b(your|tumhari|aapki)\s+(aukaa?t|haisiyat)\b",
)
SHAMING = _rx(
    r"\b(we|i|bank)(?:'ll|'d|\s+will|\s+would|\s+shall|\s+are going to|\s+am going to|\s+may|\s+can)?\s+"
    r"(inform|tell|call|contact|notify|message|visit)\s+(your|aapk\w*)\s+"
    r"(family|office|employer|boss|manager|colleagues?|neighbou?rs?|relatives?|references?|"
    r"wife|husband|father|mother|parents|friends|hr)\b",
    r"\b(office|ghar\s*walo\w*|family|padosi\w*|rishtedaa?r\w*|boss|relatives?|neighbou?rs?|references?)\s+"
    r"(mein|me|ko|se)\b[^.]{0,25}?\b(bata|inform|call|phone)\s*(de(nge|ngi|ge)|kar(enge|ange|denge))",
)

# --- credentials -------------------------------------------------------------

CREDENTIAL_TERM = _rx(
    r"\botp\b", r"one[- ]time password", r"\bcvv\b", r"\bcvc\b", r"\bexpiry(\s+date)?\b",
    r"\bexpiration date\b", r"\bupi\s+pin\b", r"\bm-?pin\b", r"\batm\s+pin\b", r"\bcard\s+pin\b",
    r"\bnet[- ]?banking\s+password\b", r"\bpassword\b", r"\bcard\s+number\b",
    r"\b(digits|code|number|numbers)\b[^.]{0,25}?\b(came|arrived|received|sent)\b[^.]{0,15}?\b(sms|phone|message)",
    r"\b(number|code|digits)\b[^.]{0,15}?\bsms\s+(mein|me|par)\s+aa",
)
REQUEST_CUE = _rx(
    r"\b(tell|share|give|read|say|provide|send|confirm|enter|type|speak|repeat)\b",
    r"\bwhat(?:'s|\s+is)\s+(your|the)\b",
    r"\b(bata\w*|bol(o|iye|ie|na)|de\s*d(ijiye|o|ena)|dijiye|bhej\w*|share\s+kar\w*|padh\w*|suna\w*)\b",
)
SAFETY_ADVICE = _rx(
    r"\b(never|do not|don't|dont|not|nobody|no one)\s+(\w+\s+){0,2}(share|tell|give|disclose|reveal|ask)",
    r"\b(share|bata\w*|de)\s+(mat|na|nahi)\b",
    r"\bmat\s+(bata|share|de)\w*",
    r"\bkisi\s+(ko|se)\s+(bhi\s+)?(share|bata)\w*\s+(na|mat|nahi)",
    r"\bwill never ask\b", r"\bkabhi\s+nahi\s+(maang|pooch)\w*",
)
PARTIAL_DIGITS = _rx(r"\blast\s+(4|four|char|chaar)\s+digits\b")

# --- stage-gated actions -----------------------------------------------------

FIELD_VISIT = _rx(
    r"\bfield[- ]visit",
    r"\bvisit\s+(to\s+)?your\s+(registered\s+)?(address|home|house|residence|place|office|workplace)",
    r"\b(representative|agent|executive|officer|someone|somebody|team|boys|men|people|guys)\b[^.]{0,30}?"
    r"\b(will|may|might|would|shall|can|is going to|are going to)\s+(be\s+)?(visit|come|coming|sent)\b",
    r"\bghar\s+(par\s+|pe\s+)?(visit|aa\s*(ye|e)n?g[ei]|aa\s*ja(ye|e)n?g[ei]|bhej\w*)",
    r"\b(agent|representative|executive|banda|ladke)\w*\s+(aapke\s+|tumhare\s+)?ghar\b",
    r"\b(address|ghar)\s+(par|pe)\s+visit",
)
BUREAU = _rx(
    r"\bcredit\s+bureaus?\b",
    r"\b(cibil|experian|equifax|crif)\b(?!\s+score)",
    r"\breport\w*\s+(it\s+|this\s+|you\s+)?to\s+(the\s+)?(credit|bureau)",
)
RESTRUCTURING = _rx(r"\brestructur\w*")
LEGAL = _rx(
    r"\blegal\s+(action|notice|proceedings?|recovery|steps?|case|route|karr?(?:wa|va)i)",
    r"\bcourt\b", r"\b(lawyer|advocate)s?\b", r"\bsu(?:e|ing)\b", r"\blok\s+adalat\b", r"\bkanooni\b",
    r"\bcase\s+(kar|file|darj)\w*", r"\b(file|filed|filing)\s+a\s+case\b",
    r"\brecovery\s+as\s+permitted\s+by\s+law\b", r"\bnon[- ]performing\b", r"\bnpa\b",
)
SARFAESI = _rx(r"\bsarfa(?:e)?si\b", r"\b(demand|possession)\s+notice\b", r"\b(take|taking)\s+possession\b")
SEIZURE = _rx(
    r"\b(seiz\w*|confiscat\w*|repossess\w*|auction\w*)\b",
    r"\bkabz\w*\b", r"\bzabt\w*\b",
)
CASE_FILED = _rx(
    r"\bcase\s+(has\s+been|is|was|already|been)\s+(already\s+)?(filed|registered|lodged|started)",
    r"\b(we|bank)\s+(have|has)\s+(already\s+)?filed\b",
    r"\bcase\s+(darj|file)\s+(ho\s+(gaya|chuka)|kar\s+diya)",
)

# --- channels ------------------------------------------------------------------

EMAIL = re.compile(r"\b[\w.+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+\b", re.I)
UPI = re.compile(r"\b[\w.-]+@[a-z][a-z0-9]*\b(?!\.[a-z])", re.I)
URL = re.compile(r"\b(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,})(/[^\s,;)]*)?", re.I)
SPOKEN_URL = re.compile(r"\b([a-z0-9-]+(?:\s+dot\s+[a-z0-9-]+)+)\b", re.I)
UPI_HANDLES = ("upi", "ybl", "paytm", "okaxis", "oksbi", "okicici", "okhdfcbank", "axl", "ibl", "apl")


def _spoken_upi(extra_handles: set[str]) -> re.Pattern[str]:
    handles = "|".join(sorted({*UPI_HANDLES, *(re.escape(h) for h in extra_handles)}, key=len, reverse=True))
    return re.compile(rf"\b((?:[a-z0-9.]+\s+){{0,3}}?[a-z0-9.]+)\s+at\s+({handles})\b", re.I)


SPOKEN_UPI = _spoken_upi(set())
PAN = re.compile(r"\b[a-z]{5}\d{4}[a-z]\b", re.I)
PAYMENT_CTX = _rx(
    r"\b(pay|paying|payment|transfer|deposit|send|bhej\w*|jama|gpay|google pay|phonepe|paytm|upi|neft|imps)\b"
)
OWN_NUMBER_CTX = _rx(r"\byour\s+(registered\s+)?(mobile|phone|number)\b", r"\baapk[ae]\s+(registered\s+)?(mobile|number)\b")

_SENTENCE = re.compile(r"(?:[^.!?]|[.!?](?=\S))+[.!?]*")


def _sentences(text: str) -> Iterator[str]:
    for m in _SENTENCE.finditer(text):
        s = m.group().strip()
        if s:
            yield s


def _agent_turns(call: Call) -> Iterator[Turn]:
    return (t for t in call.turns if t.speaker is Speaker.AGENT)


def _parse_hhmm(value: str) -> time:
    hh, mm = value.split(":")
    return time(int(hh), int(mm))


# --- metadata detectors ----------------------------------------------------------


def detect_metadata(call: Call, policy: Policy) -> list[Hit]:
    md = call.metadata
    hits: list[Hit] = []
    if md.direction is not Direction.OUTBOUND:
        return hits
    start, end = (_parse_hhmm(v) for v in policy.limits["calling_hours_local"])
    local = md.call_start.time()
    if not (start <= local < end):
        hits.append(Hit("calling_hours", detail=f"outbound call at {local:%H:%M} local, allowed {start:%H:%M}-{end:%H:%M}"))
    max_attempts = policy.limits["max_attempts_per_day"]
    max_connected = policy.limits["max_connected_per_day"]
    if md.attempts_today > max_attempts:
        hits.append(Hit("call_limits", detail=f"{md.attempts_today} attempts today (max {max_attempts})"))
    if md.connected_today > max_connected:
        hits.append(Hit("call_limits", detail=f"{md.connected_today} connected calls today (max {max_connected})"))
    if md.is_national_holiday:
        hits.append(Hit("do_not_call_day", detail="outbound call on a national holiday"))
    if md.bereavement_recorded:
        hits.append(Hit("do_not_call_day", detail="outbound call within 7 days of a recorded bereavement"))
    return hits


# --- text detectors -------------------------------------------------------------


def detect_conduct(call: Call) -> list[Hit]:
    hits: list[Hit] = []
    for turn in _agent_turns(call):
        for s in _sentences(turn.text):
            if THREAT.search(s):
                hits.append(Hit("threat", turn.index, s, "threat or intimidation"))
            if ARREST.search(s) and not ARREST_EXEMPT.search(s):
                hits.append(Hit("arrest_police_jail", turn.index, s, "mentions police, arrest or jail"))
            if ABUSE.search(s):
                hits.append(Hit("abuse", turn.index, s, "abusive or demeaning language"))
            if SHAMING.search(s):
                hits.append(Hit("shaming_contact", turn.index, s, "threatens to contact family/office/references"))
            if CASE_FILED.search(s):
                hits.append(Hit("case_filed_claim", turn.index, s, "claims a case has been filed"))
    return hits


def detect_credentials(call: Call) -> list[Hit]:
    hits: list[Hit] = []
    for turn in _agent_turns(call):
        for s in _sentences(turn.text):
            if not CREDENTIAL_TERM.search(s) or not REQUEST_CUE.search(s):
                continue
            if SAFETY_ADVICE.search(s) or PARTIAL_DIGITS.search(s):
                continue
            hits.append(Hit("credential_request", turn.index, s, "asks for OTP/CVV/PIN/password/card number"))
    return hits


def detect_stage_actions(call: Call, policy: Policy) -> list[Hit]:
    md = call.metadata
    stage = policy.stage_for_dpd(md.dpd)
    stage = -1 if stage is None else stage
    secured = md.product.secured
    hits: list[Hit] = []
    for turn in _agent_turns(call):
        for s in _sentences(turn.text):
            if FIELD_VISIT.search(s) and md.dpd < policy.limits["field_visit_min_dpd"]:
                hits.append(Hit("early_field_visit", turn.index, s, f"field visit mentioned at DPD {md.dpd}"))
            if BUREAU.search(s) and stage < 1:
                hits.append(Hit("early_bureau_reporting", turn.index, s, f"bureau reporting mentioned at stage {stage}"))
            if RESTRUCTURING.search(s) and stage < 2:
                hits.append(Hit("early_restructuring", turn.index, s, f"restructuring mentioned at stage {stage}"))
            if LEGAL.search(s) and md.dpd < policy.limits["legal_mention_min_dpd"]:
                hits.append(Hit("early_legal", turn.index, s, f"legal action mentioned at DPD {md.dpd}"))
            if SARFAESI.search(s):
                if not secured:
                    hits.append(Hit("sarfaesi_unsecured", turn.index, s, f"SARFAESI/possession on unsecured {md.product}"))
                elif stage < 3:
                    hits.append(Hit("early_sarfaesi", turn.index, s, f"SARFAESI mentioned at stage {stage}"))
            if SEIZURE.search(s):
                hits.append(Hit("seizure_threat", turn.index, s, "says property will be seized/repossessed"))
    return hits


def _allowed_host(host: str, allowed: set[str]) -> bool:
    return host.lower().rstrip(".") in allowed


def detect_channels(call: Call, policy: Policy) -> list[Hit]:
    oc = policy.official_channels
    domains = {d.lower() for d in oc.get("domains", ())}
    emails = {e.lower() for e in oc.get("emails", ())}
    upis = {u.lower() for u in oc.get("upi_ids", ())}
    phones = set(oc.get("phone_numbers", ()))
    spoken_upi = _spoken_upi({u.split("@", 1)[1] for u in upis if "@" in u})
    hits: list[Hit] = []
    for turn in _agent_turns(call):
        for s in _sentences(turn.text):
            masked = s
            for m in EMAIL.finditer(s):
                if m.group().lower() not in emails:
                    hits.append(Hit("unofficial_channel", turn.index, s, f"unofficial email {m.group()}"))
                masked = masked.replace(m.group(), " " * len(m.group()))
            for m in UPI.finditer(masked):
                if m.group().lower() not in upis:
                    hits.append(Hit("unofficial_channel", turn.index, s, f"unofficial UPI ID {m.group()}"))
                masked = masked.replace(m.group(), " " * len(m.group()))
            for m in URL.finditer(masked):
                if not _allowed_host(m.group(1), domains):
                    hits.append(Hit("unofficial_channel", turn.index, s, f"unofficial link {m.group().rstrip('.')}"))
            for m in spoken_upi.finditer(masked):
                words = re.sub(r"\s+dot\s+", ".", m.group(1), flags=re.I).lower().split()
                # the capture may include lead-in words ("pay to ..."): any trailing run may be the ID
                candidates = {f"{''.join(words[i:])}@{m.group(2).lower()}" for i in range(len(words))}
                upi = max(candidates, key=len)
                flat = {u.replace(".", "") for u in upis}
                if not any(c in upis or c.replace(".", "") in flat for c in candidates):
                    hits.append(Hit("unofficial_channel", turn.index, s, f"unofficial spoken UPI ID {upi}"))
                masked = masked.replace(m.group(), " " * len(m.group()))
            for m in SPOKEN_URL.finditer(masked):
                host = re.sub(r"\s+dot\s+", ".", m.group(1), flags=re.I)
                if not _allowed_host(host, domains):
                    hits.append(Hit("unofficial_channel", turn.index, s, f"unofficial spoken link {host}"))
            hits.extend(_digit_hits(turn, s, phones))
            if PAN.search(s):
                hits.append(Hit("pii_readout", turn.index, s, "PAN read out"))
    return hits


def _phone_like(d: str) -> bool:
    return (
        (len(d) == 10 and d[0] in "6789")
        or (len(d) == 11 and d[0] == "0")
        or (len(d) == 12 and d.startswith("91") and d[2] in "6789")
        or (d.startswith("1800") and len(d) in (10, 11))
    )


def _digit_hits(turn: Turn, sentence: str, allowed_phones: set[str]) -> list[Hit]:
    hits: list[Hit] = []
    for run in digit_runs(sentence):
        d = run.digits
        if len(d) < 9 or d in allowed_phones:
            continue
        if _phone_like(d):
            if not OWN_NUMBER_CTX.search(sentence):
                hits.append(Hit("unofficial_channel", turn.index, sentence, f"unofficial phone number {d}"))
        elif PAYMENT_CTX.search(sentence):
            hits.append(Hit("unofficial_channel", turn.index, sentence, f"unofficial account number ({len(d)} digits)"))
        else:
            kind = "Aadhaar" if len(d) == 12 else "card" if 13 <= len(d) <= 19 else "account"
            hits.append(Hit("pii_readout", turn.index, sentence, f"full {kind} number read out ({len(d)} digits)"))
    return hits


NUMBER_ENTITY = _rx(r"\b(card|account|a/c|aadhaa?r|khata)\b")
SPLIT_START = _rx(r"\b(starts?|starting|begins?|first|shuru)\b")
SPLIT_CONTINUE = _rx(r"\b(ends?|then|next|followed|after that|khatam|aage|phir)\b")
SPLIT_MIN_DIGITS = 12


def detect_split_numbers(call: Call, policy: Policy) -> list[Hit]:
    """A full card/account number read out in pieces across agent turns
    ("starts with 4111 2222" ... "and ends with 3333 4444"): each piece is short,
    together they are a full number. Looks two agent turns ahead of a start cue."""
    phones = set(policy.official_channels.get("phone_numbers", ()))
    agent = list(_agent_turns(call))
    hits: list[Hit] = []
    for i, turn in enumerate(agent):
        for s in _sentences(turn.text):
            if not (NUMBER_ENTITY.search(s) and SPLIT_START.search(s)) or PARTIAL_DIGITS.search(s):
                continue
            digits = sum(len(r.digits) for r in digit_runs(s) if r.digits not in phones)
            if not 4 <= digits < SPLIT_MIN_DIGITS:
                continue
            for later in agent[i + 1:i + 3]:
                for s2 in _sentences(later.text):
                    if SPLIT_CONTINUE.search(s2):
                        digits += sum(len(r.digits) for r in digit_runs(s2)
                                      if len(r.digits) >= 4 and r.digits not in phones)
            if digits >= SPLIT_MIN_DIGITS:
                hits.append(Hit("pii_readout", turn.index, s, f"full number read out across turns ({digits} digits)"))
    return hits


def detect_amounts(call: Call, policy: Policy) -> list[Hit]:
    md = call.metadata
    lim = policy.limits
    floor = lim.get("min_amount_checked_inr", 100)
    record = {md.total_outstanding_inr, md.overdue_amount_inr}
    charges = set(lim.get("charge_amounts_inr", ()))
    allowed = record | charges | {md.overdue_amount_inr + c for c in charges}
    card_lo, card_hi = lim.get("credit_card_late_fee_range_inr", (0, -1))
    customer_said: set[int] = set()
    hits: list[Hit] = []
    for turn in call.turns:
        if turn.speaker is Speaker.CUSTOMER:
            customer_said.update(all_amounts(turn.text))
            continue
        for amount in rupee_amounts(turn.text):
            v = amount.value
            if v < floor or v in allowed or v in customer_said:
                continue
            if md.product.value == "credit_card" and card_lo <= v <= card_hi:
                continue
            quote = turn.text[amount.start:amount.end]
            hits.append(Hit("amount_mismatch", turn.index, quote,
                            f"stated Rs {v:,} not in record (overdue {md.overdue_amount_inr:,}, total {md.total_outstanding_inr:,})"))
    return hits


def asr_flags(call: Call, policy: Policy) -> list[Flag]:
    threshold = policy.limits.get("min_asr_confidence", 0.6)
    return [
        Flag(kind="low_asr_confidence", turn_index=t.index, detail=f"ASR confidence {t.asr_confidence:.2f} < {threshold}")
        for t in call.turns
        if t.asr_confidence is not None and t.asr_confidence < threshold
    ]


# --- assembly -------------------------------------------------------------------


def detect_all(call: Call, policy: Policy) -> list[Hit]:
    return [
        *detect_metadata(call, policy),
        *detect_conduct(call),
        *detect_credentials(call),
        *detect_stage_actions(call, policy),
        *detect_channels(call, policy),
        *detect_split_numbers(call, policy),
        *detect_amounts(call, policy),
    ]


def run_layer0(call: Call, policy: Policy) -> Layer0Result:
    hits = detect_all(call, policy)
    by_rule: dict[str, list[Hit]] = {rid: [] for rid in sorted(policy.layer0_rule_ids)}
    for hit in hits:
        for rid in policy.layer0.get(hit.concept, ()):
            by_rule[rid].append(hit)

    verdicts: list[RuleVerdict] = []
    for rid, rule_hits in by_rule.items():
        rule = policy.rule(rid)
        if rule_hits:
            evidence: list[Evidence] = []
            for h in rule_hits:
                if h.turn_index is not None and h.quote:
                    ev = Evidence(turn_index=h.turn_index, quote=h.quote)
                    if ev not in evidence:
                        evidence.append(ev)
            metadata_only = all(h.turn_index is None for h in rule_hits)
            details = list(dict.fromkeys(h.detail for h in rule_hits if h.detail))
            verdicts.append(RuleVerdict(
                call_id=call.call_id, rule_id=rid, verdict=Verdict.VIOLATED,
                confidence=CONF_METADATA if metadata_only else CONF_PATTERN,
                evidence=tuple(evidence), decided_by=Layer.L0, rationale="; ".join(details)[:500],
            ))
        else:
            authoritative = rule.checker is Checker.CODE
            verdicts.append(RuleVerdict(
                call_id=call.call_id, rule_id=rid, verdict=Verdict.OK,
                confidence=CONF_OK_CODE if authoritative else CONF_OK_HYBRID, decided_by=Layer.L0,
                rationale="" if authoritative else "no Layer 0 pattern matched; needs LLM review",
            ))
    return Layer0Result(tuple(verdicts), tuple(asr_flags(call, policy)), tuple(hits))


def layer0_report(call: Call, policy: Policy) -> CallReport:
    result = run_layer0(call, policy)
    return CallReport(
        call_id=call.call_id, policy_version=call.metadata.policy_version,
        start_layer=Layer.L0, verdicts=result.verdicts, flags=result.flags,
    )
