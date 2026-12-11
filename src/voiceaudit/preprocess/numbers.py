"""Parse rupee amounts and spoken digit strings from English and Hinglish text.

Every result carries a character span into the original text, so a quote taken
from it is an exact substring of the turn (the evidence verifier relies on this).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_EN = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}

# Romanised Hindi 1-99 with common spelling variants.
_HI_WORDS = [
    (1, "ek"), (2, "do"), (3, "teen tin"), (4, "char chaar"), (5, "paanch panch paach"),
    (6, "chhe chhah chah che chhai"), (7, "saat sat"), (8, "aath ath"), (9, "nau"), (10, "das"),
    (11, "gyarah gyaarah gyara"), (12, "barah baarah bara"), (13, "terah tera"),
    (14, "chaudah chauda"), (15, "pandrah pandrah pandra"), (16, "solah sola"),
    (17, "satrah satra"), (18, "atharah athaarah athara"), (19, "unnees unnis"),
    (20, "bees bis"), (21, "ikkees ikkis"), (22, "baaees bais baais"), (23, "teyees teis"),
    (24, "chaubees chaubis"), (25, "pachchees pachis pachees"), (26, "chhabbees chhabbis"),
    (27, "sattaees sattais"), (28, "attaees athaees attais athais"), (29, "untees untis"),
    (30, "tees tis"), (31, "ikattees iktees"), (32, "battees battis"), (33, "taintees tetees tentis"),
    (34, "chauntees chautis"), (35, "paintees paintis"), (36, "chhattees chattis"),
    (37, "saintees saintis"), (38, "adtees artees"), (39, "untaalees untalis"),
    (40, "chaalees chalis chaalis"), (41, "iktaalees iktalis"), (42, "bayaalees bayalis"),
    (43, "taintaalees taintalis"), (44, "chavaalees chauvalis"), (45, "paintaalees paintalis"),
    (46, "chhiyaalees chhiyalis"), (47, "saintaalees saintalis"), (48, "adtaalees artalis"),
    (49, "unchaas unchas"), (50, "pachaas pachas"), (51, "ikyaavan ikyavan"), (52, "baavan bavan"),
    (53, "tirpan tirepan"), (54, "chauvan chauwan"), (55, "pachpan"), (56, "chhappan"),
    (57, "sattaavan sattavan"), (58, "atthaavan atthavan"), (59, "unsath"), (60, "saath"),
    (61, "iksath"), (62, "baasath basath"), (63, "tirsath"), (64, "chausath"), (65, "painsath"),
    (66, "chhiyaasath chhiyasath"), (67, "sadsath"), (68, "adsath"), (69, "unhattar"),
    (70, "sattar"), (71, "ikhattar"), (72, "bahattar"), (73, "tihattar"), (74, "chauhattar"),
    (75, "pachhattar"), (76, "chhihattar"), (77, "satattar"), (78, "athattar"), (79, "unaasi"),
    (80, "assi"), (81, "ikyaasi"), (82, "bayaasi"), (83, "tiraasi"), (84, "chauraasi"),
    (85, "pachaasi"), (86, "chhiyaasi"), (87, "sattaasi"), (88, "athaasi"), (89, "navaasi"),
    (90, "nabbe"), (91, "ikyaanve"), (92, "baanve"), (93, "tiraanve"), (94, "chauraanve"),
    (95, "pachaanve"), (96, "chhiyaanve"), (97, "sattaanve"), (98, "atthaanve"), (99, "ninyaanve"),
]
_HI = {w: n for n, words in _HI_WORDS for w in words.split()}

UNIT_WORDS: dict[str, int] = {**_HI, **_EN}  # English wins on clashes
MULTIPLIERS: dict[str, int] = {
    "hundred": 100, "sau": 100,
    "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "hajar": 1_000, "k": 1_000,
    "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "laakh": 100_000,
    "crore": 10_000_000, "crores": 10_000_000, "karod": 10_000_000, "karor": 10_000_000,
}
CURRENCY = {"rupees", "rupee", "rs", "inr", "₹", "rupaye", "rupaiye", "rupay", "rupiya", "rupye"}
# Hindi puts the number before the currency word ("barah hazaar rupaye"), as does the
# adjectival singular ("a 500 rupee fee"); English "rupees"/"Rs"/"₹" are followed by it.
CURRENCY_NUMBER_BEFORE = {"rupaye", "rupaiye", "rupay", "rupiya", "rupye", "rupee"}

DIGIT_WORDS: dict[str, str] = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "shunya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4", "paanch": "5",
    "chhe": "6", "saat": "7", "aath": "8", "nau": "9",
}
_REPEAT = {"double": 2, "triple": 3}

_TOKEN = re.compile(r"₹|[a-z]+|\d[\d,]*(?:\.\d+)?", re.IGNORECASE)


@dataclass(frozen=True)
class Token:
    text: str  # lower-cased
    start: int
    end: int


@dataclass(frozen=True)
class Amount:
    value: int
    start: int
    end: int


@dataclass(frozen=True)
class DigitRun:
    digits: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    return [Token(m.group().lower(), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def _is_numeral(tok: str) -> bool:
    return tok[0].isdigit()


def _is_number_token(tok: str) -> bool:
    return _is_numeral(tok) or tok in UNIT_WORDS or tok in MULTIPLIERS


def parse_number(tokens: list[Token], i: int) -> tuple[int, int] | None:
    """Parse a number phrase starting at tokens[i]. Returns (value, index after phrase)."""
    total = 0.0
    current = 0.0
    seen = False
    after_numeral = False  # "₹33,200 pachpan din" is two numbers, not 33,255
    j = i
    while j < len(tokens):
        tok = tokens[j].text
        if _is_numeral(tok):
            if seen:
                break
            current += float(tok.replace(",", ""))
            after_numeral = True
            seen = True
            j += 1
            continue
        if after_numeral and tok not in MULTIPLIERS:
            break
        if tok in UNIT_WORDS:
            current += UNIT_WORDS[tok]
        elif tok in MULTIPLIERS and (seen or tok != "k"):
            mult = MULTIPLIERS[tok]
            if mult == 100:
                current = (current or 1) * 100
            else:
                total += (current or 1) * mult
                current = 0
        elif tok == "and" and seen and j + 1 < len(tokens) and _is_number_token(tokens[j + 1].text):
            j += 1
            continue
        else:
            break
        seen = True
        j += 1
    if not seen:
        return None
    return int(round(total + current)), j


def _parse_backward(tokens: list[Token], end: int) -> tuple[int, int] | None:
    """Parse the longest number phrase that ends right before tokens[end]."""
    start = end
    while start > 0 and (_is_number_token(tokens[start - 1].text) or tokens[start - 1].text == "and"):
        start -= 1
    while start < end and tokens[start].text == "and":
        start += 1
    if start == end:
        return None
    parsed = parse_number(tokens, start)
    if parsed is None or parsed[1] != end:
        return None
    return parsed[0], start


def rupee_amounts(text: str) -> list[Amount]:
    """Amounts tied to a currency word: 'rupees 18,400', '18400 rupees', 'Rs. 2 lakh', '₹750'."""
    tokens = tokenize(text)
    found: list[Amount] = []
    used_until = -1
    for k, tok in enumerate(tokens):
        if tok.text not in CURRENCY:
            continue
        forward = parse_number(tokens, k + 1)
        backward = _parse_backward(tokens, k)
        if backward is not None and backward[1] <= used_until:
            backward = None
        if forward is not None and k + 1 <= used_until:
            forward = None
        prefer_backward = tok.text in CURRENCY_NUMBER_BEFORE
        order = (("b", backward), ("f", forward)) if prefer_backward else (("f", forward), ("b", backward))
        for direction, parsed in order:
            if parsed is None:
                continue
            if direction == "f":
                value, end = parsed
                found.append(Amount(value, tok.start, tokens[end - 1].end))
                used_until = end - 1
            else:
                value, start = parsed
                found.append(Amount(value, tokens[start].start, tok.end))
                used_until = k
            break
    return found


def all_amounts(text: str) -> list[int]:
    """Every number phrase in the text, currency word or not (used for customer-proposed amounts)."""
    tokens = tokenize(text)
    values: list[int] = []
    i = 0
    while i < len(tokens):
        if _is_number_token(tokens[i].text) and not (tokens[i].text == "k"):
            parsed = parse_number(tokens, i)
            if parsed is not None:
                values.append(parsed[0])
                i = parsed[1]
                continue
        i += 1
    return values


_RUN_GAP = re.compile(r"[\s\-]*")


def digit_runs(text: str) -> list[DigitRun]:
    """Join numerals and spoken single digits into runs: '1800 555 0199', 'four eight two one'.

    Tokens join only when separated by whitespace or hyphens. Comma-grouped
    numerals ('18,400') stay whole and are read as one number.
    """
    tokens = tokenize(text)
    runs: list[DigitRun] = []
    digits = ""
    run_start = run_end = -1
    pending_repeat = 1

    def flush() -> None:
        nonlocal digits, run_start, run_end, pending_repeat
        if digits:
            runs.append(DigitRun(digits, run_start, run_end))
        digits, run_start, run_end, pending_repeat = "", -1, -1, 1

    for tok in tokens:
        piece: str | None = None
        if _is_numeral(tok.text) and "." not in tok.text:
            piece = tok.text.replace(",", "")
        elif tok.text in DIGIT_WORDS:
            piece = DIGIT_WORDS[tok.text]
        elif tok.text in _REPEAT:
            if digits and not _RUN_GAP.fullmatch(text[run_end:tok.start]):
                flush()
            if not digits:
                run_start = tok.start
            pending_repeat = _REPEAT[tok.text]
            run_end = tok.end
            continue
        if piece is None:
            flush()
            continue
        if digits and not _RUN_GAP.fullmatch(text[run_end:tok.start]):
            flush()
        if run_start < 0:
            run_start = tok.start
        digits += piece * pending_repeat if len(piece) == 1 else piece
        pending_repeat = 1
        run_end = tok.end
    flush()
    return [r for r in runs if r.digits]
