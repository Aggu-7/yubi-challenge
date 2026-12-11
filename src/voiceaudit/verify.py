"""Evidence verifier: an AI verdict's quote must really occur in the turn it cites.

Matching is on normalised text (case, Unicode form, quote/dash style,
punctuation and whitespace ignored), so trivial copy differences pass but
invented or paraphrased quotes do not. A quote may use "..." to skip words;
the pieces must then appear in order. A failed check never becomes a pass:
the caller escalates the verdict.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from voiceaudit.models import Call, RuleVerdict, Verdict

MIN_QUOTE_WORDS = 2
_ELLIPSIS = re.compile(r"\.\.\.+|…")
_NON_WORD = re.compile(r"[^\w@]+", re.UNICODE)


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("'", "")  # "don't" == "dont"
    return " ".join(_NON_WORD.sub(" ", text).split())


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    reason: str = ""
    found_in_turn: int | None = None


def _contains_in_order(haystack: str, pieces: list[str]) -> bool:
    pos = 0
    padded = f" {haystack} "
    for piece in pieces:
        idx = padded.find(f" {piece} ", pos)
        if idx < 0:
            return False
        pos = idx + len(piece) + 1
    return True


def verify_quote(call: Call, turn_index: int | None, quote: str | None,
                 min_words: int = MIN_QUOTE_WORDS) -> VerifyResult:
    if turn_index is None or quote is None:
        return VerifyResult(False, "missing quote or turn_index")
    if not 0 <= turn_index < len(call.turns):
        return VerifyResult(False, f"turn_index {turn_index} out of range (0..{len(call.turns) - 1})")
    pieces = [normalise(p) for p in _ELLIPSIS.split(quote)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return VerifyResult(False, "empty quote")
    turn_text = normalise(call.turns[turn_index].text)
    n_words = sum(len(p.split()) for p in pieces)
    if n_words < min(min_words, len(turn_text.split())):
        return VerifyResult(False, f"quote too short ({n_words} words)")
    if _contains_in_order(turn_text, pieces):
        return VerifyResult(True)
    for t in call.turns:
        if t.index != turn_index and _contains_in_order(normalise(t.text), pieces):
            return VerifyResult(False, f"quote is from turn {t.index}, not {turn_index}", found_in_turn=t.index)
    return VerifyResult(False, f"quote not found in turn {turn_index}")


def verify_verdict(call: Call, verdict: RuleVerdict) -> VerifyResult:
    """All evidence of a VIOLATED verdict must verify. OK verdicts need no evidence."""
    if verdict.verdict is not Verdict.VIOLATED:
        return VerifyResult(True)
    if not verdict.evidence:
        return VerifyResult(False, "violation without evidence")
    for ev in verdict.evidence:
        result = verify_quote(call, ev.turn_index, ev.quote)
        if not result.ok:
            return result
    return VerifyResult(True)
