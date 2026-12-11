"""Filler filter: drop words that carry no policy signal, before counting tokens.

Removed:
- hesitations (um, uh, er, hmm ...), anywhere in a turn;
- immediate repeats of the same word ("haan haan haan" -> "haan");
- noise tags ([noise], [music], [crosstalk], [laughter] ...).

Never removed:
- yes/no and backchannel words (haan, ji, nahi, okay, yes, no, mm-hmm, uh-huh): they
  answer the agent's questions, and consent/refusal is policy evidence. Repeats of
  them collapse, but at least one copy stays;
- ``[inaudible]`` and unknown tags (an ASR gap is evidence that something was said);
- "like", "you know" (discourse markers, but also real words);
- numbers in any form, including repeats ("two two", "double nine", "5 5"): a repeated
  digit is part of a phone, card or account number, never a stutter;
- links, IDs, emails and names: only plain alphabetic tokens are ever touched.

Invariants (tests/test_filler.py): idempotent; never empties a turn; turn count,
order, index, speaker, timings and ASR confidence unchanged; every distinct
non-filler word of a turn survives; numbers and links unchanged, in order.
"""

from __future__ import annotations

import re

from voiceaudit.models import Call, Turn
from voiceaudit.preprocess.numbers import _EN, _HI, _REPEAT, MULTIPLIERS

HESITATIONS = frozenset({
    "um", "umm", "ummm", "uh", "uhh", "uhhh", "uhm", "er", "err", "erm", "ah", "ahh",
    "hmm", "hmmm", "hm", "mm", "mmm",
})
NOISE_TAGS = frozenset({"noise", "music", "crosstalk", "laughter", "laugh", "breath", "cough", "silence",
                        "background", "static", "beep"})
PROTECTED = frozenset({
    "haan", "han", "haa", "ha", "ji", "nahi", "nahin", "na", "okay", "ok", "yes", "yeah", "yep", "no", "nope",
    "theek", "thik", "accha", "achha", "mm-hmm", "uh-huh", "hmm-mm", "uh-uh",
})
_NUMBER_WORDS = frozenset(_EN) | frozenset(_HI) | frozenset(_REPEAT) | frozenset(MULTIPLIERS) | {"oh", "o"}

_TAG = re.compile(r"^\[([a-z _-]+)\]([.,!?;:]*)$", re.I)
_EDGE = re.compile(r"^([\"'(]*)(.*?)([.,!?;:\"')]*)$", re.S)
_WORD = re.compile(r"^[a-z]+(?:-[a-z]+)*$", re.I)
_SENTENCE_END = (".", "!", "?")


def _core(tok: str) -> tuple[str, str, str]:
    """Split a token into (leading punctuation, core, trailing punctuation)."""
    m = _EDGE.match(tok)
    return (m.group(1), m.group(2), m.group(3)) if m else ("", tok, "")


def is_filler(tok: str) -> bool:
    m = _TAG.match(tok)
    if m:
        return m.group(1).lower() in NOISE_TAGS
    lead, core, _ = _core(tok)
    return not lead and core.lower() in HESITATIONS


def _collapsible(core: str) -> bool:
    c = core.lower()
    return bool(_WORD.match(core)) and c not in _NUMBER_WORDS and c not in HESITATIONS


def filter_text(text: str) -> str:
    tokens = text.split()
    kept = [t for t in tokens if not is_filler(t)]
    out: list[str] = []
    for tok in kept:
        if out:
            p_lead, p_core, p_trail = _core(out[-1])
            lead, core, _ = _core(tok)
            if (not lead and not p_lead and _collapsible(core) and core.lower() == p_core.lower()
                    and not p_trail.endswith(_SENTENCE_END)):
                out[-1] = p_core + _core(tok)[2]  # keep the first spelling, the last punctuation
                continue
        out.append(tok)
    result = " ".join(out)
    if not re.search(r"[^\W_]", re.sub(r"\[[^\]]*\]", "", result)) and not any(
            _TAG.match(t) and not is_filler(t) for t in out):
        return " ".join(tokens)  # nothing meaningful would remain: never empty a turn
    return result


def filter_turn(turn: Turn) -> Turn:
    text = filter_text(turn.text)
    return turn if text == turn.text else turn.model_copy(update={"text": text})


def filter_call(call: Call) -> Call:
    turns = tuple(filter_turn(t) for t in call.turns)
    if all(a is b for a, b in zip(turns, call.turns)):
        return call
    return call.model_copy(update={"turns": turns})
