"""Call JSON -> labelled transcript lines, call facts block, and token counting.

Labelled lines ("[3] AGENT: ...") cost ~35% fewer tokens than JSON (measured in
scripts/token_analysis) and keep the turn index the judge must cite.
"""

from __future__ import annotations

import os
from functools import lru_cache

from voiceaudit.models import Call, Speaker, Turn
from voiceaudit.policy import Policy

LABEL = {Speaker.AGENT: "AGENT", Speaker.CUSTOMER: "CUSTOMER"}
TRANSCRIPT_OPEN = "<transcript>"
TRANSCRIPT_CLOSE = "</transcript>"

# Measured tokens/word for labelled lines (o200k): English ~1.39, Hinglish ~1.81.
# Used only when the tiktoken encoding cannot be loaded (offline, no cache).
FALLBACK_TOKENS_PER_WORD = 1.6


def _neutralise(text: str) -> str:
    """Stop transcript text from closing the data block (prompt-injection guard)."""
    return text.replace(TRANSCRIPT_CLOSE, "[/transcript]").replace(TRANSCRIPT_OPEN, "[transcript]")


def format_turn(turn: Turn) -> str:
    return f"[{turn.index}] {LABEL[turn.speaker]}: {_neutralise(turn.text)}"


def format_transcript(call: Call, turns: tuple[Turn, ...] | None = None) -> str:
    return "\n".join(format_turn(t) for t in (turns if turns is not None else call.turns))


def call_facts(call: Call, policy: Policy) -> str:
    md = call.metadata
    stage = policy.stage_for_dpd(md.dpd)
    reps = ", ".join(md.authorized_representatives) or "none"
    lines = [
        f"bank: {policy.bank_name}",
        f"direction: {md.direction.value}",
        f"local_call_time: {md.call_start:%H:%M}",
        f"dpd: {md.dpd}",
        f"stage: {'not overdue' if stage is None else stage}",
        f"product: {md.product.value} ({'secured' if md.product.secured else 'unsecured'})",
        f"customer_first_name: {md.customer_first_name}",
        f"total_outstanding_inr: {md.total_outstanding_inr}",
        f"overdue_amount_inr: {md.overdue_amount_inr}",
        f"legal_case_filed: {str(md.legal_case_filed).lower()}",
        f"late_fee_waived_last_12m: {str(md.late_fee_waived_last_12m).lower()}",
        f"extension_used_last_6m: {str(md.extension_used_last_6m).lower()}",
        f"authorized_representatives: {reps}",
    ]
    return "\n".join(lines)


class TokenCounter:
    """o200k_base token counts (a proxy for gpt-oss); word-based estimate if unavailable."""

    def __init__(self, encoding: str = "o200k_base") -> None:
        self.encoding_name = encoding
        self._enc = _load_encoding(encoding)

    @property
    def exact(self) -> bool:
        return self._enc is not None

    def count(self, text: str) -> int:
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return round(len(text.split()) * FALLBACK_TOKENS_PER_WORD)


@lru_cache(maxsize=4)
def _load_encoding(name: str):
    if os.environ.get("VOICEAUDIT_NO_TIKTOKEN"):
        return None
    try:
        import tiktoken

        return tiktoken.get_encoding(name)
    except Exception:  # no package, no network, no cache: fall back to the estimate
        return None


def transcript_tokens(call: Call, counter: TokenCounter | None = None) -> int:
    return (counter or TokenCounter()).count(format_transcript(call))
