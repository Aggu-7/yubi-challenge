"""Router: transcript token count -> the MINIMUM layer a call starts at; chunking for very long calls.

Rule-based on purpose: there is no labelled data to train a router, and a
learned router's misroutes would fail silently. Escalation can always push a
rule higher; routing never lets a call start lower than its length allows.
"""

from __future__ import annotations

from voiceaudit.config import Routing
from voiceaudit.models import Call, Layer, Turn
from voiceaudit.preprocess.format import TokenCounter, format_turn

LADDER: tuple[Layer, ...] = (Layer.L1, Layer.L2, Layer.L3)


def start_layer(tokens: int, routing: Routing) -> Layer:
    if tokens <= routing.l1_max_tokens:
        return Layer.L1
    if tokens <= routing.l2_max_tokens:
        return Layer.L2
    return Layer.L3


def next_layer(layer: Layer) -> Layer | None:
    i = LADDER.index(layer)
    return LADDER[i + 1] if i + 1 < len(LADDER) else None


def needs_chunking(tokens: int, routing: Routing) -> bool:
    return tokens > routing.chunk_above_tokens


def chunk_turns(call: Call, counter: TokenCounter, routing: Routing) -> list[tuple[Turn, ...]]:
    """Split turns into windows of <= chunk_tokens, overlapping by chunk_overlap_turns.

    Turn indices are kept (evidence still cites global turn numbers). A single
    turn longer than the budget becomes its own chunk rather than being cut.
    """
    turns = call.turns
    sizes = [counter.count(format_turn(t)) + 1 for t in turns]
    if sum(sizes) <= routing.chunk_above_tokens:
        return [turns]
    chunks: list[tuple[Turn, ...]] = []
    start = 0
    while start < len(turns):
        end, used = start, 0
        while end < len(turns) and (end == start or used + sizes[end] <= routing.chunk_tokens):
            used += sizes[end]
            end += 1
        chunks.append(turns[start:end])
        if end >= len(turns):
            break
        start = max(end - routing.chunk_overlap_turns, start + 1)
    return chunks
