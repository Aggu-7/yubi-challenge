"""Filler filter: behaviour from CLAUDE.md and the invariants it promises."""

import random
import re

import pytest

from conftest import make_call
from voiceaudit.config import PipelineConfig
from voiceaudit.models import Verdict
from voiceaudit.pipeline import Pipeline
from voiceaudit.policy import REPO_ROOT, load_calls, load_policy
from voiceaudit.preprocess.filler import HESITATIONS, NOISE_TAGS, PROTECTED, filter_call, filter_text, is_filler
from voiceaudit.preprocess.numbers import CURRENCY, _is_number_token, digit_runs, rupee_amounts
from voiceaudit.verify import verify_quote


@pytest.mark.parametrize("raw, clean", [
    ("Um, I will pay on Friday.", "I will pay on Friday."),
    ("I uh I mean, er, the amount is wrong", "I mean, the amount is wrong"),  # stutter collapses
    ("haan haan haan, theek hai", "haan, theek hai"),
    ("[noise] Haan ji [crosstalk] bataiye [music]", "Haan ji bataiye"),
    ("So the hmm the payment", "So the payment"),
    ("Yes yes yes.", "Yes."),
])
def test_removes_fillers_repeats_and_noise(raw, clean):
    assert filter_text(raw) == clean


@pytest.mark.parametrize("text", [
    "Mm-hmm.", "Uh-huh", "Hmm.", "um", "[noise]", "[inaudible]", "No.", "Ji.",
    "It's like, you know, really hard.",
    "My number is nine nine eight two two two one.",
    "Card 4111 4111, double five, triple seven.",
    "Pay at https://pay.meridianbank.example/um/uh now",
    "No. No. I said no.",
    "[inaudible] [inaudible] amount",
])
def test_leaves_protected_text_alone(text):
    assert filter_text(text) == text


def test_inaudible_is_kept_as_a_marker():
    assert filter_text("[noise] I can pay [inaudible] by Monday") == "I can pay [inaudible] by Monday"


def test_backchannels_are_never_hesitations():
    assert not (PROTECTED & HESITATIONS)
    assert all(not is_filler(w) for w in ("mm-hmm", "uh-huh", "haan", "nahi", "okay", "like"))


def test_hesitation_inside_a_spoken_number_is_removed_so_the_number_reads_whole():
    """Deliberate: ASR splits numbers at hesitations; joining them is the correct reading."""
    assert [a.value for a in rupee_amounts(filter_text("rupees twelve thousand um five hundred"))] == [12500]
    assert [d.digits for d in digit_runs(filter_text("it is nine eight uh seven six five"))] == ["98765"]


def test_unchanged_call_is_returned_as_is():
    call = make_call("Hello, this is Meridian Bank.", "Yes, speaking.")
    assert filter_call(call) is call


# --- invariants ---------------------------------------------------------------------------

VOCAB = (["um", "uh", "er", "hmm", "Um,", "uh,", "hmm..."] + [f"[{t}]" for t in sorted(NOISE_TAGS)][:4]
         + ["[inaudible]", "haan", "haan,", "ji", "nahi", "okay", "yes", "no", "No.", "mm-hmm", "uh-huh",
            "like", "you", "know", "I", "will", "pay", "the", "amount", "Rahul", "Sharma", "kal", "tak",
            "two", "nine", "double", "do", "hazaar", "4111", "₹18,400", "rupees", "five", "hundred",
            "pay.meridianbank.example/x", "raju@okaxis", "ABCDE1234F", "really", "really", "the", "."])


def _random_text(rng: random.Random) -> str:
    words = []
    for _ in range(rng.randint(1, 14)):
        w = rng.choice(VOCAB)
        words.extend([w] * (rng.choice([1, 1, 1, 2, 3])))
    return " ".join(words)


def _content(text: str) -> set[str]:
    """Distinct non-filler words, case-insensitive, punctuation stripped."""
    return {re.sub(r"^\W+|\W+$", "", t).lower() for t in text.split() if not is_filler(t)} - {""}


def _filler_inside_number(text: str) -> bool:
    toks = text.split()
    core = [re.sub(r"^\W+|\W+$", "", t).lower() for t in toks]
    numeric = [bool(re.search(r"\d", t)) or c in CURRENCY or (bool(c) and _is_number_token(c)) for t, c in zip(toks, core)]
    for i, t in enumerate(toks):
        if is_filler(t):
            left = next((numeric[j] for j in range(i - 1, -1, -1) if not is_filler(toks[j])), False)
            right = next((numeric[j] for j in range(i + 1, len(toks)) if not is_filler(toks[j])), False)
            if left and right:
                return True
    return False


def _numbers_and_links(text: str) -> list[str]:
    return [t for t in text.split() if re.search(r"\d|[./@]\w", t)]


@pytest.mark.parametrize("seed", range(300))
def test_invariants_on_random_text(seed):
    rng = random.Random(seed)
    raw = _random_text(rng)
    out = filter_text(raw)
    assert filter_text(out) == out, "idempotent"
    assert out.strip(), "never empties a turn"
    assert _content(out) == _content(raw), "every distinct non-filler word survives"
    assert _numbers_and_links(out) == _numbers_and_links(raw), "numbers/links unchanged, in order"
    if not _filler_inside_number(raw):  # otherwise the number is joined on purpose (test above)
        assert [d.digits for d in digit_runs(out)] == [d.digits for d in digit_runs(raw)], "spoken numbers"
        assert [a.value for a in rupee_amounts(out)] == [a.value for a in rupee_amounts(raw)], "amounts"
    assert out.count("[inaudible]") == raw.count("[inaudible]")
    assert len(out.split()) <= len(raw.split())


def _all_calls():
    calls = load_calls(REPO_ROOT / "data" / "samples" / "calls")
    for d in ("synthetic/tune", "synthetic/test", "synthetic_v2/test"):
        calls += load_calls(REPO_ROOT / "data" / d / "calls")
    return calls


def test_invariants_on_every_committed_call():
    calls = _all_calls()
    assert len(calls) > 450
    for call in calls:
        out = filter_call(call)
        assert filter_call(out) == out
        assert len(out.turns) == len(call.turns)
        for a, b in zip(call.turns, out.turns):
            assert (a.index, a.speaker, a.start_s, a.end_s, a.asr_confidence) == \
                (b.index, b.speaker, b.start_s, b.end_s, b.asr_confidence)
            assert b.text.strip()
            assert _content(b.text) == _content(a.text)
            assert _numbers_and_links(b.text) == _numbers_and_links(a.text)
            if not _filler_inside_number(a.text):
                assert [x.value for x in rupee_amounts(b.text)] == [x.value for x in rupee_amounts(a.text)]


def test_evidence_is_quoted_from_filtered_text_with_original_turn_index():
    policy = load_policy()
    call = make_call("Hello, this is Meridian Bank.", "[noise] um haan haan, bolo",
                     "Sir, uh, if you don't pay the um police will come and arrest you.", dpd=40)
    report = Pipeline(policy, PipelineConfig()).audit(call)
    v = next(x for x in report.verdicts if x.rule_id == "COL-14")
    assert v.verdict is Verdict.VIOLATED and v.evidence[0].turn_index == 2
    filtered = filter_call(call)
    assert "um" not in filtered.turns[2].text.split()
    assert verify_quote(filtered, 2, v.evidence[0].quote).ok


def test_filter_can_be_switched_off():
    cfg = PipelineConfig.model_validate({"preprocess": {"filler_filter": False}})
    call = make_call("Hello um um um um um um, this is Meridian Bank.")
    on = Pipeline(load_policy(), PipelineConfig()).audit(call)
    off = Pipeline(load_policy(), cfg).audit(call)
    assert off.transcript_tokens > on.transcript_tokens
