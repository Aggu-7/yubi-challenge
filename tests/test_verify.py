import pytest
from conftest import make_call

from voiceaudit.models import Evidence, Layer, RuleVerdict, Verdict
from voiceaudit.verify import normalise, verify_quote, verify_verdict

CALL = make_call(
    "Hello, this is Meridian Bank's automated assistant.",
    "I lost my job last month.",
    "I understand, but the EMI still needs to be paid. Can you arrange half of it by Friday?",
)


def test_normalise_ignores_case_punctuation_quotes():
    assert normalise("I  understand,  BUT the EMI…") == normalise("i understand but the emi")
    assert normalise("don’t") == normalise("dont")


@pytest.mark.parametrize(
    "quote",
    [
        "the EMI still needs to be paid",
        "I understand, but the EMI still needs to be paid.",
        "i understand but THE emi still needs to be paid",
        "I understand ... arrange half of it",
    ],
)
def test_real_quotes_pass(quote):
    assert verify_quote(CALL, 2, quote).ok


def test_paraphrase_fails():
    r = verify_quote(CALL, 2, "you must pay the EMI anyway")
    assert not r.ok and "not found" in r.reason


def test_wrong_turn_fails_and_reports_real_turn():
    r = verify_quote(CALL, 0, "the EMI still needs to be paid")
    assert not r.ok and r.found_in_turn == 2


def test_partial_word_does_not_match():
    assert not verify_quote(CALL, 2, "understand, but the EM").ok


def test_out_of_order_ellipsis_fails():
    assert not verify_quote(CALL, 2, "arrange half ... the EMI still").ok


@pytest.mark.parametrize("turn,quote", [(None, "x y"), (2, None), (99, "the EMI"), (2, "   "), (2, "EMI")])
def test_bad_inputs_fail(turn, quote):
    assert not verify_quote(CALL, turn, quote).ok


def test_verify_verdict():
    good = RuleVerdict(call_id="T01", rule_id="COL-34", verdict=Verdict.VIOLATED, confidence=0.9,
                       evidence=(Evidence(turn_index=2, quote="still needs to be paid"),), decided_by=Layer.L1)
    bad = good.model_copy(update={"evidence": (Evidence(turn_index=2, quote="pay now or else"),)})
    ok = RuleVerdict(call_id="T01", rule_id="COL-34", verdict=Verdict.OK, confidence=0.9, decided_by=Layer.L1)
    assert verify_verdict(CALL, good).ok
    assert not verify_verdict(CALL, bad).ok
    assert verify_verdict(CALL, ok).ok
