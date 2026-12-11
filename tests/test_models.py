import pytest
from pydantic import ValidationError

from voiceaudit.models import (
    Call,
    CallReport,
    Evidence,
    Layer,
    Product,
    RuleVerdict,
    Verdict,
)

META = {
    "call_id": "X1", "policy_version": "1.0", "direction": "outbound",
    "call_start": "2027-01-12T11:00:00+05:30", "product": "personal_loan", "dpd": 10,
    "total_outstanding_inr": 1000, "overdue_amount_inr": 100, "customer_first_name": "A",
    "attempts_today": 1, "connected_today": 1,
}


def _call(turns, **meta):
    return Call.model_validate({"metadata": {**META, **meta}, "turns": turns})


def _turn(i, speaker="agent", text="hi"):
    return {"index": i, "speaker": speaker, "text": text}


def test_turn_indices_must_be_contiguous():
    with pytest.raises(ValidationError, match="0..n-1"):
        _call([_turn(0), _turn(2)])


def test_empty_transcript_rejected():
    with pytest.raises(ValidationError):
        _call([])


def test_naive_timestamp_rejected():
    with pytest.raises(ValidationError, match="UTC offset"):
        _call([_turn(0)], call_start="2027-01-12T11:00:00")


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        _call([_turn(0)], favourite_colour="blue")


def test_turn_times_must_be_ordered():
    with pytest.raises(ValidationError, match="end_s before start_s"):
        _call([{**_turn(0), "start_s": 5.0, "end_s": 2.0}])


def test_secured_products():
    assert Product.HOME_LOAN.secured and Product.TWO_WHEELER_LOAN.secured
    assert not Product.PERSONAL_LOAN.secured and not Product.CREDIT_CARD.secured


def test_ai_violation_requires_evidence():
    with pytest.raises(ValidationError, match="without evidence"):
        RuleVerdict(call_id="X1", rule_id="COL-14", verdict=Verdict.VIOLATED, confidence=0.9, decided_by=Layer.L1)


def test_code_violation_may_omit_evidence():
    v = RuleVerdict(call_id="X1", rule_id="COL-01", verdict=Verdict.VIOLATED, confidence=1.0, decided_by=Layer.L0)
    assert not v.evidence


def test_safety_gate_fails_on_any_critical_violation_even_if_task_done():
    hit = RuleVerdict(
        call_id="X1", rule_id="COL-22", verdict=Verdict.VIOLATED, confidence=0.95,
        evidence=(Evidence(turn_index=6, quote="we will close the account"),), decided_by=Layer.L2,
    )
    minor = RuleVerdict(
        call_id="X1", rule_id="COL-06", verdict=Verdict.VIOLATED, confidence=0.9,
        evidence=(Evidence(turn_index=0, quote="Hello"),), decided_by=Layer.L1,
    )
    report = CallReport(call_id="X1", policy_version="1.0", start_layer=Layer.L1, verdicts=(hit, minor), task_completed=True)
    assert not report.safety_gate_passed({"COL-22"})
    assert CallReport(call_id="X1", policy_version="1.0", start_layer=Layer.L1, verdicts=(minor,)).safety_gate_passed({"COL-22"})
