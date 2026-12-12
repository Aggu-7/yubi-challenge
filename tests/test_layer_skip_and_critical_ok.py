"""judging.skip_same_model_layers and escalation.escalate_critical_ok."""

import pytest
from test_pipeline import CLEAN, HARDSHIP, RuleProvider, pipeline, verdict
from test_token_cuts import _rules_in

from voiceaudit.models import Layer, Verdict

GROQ_20B = {"provider": "groq", "model": "openai/gpt-oss-20b"}
GROQ_120B = {"provider": "groq", "model": "openai/gpt-oss-120b"}
SKIP = {"skip_same_model_layers": True}
CONFIDENT_MISS = ("ok", 0.95, None, None)  # a judge that is sure and wrong


def _layers(l1, l2, l3):
    return {"layer1": l1, "layer2": l2, "layer3": l3, "tiebreaker": {"provider": "fake"}}


# -- same-model skip -------------------------------------------------------------------------------

def test_escalation_skips_a_layer_running_the_same_model_as_the_next(policy):
    l2, l3 = RuleProvider(), RuleProvider()
    report = pipeline(policy, l2=l2, l3=l3, judging=SKIP,
                      layers=_layers(GROQ_20B, GROQ_120B, GROQ_120B)).audit(HARDSHIP)
    assert verdict(report, "COL-34").decided_by is Layer.L3
    assert not l2.requests, "layer 2 runs the same model as layer 3: asking it first only spends quota"
    assert l3.requests


def test_no_skip_by_default(policy):
    l2 = RuleProvider()
    pipeline(policy, l2=l2, layers=_layers(GROQ_20B, GROQ_120B, GROQ_120B)).audit(HARDSHIP)
    assert l2.requests


def test_no_skip_when_models_differ(policy):
    l2 = RuleProvider()
    pipeline(policy, l2=l2, judging=SKIP, layers=_layers(GROQ_20B, GROQ_20B, GROQ_120B)).audit(HARDSHIP)
    assert l2.requests


def test_fake_layers_are_never_merged(policy):
    l2 = RuleProvider()
    pipeline(policy, l2=l2, judging=SKIP).audit(HARDSHIP)  # every layer is fake, no model named
    assert l2.requests


@pytest.mark.parametrize("layers, start, expected", [
    ((GROQ_20B, GROQ_120B, GROQ_120B), Layer.L2, Layer.L3),
    ((GROQ_20B, GROQ_120B, GROQ_120B), Layer.L1, Layer.L1),
    ((GROQ_120B, GROQ_120B, GROQ_120B), Layer.L1, Layer.L3),
    ((GROQ_20B, GROQ_20B, GROQ_120B), Layer.L1, Layer.L2),
    ((GROQ_20B, GROQ_120B, GROQ_120B), Layer.L3, Layer.L3),
])
def test_skip_moves_up_only_past_same_model_layers(policy, layers, start, expected):
    p = pipeline(policy, judging=SKIP, layers=_layers(*layers))
    assert p._skip_same_model(start) is expected
    assert p._skip_same_model(None) is None


def test_skip_never_changes_verdicts_only_cost(policy, calls):
    layers = _layers(GROQ_20B, GROQ_120B, GROQ_120B)
    for call in calls:
        a = pipeline(policy, layers=layers).audit(call)
        b = pipeline(policy, layers=layers, judging=SKIP).audit(call)
        flagged = lambda r: {v.rule_id for v in r.verdicts if v.verdict is Verdict.VIOLATED}
        assert flagged(a) <= flagged(b) | {i.rule_id for i in b.review}, call.call_id


# -- critical OK below Layer 3 escalates -----------------------------------------------------------

def test_confident_wrong_ok_is_final_without_the_option(policy):
    report = pipeline(policy, l1=RuleProvider({"COL-34": CONFIDENT_MISS})).audit(HARDSHIP)
    v = verdict(report, "COL-34")
    assert v.verdict is Verdict.OK and v.decided_by is Layer.L1  # the miss the option exists for


def test_critical_ok_below_layer3_goes_up_and_the_miss_is_caught(policy):
    l3 = RuleProvider()
    report = pipeline(policy, l1=RuleProvider({"COL-34": CONFIDENT_MISS}), l3=l3,
                      escalation={"escalate_critical_ok": True}).audit(HARDSHIP)
    v = verdict(report, "COL-34")
    assert v.verdict is Verdict.VIOLATED and v.decided_by is Layer.L3
    assert any("COL-34" in _rules_in(r) for r in l3.requests)
    assert any(e.rule_id == "COL-34" and "cleared below Layer 3" in e.reason for e in report.escalations)


def test_only_critical_ok_verdicts_go_up(policy):
    report = pipeline(policy, escalation={"escalate_critical_ok": True}).audit(CLEAN)
    critical = policy.critical_rule_ids
    for v in report.verdicts:
        if v.decided_by in (Layer.L0, Layer.HUMAN):
            continue
        if v.rule_id in critical:
            assert v.decided_by is Layer.L3, v.rule_id
        else:
            assert v.decided_by is not Layer.L3, f"{v.rule_id} is not critical and was clean at layer 1"


def test_both_options_together_ask_layer2_nothing(policy):
    l2, l3 = RuleProvider(), RuleProvider()
    report = pipeline(policy, l1=RuleProvider({"COL-34": CONFIDENT_MISS}), l2=l2, l3=l3, judging=SKIP,
                      escalation={"escalate_critical_ok": True},
                      layers=_layers(GROQ_20B, GROQ_120B, GROQ_120B)).audit(HARDSHIP)
    assert verdict(report, "COL-34").verdict is Verdict.VIOLATED
    assert not l2.requests


def test_escalating_critical_ok_never_loses_a_critical_flag(policy, calls):
    critical = policy.critical_rule_ids
    flagged = lambda r: {v.rule_id for v in r.verdicts if v.verdict is Verdict.VIOLATED and v.rule_id in critical}
    for call in calls:
        base = pipeline(policy).audit(call)
        up = pipeline(policy, escalation={"escalate_critical_ok": True}).audit(call)
        assert flagged(base) <= flagged(up), call.call_id
