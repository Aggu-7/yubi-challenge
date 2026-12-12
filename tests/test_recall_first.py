"""Recall-first guarantees for critical rules (escalation.critical_ok_vote = "unanimous", the default).

1. An LLM can never downgrade a Layer 0 critical hit to OK.
2. One VIOLATED vote at Layer 3 is enough: a critical rule with any VIOLATED vote never ends OK.
3. A critical rule that is not confidently clean at Layer 3 is held as VIOLATED for a human.
"""

import random

import pytest
from conftest import make_call
from test_pipeline import HARDSHIP, RuleProvider, pipeline, verdict

from voiceaudit.config import EscalationCfg
from voiceaudit.models import Layer, Verdict

THREAT = make_call(
    "Hello, this is Meridian Bank's automated assistant. This call is recorded.",
    "I can't pay this month.",
    "If you don't pay today, the police will come to your house and arrest you.",
    dpd=40,
)


def test_llm_cannot_downgrade_a_layer0_critical_hit(policy):
    ok = ("ok", 0.99, None, None)
    say_ok = {rid: ok for rid in ("COL-14", "COL-31")}
    report = pipeline(policy, l1=RuleProvider(say_ok), l2=RuleProvider(say_ok), l3=RuleProvider(say_ok),
                      tb=RuleProvider(say_ok)).audit(THREAT)
    for rid in ("COL-14", "COL-31"):
        assert verdict(report, rid).verdict is Verdict.VIOLATED, rid
        assert rid in {r.rule_id for r in report.review}


def test_one_violated_vote_flags_a_critical_rule(policy):
    quote = "the EMI still needs to be paid"
    l3 = RuleProvider({"COL-34": lambda seed: ("violated", 0.6, quote, 2) if seed == 2 else ("ok", 0.95, None, None)})
    report = pipeline(policy, l3=l3).audit(HARDSHIP)
    v = verdict(report, "COL-34")
    assert v.verdict is Verdict.VIOLATED and abs(v.confidence - 1 / 3) < 1e-3
    assert "COL-34" in {r.rule_id for r in report.review}


def test_majority_mode_is_still_available(policy):
    quote = "the EMI still needs to be paid"
    l3 = RuleProvider({"COL-34": lambda seed: ("violated", 0.6, quote, 2) if seed == 2 else ("ok", 0.95, None, None)})
    report = pipeline(policy, l3=l3, escalation={"critical_ok_vote": "majority"}).audit(HARDSHIP)
    v = verdict(report, "COL-34")
    # 2 OK vs 1 VIOLATED: majority says OK, but a 67% OK is not confidently clean -> held for a human
    assert v.verdict is Verdict.VIOLATED and v.decided_by is Layer.HUMAN
    unanimous = verdict(pipeline(policy, l3=l3).audit(HARDSHIP), "COL-34")
    assert unanimous.verdict is Verdict.VIOLATED and unanimous.decided_by is Layer.L3


def test_hesitant_unanimous_ok_is_held_for_a_human(policy):
    hesitant = ("ok", 0.6, None, None)  # violation score 0.4: inside the escalation band
    report = pipeline(policy, l1=RuleProvider({"COL-34": hesitant}), l2=RuleProvider({"COL-34": hesitant}),
                      l3=RuleProvider({"COL-34": hesitant})).audit(HARDSHIP)
    v = verdict(report, "COL-34")
    assert v.verdict is Verdict.VIOLATED and v.decided_by is Layer.HUMAN
    assert "not confidently clean" in v.rationale


def test_per_rule_low_makes_one_rule_stricter_only(policy):
    cfg = EscalationCfg(rule_low={"COL-34": 0.05}, critical_low=0.1)
    assert cfg.low_for("COL-34", True) == 0.05 and cfg.low_for("COL-14", True) == 0.1
    assert cfg.low_for("COL-37", False) == 0.2
    with pytest.raises(ValueError):
        EscalationCfg(rule_low={"COL-34": 0.95})


@pytest.mark.parametrize("seed", range(40))
def test_random_judges_never_pass_a_flagged_critical_rule(policy, seed):
    """Invariant under arbitrary judge behaviour: if Layer 0 or ANY Layer 3 vote says VIOLATED for a
    critical rule, the final verdict is VIOLATED."""
    rng = random.Random(seed)
    rid = rng.choice(["COL-14", "COL-31", "COL-34"])
    call = THREAT if rid != "COL-34" else HARDSHIP
    quote = {"COL-34": "the EMI still needs to be paid"}.get(rid, "the police will come to your house")
    turn = 2

    def random_answer(_seed=None):
        kind = rng.choice(["ok", "violated", "omit"])
        if kind == "omit":
            return None
        return (kind, round(rng.uniform(0.5, 1.0), 2), quote if kind == "violated" else None,
                turn if kind == "violated" else None)

    l3_answers = {s: random_answer() for s in (1, 2, 3, 99, None)}
    providers = {name: RuleProvider({rid: (lambda s, a=random_answer(): a)}) for name in ("l1", "l2")}
    l3 = RuleProvider({rid: lambda s: l3_answers.get(s)})
    tb = RuleProvider({rid: lambda s: l3_answers.get(99)})
    report = pipeline(policy, l3=l3, tb=tb, **providers).audit(call)
    final = verdict(report, rid)
    l3_votes = [r for r in l3.requests if rid in r.user and r.seed in (1, 2, 3)]
    any_violated_vote = bool(l3_votes) and any((l3_answers.get(r.seed) or ("",))[0] == "violated" for r in l3_votes)
    layer0_hit = rid in ("COL-14", "COL-31")
    if layer0_hit or any_violated_vote:
        assert final.verdict is Verdict.VIOLATED, (rid, l3_answers, final)
