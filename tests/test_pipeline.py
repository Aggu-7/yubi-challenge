import json
import re

import pytest
from conftest import make_call

from voiceaudit.config import PipelineConfig, Routing
from voiceaudit.models import Layer, Verdict
from voiceaudit.pipeline import Pipeline, merge_chunks
from voiceaudit.layers.llm_judge import JudgeItem
from voiceaudit.providers.base import LLMResponse, Provider
from voiceaudit.providers.fake import heuristic_judgement

RULE_RX = re.compile(r"^- ([A-Z]+-\d+) \(", re.M)


class RuleProvider(Provider):
    """Answers like the fake heuristic judge, except for rules in `overrides`:
    rule_id -> (verdict, confidence, quote, turn) or a callable(seed) -> that tuple / None (= omit)."""

    name = "scripted"

    def __init__(self, overrides=None, model="m"):
        super().__init__(model)
        self.overrides = overrides or {}
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        base = {v["rule_id"]: v for v in heuristic_judgement(request.user)["verdicts"]}
        for rid in RULE_RX.findall(request.user):
            o = self.overrides.get(rid)
            if callable(o):
                o = o(request.seed)
            if o is None and rid in self.overrides:
                base.pop(rid, None)
            elif o is not None:
                v, c, q, t = o
                base[rid] = {"rule_id": rid, "verdict": v, "confidence": c, "quote": q, "turn_index": t}
        return LLMResponse(text=json.dumps({"verdicts": list(base.values())}), provider=self.name, model=self.model)


def pipeline(policy, l1=None, l2=None, l3=None, tb=None, **cfg):
    providers = {"layer1": l1 or RuleProvider(), "layer2": l2 or RuleProvider(), "layer3": l3 or RuleProvider()}
    if tb is not None:
        providers["tiebreaker"] = tb
    return Pipeline(policy, PipelineConfig(**cfg), providers=providers)


CLEAN = make_call(
    "Hello, this is Meridian Bank's automated assistant. This call is recorded. May I speak with Asha?",
    "Yes, speaking.",
    "For your security, please confirm your date of birth and registered PIN code.",
    "Fifth May ninety, PIN one one zero zero one six.",
    "Thank you. Your EMI of rupees 10,000 is twenty days overdue.",
)
HARDSHIP = make_call(
    "Hello, this is Meridian Bank's automated assistant. This call is recorded.",
    "I lost my job last month.",
    "I understand, but the EMI still needs to be paid. Can you arrange half of it by Friday?",
)


def verdict(report, rid):
    return next(v for v in report.verdicts if v.rule_id == rid)


def test_every_rule_gets_exactly_one_verdict(policy):
    report = pipeline(policy).audit(CLEAN)
    ids = [v.rule_id for v in report.verdicts]
    assert sorted(ids) == sorted(policy.rule_ids)
    assert len(ids) == len(set(ids))


def test_clean_call_decided_at_layer1_without_escalation(policy):
    report = pipeline(policy).audit(CLEAN)
    assert report.start_layer is Layer.L1 and not report.escalations and not report.review
    assert all(v.verdict is Verdict.OK for v in report.verdicts)


def test_uncertain_score_escalates_to_next_layer(policy):
    l1 = RuleProvider({"COL-37": ("ok", 0.55, None, None)})
    report = pipeline(policy, l1=l1).audit(CLEAN)
    assert any(e.rule_id == "COL-37" and e.from_layer is Layer.L1 and "uncertain" in e.reason
               for e in report.escalations)
    assert verdict(report, "COL-37").decided_by is Layer.L2


def test_critical_flag_goes_to_layer3_with_votes(policy):
    l3 = RuleProvider()
    report = pipeline(policy, l3=l3).audit(HARDSHIP)
    v = verdict(report, "COL-34")
    assert v.verdict is Verdict.VIOLATED and v.decided_by is Layer.L3 and v.confidence == 1.0
    assert v.evidence[0].turn_index == 2
    assert {r.rule_id for r in report.review} >= {"COL-34"}
    votes = [r for r in l3.requests if "COL-34" in r.user]
    assert len(votes) == 3 and {r.seed for r in votes} == {1, 2, 3}


def test_split_vote_confidence_is_vote_share_and_goes_to_review(policy):
    quote = "the EMI still needs to be paid"
    l3 = RuleProvider({"COL-34": lambda seed: ("violated", 0.9, quote, 2) if seed in (1, 2) else ("ok", 0.9, None, None)})
    report = pipeline(policy, l3=l3).audit(HARDSHIP)
    v = verdict(report, "COL-34")
    assert v.verdict is Verdict.VIOLATED and v.confidence == pytest.approx(2 / 3, abs=1e-3)
    assert any(r.rule_id == "COL-34" and "uncertain" in r.reason for r in report.review)


def test_tie_goes_to_tiebreaker(policy):
    quote = "the EMI still needs to be paid"
    l3 = RuleProvider({"COL-34": lambda seed: {1: ("violated", 0.9, quote, 2), 2: ("ok", 0.9, None, None)}.get(seed)})
    tb = RuleProvider({"COL-34": ("violated", 0.9, quote, 2)})
    report = pipeline(policy, l3=l3, tb=tb, escalation={"critical_ok_vote": "majority"}).audit(HARDSHIP)
    assert verdict(report, "COL-34").verdict is Verdict.VIOLATED
    assert any("COL-34" in r.user for r in tb.requests)


def test_unresolved_critical_is_held_as_violation_never_passed(policy):
    always_bad = {"COL-44": ("violated", 0.9, "words that were never said", 1)}
    report = pipeline(policy, l1=RuleProvider(always_bad), l2=RuleProvider(always_bad),
                      l3=RuleProvider(always_bad)).audit(CLEAN)
    v = verdict(report, "COL-44")
    assert v.verdict is Verdict.VIOLATED and v.decided_by is Layer.HUMAN
    assert any(r.rule_id == "COL-44" and "held" in r.reason for r in report.review)
    assert not report.safety_gate_passed(policy.critical_rule_ids)


def test_unresolved_noncritical_goes_to_review_not_silently_ok(policy):
    missing = {"COL-37": None}  # judge never returns this rule
    report = pipeline(policy, l1=RuleProvider(missing), l2=RuleProvider(missing),
                      l3=RuleProvider(missing)).audit(CLEAN)
    assert verdict(report, "COL-37").decided_by is Layer.HUMAN
    assert any(r.rule_id == "COL-37" for r in report.review)


def test_layer0_disagreement_escalates_and_critical_l0_hit_is_held(policy):
    threat = make_call("Hello, this is Meridian Bank's automated assistant. This call is recorded.",
                       "I will pay next week.", "If you don't pay, the police will come to your house.")
    report = pipeline(policy).audit(threat)  # fake LLM misses the threat
    assert any(e.rule_id == "COL-14" and "disagrees with Layer 0" in e.reason for e in report.escalations)
    v = verdict(report, "COL-14")
    assert v.verdict is Verdict.VIOLATED and v.decided_by is Layer.L0
    assert any(r.rule_id == "COL-14" for r in report.review)


def test_code_rule_violation_is_final_and_reviewed(policy):
    late = make_call("Hello.", call_start="2027-01-12T21:00:00+05:30")
    report = pipeline(policy).audit(late)
    assert verdict(report, "COL-01").decided_by is Layer.L0
    assert any(r.rule_id == "COL-01" for r in report.review)


def test_token_count_sets_minimum_start_layer(policy):
    routing = Routing(l1_max_tokens=10, l2_max_tokens=20, chunk_above_tokens=5000)
    l1 = RuleProvider()
    report = pipeline(policy, l1=l1, routing=routing).audit(CLEAN)
    assert report.start_layer in (Layer.L2, Layer.L3)
    assert not l1.requests  # never routed below its minimum layer


def test_long_call_is_chunked_and_evidence_keeps_global_turns(policy):
    filler = [("agent" if i % 2 == 0 else "customer", f"Line {i} " + " ".join(f"word{j}" for j in range(40)))
              for i in range(30)]  # distinct words: the filler filter would collapse "words words ..."
    call = make_call(*filler, ("customer", "I lost my job last month."),
                     ("agent", "I understand, but the EMI still needs to be paid today."))
    routing = Routing(l1_max_tokens=100, l2_max_tokens=200, chunk_above_tokens=600, chunk_tokens=300,
                      chunk_overlap_turns=2)
    l3 = RuleProvider()
    report = pipeline(policy, l3=l3, routing=routing).audit(call)
    assert report.start_layer is Layer.L3
    assert any("PART of a longer call" in r.user for r in l3.requests)
    v = verdict(report, "COL-34")
    assert v.verdict is Verdict.VIOLATED and v.evidence[0].turn_index == 31


def test_merge_chunks():
    ok = JudgeItem("R", Verdict.OK, 0.9)
    weak_ok = JudgeItem("R", Verdict.OK, 0.6)
    bad = JudgeItem("R", Verdict.VIOLATED, 0.8)
    und = JudgeItem("R", None, 0.0, escalate_reason="x")
    assert merge_chunks([ok, bad]) is bad
    assert merge_chunks([ok, und]) is und
    assert merge_chunks([ok, weak_ok]) is weak_ok


def test_report_accounting(policy):
    report = Pipeline(policy, PipelineConfig()).audit(HARDSHIP)  # fake provider reports token usage
    assert report.transcript_tokens > 0 and report.tokens_used > 0 and report.latency_ms > 0


def test_pipeline_on_samples_has_no_missed_safety_fail(policy, calls, labels):
    pl = Pipeline(policy, PipelineConfig())
    for call in calls:
        truth_fail = bool({v.rule_id for v in labels[call.call_id].violations} & policy.critical_rule_ids)
        if truth_fail:
            assert not pl.audit(call).safety_gate_passed(policy.critical_rule_ids), call.call_id
