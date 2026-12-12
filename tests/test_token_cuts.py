"""Token-saving options: judging.pack_groups and escalation.recheck_flagged_critical."""

import re

import pytest
from test_pipeline import CLEAN, HARDSHIP, RuleProvider, pipeline, verdict
from test_recall_first import THREAT

from voiceaudit.models import Layer, Verdict
from voiceaudit.policy import REPO_ROOT, load_calls
from voiceaudit.preprocess.format import TRANSCRIPT_OPEN, TokenCounter, format_transcript
from voiceaudit.providers.ratelimit import RateLimitedProvider, RateLimiter, estimate_tokens

RULE_RX = re.compile(r"^- (COL-\d{2}) ", re.M)
PACK = {"judging": {"pack_groups": True}}


def _rules_in(request):
    return set(RULE_RX.findall(request.user))


def test_packing_sends_one_request_with_every_judged_rule(policy):
    l1 = RuleProvider()
    pipeline(policy, l1=l1, **PACK).audit(CLEAN)
    first = l1.requests[0]
    assert _rules_in(first) == {r.id for r in policy.judged_rules}
    assert len(l1.requests) == 1
    assert first.user.count(TRANSCRIPT_OPEN) == 1


def test_grouped_mode_sends_one_request_per_group(policy):
    l1 = RuleProvider()
    pipeline(policy, l1=l1).audit(CLEAN)
    n_groups = len(policy.judge_group_rules())
    assert len(l1.requests) == n_groups
    assert set().union(*(_rules_in(r) for r in l1.requests)) == {r.id for r in policy.judged_rules}


def test_packing_cuts_prompt_size(policy):
    grouped, packed = RuleProvider(), RuleProvider()
    pipeline(policy, l1=grouped).audit(CLEAN)
    pipeline(policy, l1=packed, **PACK).audit(CLEAN)
    size = lambda p: sum(len(r.system) + len(r.user) for r in p.requests)
    assert size(packed) < size(grouped) / 2


@pytest.mark.parametrize("call", [CLEAN, HARDSHIP, THREAT], ids=["clean", "hardship", "threat"])
def test_packing_does_not_change_verdicts(policy, call):
    a = pipeline(policy).audit(call)
    b = pipeline(policy, **PACK).audit(call)
    assert {(v.rule_id, v.verdict) for v in a.verdicts} == {(v.rule_id, v.verdict) for v in b.verdicts}


def test_packing_matches_on_sample_calls(policy, calls):
    for call in calls:
        a = pipeline(policy).audit(call)
        b = pipeline(policy, **PACK).audit(call)
        assert {(v.rule_id, v.verdict) for v in a.verdicts} == {(v.rule_id, v.verdict) for v in b.verdicts}, call.call_id


class GroqLike(RuleProvider):
    """Scripted judge that, like gpt-oss on Groq, adds reasoning headroom to every request."""

    def extra_completion_tokens(self, request):
        return 2048


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        # overshoot like a real clock; an exact step can leave the bucket a rounding error short forever
        self.t += s + 1e-6


def _groq_limited():
    inner, clock = GroqLike(), FakeClock()
    return inner, RateLimitedProvider(inner, RateLimiter(tpm=8000, clock=clock, sleep=clock.sleep))


def _longest_call():
    calls = load_calls(REPO_ROOT / "data" / "synthetic" / "test" / "calls")
    counter = TokenCounter()
    return max(calls, key=lambda c: counter.count(format_transcript(c)))


def test_capped_provider_splits_packed_requests_under_its_cap(policy):
    inner, limited = _groq_limited()
    call = _longest_call()
    report = pipeline(policy, l1=limited, l2=limited, l3=limited, **PACK).audit(call)
    cap = limited.max_request_tokens()
    assert inner.requests, "requests were sent"
    for req in inner.requests:
        # the limiter may have trimmed reasoning to fit; the request itself must fit the cap
        assert estimate_tokens(req, inner.extra_completion_tokens(req)) <= cap or req.reasoning_tokens is not None
    assert not any("cannot fit" in (e.reason or "") for e in report.escalations)
    assert sorted(v.rule_id for v in report.verdicts) == sorted(policy.rule_ids)


def test_packed_requests_cover_each_rule_exactly_once_per_pass(policy):
    inner, limited = _groq_limited()
    call = _longest_call()
    pipe = pipeline(policy, l1=limited, l2=limited, l3=limited, **PACK)
    plan = pipe._pack(pipe.judges[Layer.L1], call, policy.judge_group_rules(), None)
    seen = [r.id for rules in plan.values() for r in rules]
    assert sorted(seen) == sorted(r.id for r in policy.judged_rules)
    assert len(plan) > 1


def test_uncapped_provider_packs_everything_into_one_request(policy):
    pipe = pipeline(policy, **PACK)
    plan = pipe._pack(pipe.judges[Layer.L1], _longest_call(), policy.judge_group_rules(), None)
    assert len(plan) == 1


def test_flagged_critical_goes_straight_to_review_without_a_vote(policy):
    l3 = RuleProvider()
    report = pipeline(policy, l3=l3, escalation={"recheck_flagged_critical": False}).audit(HARDSHIP)
    v = verdict(report, "COL-34")
    assert v.verdict is Verdict.VIOLATED and v.decided_by is Layer.L1
    assert v.evidence, "the violation keeps its verified quote"
    assert "COL-34" in {r.rule_id for r in report.review}
    assert not any("COL-34" in _rules_in(r) for r in l3.requests)


def test_default_still_rechecks_flagged_critical(policy):
    report = pipeline(policy).audit(HARDSHIP)
    assert verdict(report, "COL-34").decided_by is Layer.L3


@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize("call", [HARDSHIP, THREAT], ids=["hardship", "threat"])
def test_skipping_the_recheck_never_loses_a_critical_violation(policy, call, pack):
    cfg = {"escalation": {"recheck_flagged_critical": False}, **(PACK if pack else {})}
    base = pipeline(policy).audit(call)
    cut = pipeline(policy, **cfg).audit(call)
    critical = policy.critical_rule_ids
    flagged = lambda r: {v.rule_id for v in r.verdicts if v.verdict is Verdict.VIOLATED and v.rule_id in critical}
    assert flagged(base) <= flagged(cut)
    assert flagged(cut) <= {i.rule_id for i in cut.review}
