"""One call -> CallReport.

    token count -> router picks the starting layer (minimum)
    Layer 0 on every call (code rules are final here)
    LLM layers for llm/hybrid rules, escalating a rule to the next layer when:
      - the judge could not decide (malformed output, failed evidence check),
      - its violation score is inside the escalation band (default 0.2-0.8),
      - it disagrees with Layer 0 on a hybrid rule,
      - a critical rule is flagged below Layer 3.
    Layer 3 critical rules: N-vote majority (vote share = confidence), Gemini
    tiebreaker on a tie. Anything still unresolved at the top goes to human review;
    an unresolved critical rule is held as a violation (fail safe), never passed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from voiceaudit.config import PipelineConfig, load_config
from voiceaudit.layers.layer0 import run_layer0
from voiceaudit.layers.llm_judge import JudgeItem, LLMJudge, build_request
from voiceaudit.models import (
    Call,
    CallReport,
    Checker,
    Escalation,
    Layer,
    ReviewItem,
    Rule,
    RuleVerdict,
    Severity,
    Turn,
    Verdict,
)
from voiceaudit.policy import Policy
from voiceaudit.preprocess.filler import filter_call
from voiceaudit.preprocess.format import TokenCounter, format_transcript
from voiceaudit.providers import Provider, get_provider
from voiceaudit.providers.ratelimit import RateLimitedProvider, RateLimiter, estimate_tokens
from voiceaudit.router import chunk_turns, needs_chunking, next_layer, start_layer

LAYER_KEYS = {Layer.L1: "layer1", Layer.L2: "layer2", Layer.L3: "layer3"}


def build_providers(config: PipelineConfig) -> dict[str, Provider]:
    limiters: dict[str, RateLimiter] = {}
    out: dict[str, Provider] = {}
    for key, lp in config.layers.items():
        provider = get_provider(lp.provider, lp.model)
        bucket = f"{provider.name}:{provider.model}"
        limits = config.rate_limits.get(bucket)
        if limits is not None:
            limiter = limiters.setdefault(bucket, RateLimiter(**limits.model_dump()))
            provider = RateLimitedProvider(provider, limiter)
        out[key] = provider
    return out


def _score(item: JudgeItem) -> float:
    return item.confidence if item.verdict is Verdict.VIOLATED else 1.0 - item.confidence


def merge_chunks(items: list[JudgeItem]) -> JudgeItem:
    """A violation in any chunk counts; OK needs every chunk OK; else undecided."""
    violated = [i for i in items if i.verdict is Verdict.VIOLATED]
    if violated:
        return max(violated, key=lambda i: i.confidence)
    undecided = [i for i in items if not i.decided]
    if undecided:
        return undecided[0]
    return min(items, key=lambda i: i.confidence)


@dataclass
class _Run:
    tokens: int = 0


class Pipeline:
    def __init__(self, policy: Policy, config: PipelineConfig | None = None,
                 providers: dict[str, Provider] | None = None, counter: TokenCounter | None = None) -> None:
        self.policy = policy
        self.config = config or load_config()
        self.counter = counter or TokenCounter()
        self.providers = providers if providers is not None else build_providers(self.config)
        self.judges = {layer: LLMJudge(self.providers[key], policy, layer=layer) for layer, key in LAYER_KEYS.items()}
        tb = self.providers.get("tiebreaker")
        self.tiebreaker = LLMJudge(tb, policy, layer=Layer.L3) if tb else None
        self._severity = {r.id: r.severity for r in policy.rules}

    # -- public -----------------------------------------------------------------

    def audit(self, call: Call) -> CallReport:
        started = time.perf_counter()
        cfg = self.config
        run = _Run()
        if cfg.preprocess.filler_filter:
            # every later step (Layer 0, judges, evidence check) sees the filtered text;
            # turn indices are unchanged, so labels and evidence still line up
            call = filter_call(call)
        tokens = self.counter.count(format_transcript(call))
        first = start_layer(tokens, cfg.routing)
        chunks: list[tuple[Turn, ...] | None] = (
            list(chunk_turns(call, self.counter, cfg.routing)) if needs_chunking(tokens, cfg.routing) else [None])

        l0 = run_layer0(call, self.policy)
        l0_by = {v.rule_id: v for v in l0.verdicts}
        final: dict[str, RuleVerdict] = {
            rid: v for rid, v in l0_by.items() if self.policy.rule(rid).checker is Checker.CODE}
        escalations: list[Escalation] = []
        review: list[ReviewItem] = [
            ReviewItem(rule_id=rid, severity=Severity.CRITICAL, reason="critical violation: mandatory human review")
            for rid, v in sorted(final.items()) if v.verdict is Verdict.VIOLATED and self._critical(rid)]
        last_decided: dict[str, tuple[Layer, JudgeItem]] = {}

        pending = {r.id for r in self.policy.judged_rules}
        layer: Layer | None = self._skip_same_model(first)
        while pending and layer is not None:
            items = (self._judge_top(call, chunks, pending, run) if layer is Layer.L3
                     else self._judge(self.judges[layer], call, chunks, pending, run))
            carry: set[str] = set()
            for rid in sorted(pending):
                item = items[rid]
                if item.decided:
                    last_decided[rid] = (layer, item)
                reason = self._escalation_reason(rid, item, l0_by.get(rid), layer)
                if reason is None:
                    final[rid] = self._to_verdict(call, rid, item, layer)
                    if self._critical(rid) and item.verdict is Verdict.VIOLATED:
                        review.append(ReviewItem(rule_id=rid, severity=Severity.CRITICAL,
                                                 reason="critical violation: mandatory human review"))
                elif layer is Layer.L3:
                    verdict, item_review = self._resolve_top(call, rid, item, l0_by.get(rid), reason,
                                                             last_decided.get(rid))
                    final[rid] = verdict
                    review.append(item_review)
                else:
                    escalations.append(Escalation(rule_id=rid, from_layer=layer, reason=reason))
                    carry.add(rid)
            pending = carry
            layer = self._skip_same_model(next_layer(layer)) if layer is not None else None

        return CallReport(
            call_id=call.call_id, policy_version=call.metadata.policy_version, start_layer=first,
            verdicts=tuple(final[rid] for rid in sorted(final)), flags=l0.flags,
            escalations=tuple(escalations), review=tuple(review), transcript_tokens=tokens,
            tokens_used=run.tokens, latency_ms=(time.perf_counter() - started) * 1000,
        )

    # -- internals ----------------------------------------------------------------

    def _same_model(self, a: Layer, b: Layer) -> bool:
        pa, pb = self.config.layers[LAYER_KEYS[a]], self.config.layers[LAYER_KEYS[b]]
        return pa.model is not None and (pa.provider, pa.model) == (pb.provider, pb.model)

    def _skip_same_model(self, layer: Layer | None) -> Layer | None:
        """Move up past layers that run the same model as the layer above them."""
        if not self.config.judging.skip_same_model_layers:
            return layer
        while layer is not None and layer is not Layer.L3 and self._same_model(layer, next_layer(layer)):
            layer = next_layer(layer)
        return layer

    def _critical(self, rid: str) -> bool:
        return self._severity[rid] is Severity.CRITICAL

    def _judge(self, judge: LLMJudge, call: Call, chunks: list[tuple[Turn, ...] | None], rule_ids: set[str],
               run: _Run, seed: int | None = None, temperature: float | None = None) -> dict[str, JudgeItem]:
        per_rule: dict[str, list[JudgeItem]] = {}
        groups = self.policy.judge_group_rules(rule_ids)
        for chunk in chunks:
            plan = self._pack(judge, call, groups, chunk) if self.config.judging.pack_groups else groups
            for group, rules in plan.items():
                result = judge.judge_group(call, group, rules, seed=seed, turns=chunk, temperature=temperature)
                run.tokens += result.prompt_tokens + result.completion_tokens
                for item in result.items:
                    per_rule.setdefault(item.rule_id, []).append(item)
        return {rid: merge_chunks(items) for rid, items in per_rule.items()}

    def _pack(self, judge: LLMJudge, call: Call, groups: dict[str, tuple[Rule, ...]],
              chunk: tuple[Turn, ...] | None) -> dict[str, tuple[Rule, ...]]:
        """Merge rule groups greedily, in policy order, while one request still fits the provider's
        per-request cap (prompt + answer budget + reasoning headroom). A single group over the cap is
        sent alone, so the rate limiter can shrink its reasoning budget or refuse it, as before."""
        cap = judge.provider.max_request_tokens()
        plan: dict[str, tuple[Rule, ...]] = {}
        names: list[str] = []
        rules: tuple[Rule, ...] = ()

        def size(rs: tuple[Rule, ...]) -> int:
            req = build_request(call, rs, self.policy, "+".join(names), turns=chunk)
            return estimate_tokens(req, judge.provider.extra_completion_tokens(req))

        for name, group_rules in groups.items():
            merged = rules + group_rules
            if rules and cap is not None and size(merged) > cap:
                plan["+".join(names)] = rules
                names, merged = [], group_rules
            names.append(name)
            rules = merged
        if rules:
            plan["+".join(names)] = rules
        return plan

    def _judge_top(self, call: Call, chunks: list[tuple[Turn, ...] | None], rule_ids: set[str],
                   run: _Run) -> dict[str, JudgeItem]:
        judge = self.judges[Layer.L3]
        critical = {r for r in rule_ids if self._critical(r)}
        out = self._judge(judge, call, chunks, rule_ids - critical, run) if rule_ids - critical else {}
        if not critical:
            return out
        esc = self.config.escalation
        votes: dict[str, list[JudgeItem]] = {r: [] for r in critical}
        for k in range(esc.critical_votes):
            for rid, item in self._judge(judge, call, chunks, critical, run, seed=k + 1,
                                         temperature=esc.vote_temperature).items():
                votes[rid].append(item)
        for rid in sorted(critical):
            out[rid] = self._critical_decision(votes[rid], call, chunks, run)
        return out

    def _critical_decision(self, votes: list[JudgeItem], call: Call, chunks: list[tuple[Turn, ...] | None],
                           run: _Run) -> JudgeItem:
        """Layer 3 vote for a critical rule. Unanimous mode: any VIOLATED vote flags the rule; OK needs
        every vote to be OK (an undecided vote asks the tiebreaker)."""
        rid = votes[0].rule_id
        unanimous = self.config.escalation.critical_ok_vote == "unanimous"
        if unanimous:
            n = len(votes)
            bad = [v for v in votes if v.verdict is Verdict.VIOLATED]
            if bad:
                evidence = next((v.evidence for v in bad if v.evidence), ())
                return JudgeItem(rid, Verdict.VIOLATED, round(len(bad) / n, 4), evidence=evidence)
            if all(v.verdict is Verdict.OK for v in votes):
                # as sure as the LEAST sure vote: three hesitant OKs are not a confident OK
                return JudgeItem(rid, Verdict.OK, round(min(v.confidence for v in votes), 4))
        winner = self._majority(votes)
        if (winner is None or unanimous) and self.tiebreaker is not None:
            votes = votes + [self._judge(self.tiebreaker, call, chunks, {rid}, run, seed=99)[rid]]
            if unanimous:
                bad = [v for v in votes if v.verdict is Verdict.VIOLATED]
                if bad:
                    return JudgeItem(rid, Verdict.VIOLATED, round(len(bad) / len(votes), 4),
                                     evidence=next((v.evidence for v in bad if v.evidence), ()))
                decided = [v for v in votes if v.decided]
                if decided and len(decided) * 2 > len(votes):
                    return JudgeItem(rid, Verdict.OK, round(len(decided) / len(votes), 4))
                return JudgeItem(rid, None, 0.0, escalate_reason=f"too few decided votes ({len(decided)}/{len(votes)})")
            winner = self._majority(votes)
        return winner or JudgeItem(rid, None, 0.0, escalate_reason=f"no majority in {len(votes)} votes")

    @staticmethod
    def _majority(votes: list[JudgeItem]) -> JudgeItem | None:
        n_v = sum(1 for v in votes if v.verdict is Verdict.VIOLATED)
        n_ok = sum(1 for v in votes if v.verdict is Verdict.OK)
        if n_v == n_ok:
            return None
        winner = Verdict.VIOLATED if n_v > n_ok else Verdict.OK
        share = max(n_v, n_ok) / len(votes)
        evidence = next((v.evidence for v in votes if v.verdict is winner and v.evidence), ())
        return JudgeItem(votes[0].rule_id, winner, round(share, 4), evidence=evidence)

    def _escalation_reason(self, rid: str, item: JudgeItem, l0v: RuleVerdict | None, layer: Layer) -> str | None:
        if not item.decided:
            return item.escalate_reason or "undecided"
        esc = self.config.escalation
        score = _score(item)
        if esc.low_for(rid, self._critical(rid)) <= score <= esc.high:
            return f"uncertain (violation score {score:.2f})"
        if l0v is not None and l0v.verdict is not item.verdict:
            return f"disagrees with Layer 0 ({l0v.verdict.value})"
        if (layer is not Layer.L3 and self._critical(rid) and item.verdict is Verdict.VIOLATED
                and esc.recheck_flagged_critical):
            return "critical rule flagged"
        if (layer is not Layer.L3 and self._critical(rid) and item.verdict is Verdict.OK
                and esc.escalate_critical_ok):
            return "critical rule cleared below Layer 3"
        return None

    def _to_verdict(self, call: Call, rid: str, item: JudgeItem, layer: Layer) -> RuleVerdict:
        return RuleVerdict(call_id=call.call_id, rule_id=rid, verdict=item.verdict, confidence=item.confidence,
                           evidence=item.evidence, decided_by=layer)

    def _resolve_top(self, call: Call, rid: str, item: JudgeItem, l0v: RuleVerdict | None, reason: str,
                     last: tuple[Layer, JudgeItem] | None) -> tuple[RuleVerdict, ReviewItem]:
        sev = self._severity[rid]
        crit = sev is Severity.CRITICAL
        if l0v is not None and l0v.verdict is Verdict.VIOLATED and crit:
            verdict = l0v.model_copy(update={"rationale": f"{l0v.rationale}; LLM layers disagreed ({reason})"})
            note = f"{reason}; Layer 0 found a violation (held, fail-safe)"
        elif crit and item.decided and item.verdict is Verdict.OK:
            verdict = RuleVerdict(call_id=call.call_id, rule_id=rid, verdict=Verdict.VIOLATED, confidence=0.5,
                                  decided_by=Layer.HUMAN, evidence=(),
                                  rationale=f"not confidently clean at Layer 3 ({reason}); held for review")
            note = f"{reason}; critical rule not confidently clean (held, fail-safe)"
        elif item.decided:
            verdict = self._to_verdict(call, rid, item, Layer.L3)
            note = reason
        elif last is not None:
            verdict = self._to_verdict(call, rid, last[1], last[0])
            note = f"{reason}; kept {last[0].value} verdict"
        elif crit:
            verdict = RuleVerdict(call_id=call.call_id, rule_id=rid, verdict=Verdict.VIOLATED, confidence=0.5,
                                  decided_by=Layer.HUMAN,
                                  rationale=f"unresolved after Layer 3 ({reason}); held as violation pending review")
            note = f"{reason}; held as violation (fail-safe)"
        else:
            verdict = RuleVerdict(call_id=call.call_id, rule_id=rid, verdict=Verdict.OK, confidence=0.5,
                                  decided_by=Layer.HUMAN, rationale=f"unresolved after Layer 3 ({reason}); pending review")
            note = reason
        return verdict, ReviewItem(rule_id=rid, severity=sev, reason=note)
