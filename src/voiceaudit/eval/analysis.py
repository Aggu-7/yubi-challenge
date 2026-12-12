"""Operational and score analysis on top of the per-pair metrics.

- ops_stats: latency p50/p99, tokens per call, starting-layer and deciding-layer split, escalations, review load
- consistency: same call audited N times -> share of (call, rule) verdicts that flip
- score_histograms: violation-score distribution per rule, split clean vs violated (labels)
- calibration: reliability curve (bin mean score vs observed violation rate) and ECE
- threshold_search: per-rule threshold maximising F2 (critical rules) on a tuning split
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from voiceaudit.eval.metrics import Counts
from voiceaudit.models import Call, CallLabel, CallReport
from voiceaudit.policy import Policy


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), -(-q * len(ordered) // 100)))
    return float(ordered[int(rank) - 1])


def ops_stats(reports: list[CallReport]) -> dict[str, Any]:
    lat = [r.latency_ms for r in reports]
    tok = [r.tokens_used for r in reports]
    ttok = [r.transcript_tokens for r in reports]
    n = len(reports) or 1
    start = Counter(r.start_layer.value for r in reports)
    decided = Counter(v.decided_by.value for r in reports for v in r.verdicts)
    total_v = sum(decided.values()) or 1
    reasons = Counter(e.reason.split(" (")[0].split(":")[0] for r in reports for e in r.escalations)
    return {
        "calls": len(reports),
        "latency_ms": {"p50": percentile(lat, 50), "p99": percentile(lat, 99), "max": max(lat, default=None)},
        "llm_tokens_per_call": {"mean": sum(tok) / n, "p50": percentile(tok, 50), "p99": percentile(tok, 99)},
        "transcript_tokens": {"mean": sum(ttok) / n, "p50": percentile(ttok, 50), "p90": percentile(ttok, 90)},
        "start_layer_split": {k: v / n for k, v in sorted(start.items())},
        "decided_by_split": {k: v / total_v for k, v in sorted(decided.items())},
        "escalations_per_call": sum(len(r.escalations) for r in reports) / n,
        "escalation_reasons": dict(reasons.most_common()),
        "review_items_per_call": sum(len(r.review) for r in reports) / n,
        "calls_with_review": sum(1 for r in reports if r.review),
    }


def consistency(audit: Callable[[Call], CallReport], calls: list[Call], repeats: int) -> dict[str, Any]:
    """Audit each call `repeats` times; a (call, rule) pair flips if its verdicts are not all equal."""
    if repeats < 2:
        return {"repeats": repeats, "pairs": 0, "flip_rate": None, "by_rule": {}}
    flips: dict[str, list[bool]] = defaultdict(list)
    for call in calls:
        runs = [{v.rule_id: v.verdict for v in audit(call).verdicts} for _ in range(repeats)]
        for rid in set().union(*runs):
            values = {run.get(rid) for run in runs}
            flips[rid].append(len(values) > 1)
    all_flags = [f for fl in flips.values() for f in fl]
    return {
        "repeats": repeats,
        "pairs": len(all_flags),
        "flip_rate": sum(all_flags) / len(all_flags) if all_flags else None,
        "by_rule": {rid: sum(fl) / len(fl) for rid, fl in sorted(flips.items()) if any(fl)},
    }


def _scored_pairs(reports: list[CallReport], labels: dict[str, CallLabel]):
    for r in reports:
        truth = {v.rule_id for v in labels[r.call_id].violations}
        for v in r.verdicts:
            yield v.rule_id, v.violation_score, v.rule_id in truth


def score_histograms(reports: list[CallReport], labels: dict[str, CallLabel], bins: int = 10) -> dict[str, Any]:
    hist: dict[str, dict[str, list[int]]] = {}
    for rid, score, actual in _scored_pairs(reports, labels):
        h = hist.setdefault(rid, {"clean": [0] * bins, "violated": [0] * bins})
        h["violated" if actual else "clean"][min(int(score * bins), bins - 1)] += 1
    return {"bins": bins, "edges": [i / bins for i in range(bins + 1)], "by_rule": dict(sorted(hist.items()))}


def calibration(reports: list[CallReport], labels: dict[str, CallLabel], bins: int = 10) -> dict[str, Any]:
    acc = [[0, 0.0, 0] for _ in range(bins)]  # count, score sum, positives
    for _, score, actual in _scored_pairs(reports, labels):
        b = acc[min(int(score * bins), bins - 1)]
        b[0] += 1
        b[1] += score
        b[2] += int(actual)
    total = sum(b[0] for b in acc)
    curve, ece = [], 0.0
    for i, (n, s, pos) in enumerate(acc):
        if not n:
            continue
        mean_score, rate = s / n, pos / n
        ece += n / total * abs(mean_score - rate)
        curve.append({"bin": [i / bins, (i + 1) / bins], "n": n, "mean_score": mean_score, "observed_rate": rate})
    return {"pairs": total, "ece": ece if total else None, "curve": curve}


def threshold_search(reports: list[CallReport], labels: dict[str, CallLabel], policy: Policy,
                     rule_ids: set[str] | None = None, beta: float = 2.0,
                     target_recall: float | None = None) -> dict[str, Any]:
    """Per rule: threshold t (predict violated if score >= t).

    Default: t maximising F-beta (ties -> lower t, more recall).
    With target_recall: the HIGHEST t whose recall still reaches the target, i.e. the most
    precise operating point that meets the safety requirement. Use it as that rule's
    `escalation.rule_low`: scores at or above t are never accepted as clean.
    """
    if target_recall is not None:
        return _recall_target_thresholds(reports, labels, policy, rule_ids, target_recall)
    rule_ids = rule_ids if rule_ids is not None else policy.critical_rule_ids
    per_rule: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for rid, score, actual in _scored_pairs(reports, labels):
        if rid in rule_ids:
            per_rule[rid].append((score, actual))
    out: dict[str, Any] = {}
    for rid, pairs in sorted(per_rule.items()):
        if not any(a for _, a in pairs):
            out[rid] = {"threshold": None, "note": "no labelled violations in this split", "n": len(pairs)}
            continue
        best: tuple[float, float, Counts] | None = None
        for t in sorted({s for s, _ in pairs} | {0.5}):
            c = Counts()
            for s, a in pairs:
                c.add(s >= t, a)
            f = c.f_beta(beta) or 0.0
            if best is None or f > best[0] + 1e-12:
                best = (f, t, c)
        f, t, c = best
        out[rid] = {"threshold": t, f"f{beta:g}": f, "precision": c.precision, "recall": c.recall, "n": len(pairs)}
    return out


def _recall_target_thresholds(reports, labels, policy, rule_ids, target):
    rule_ids = rule_ids if rule_ids is not None else policy.critical_rule_ids
    per_rule: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for rid, score, actual in _scored_pairs(reports, labels):
        if rid in rule_ids:
            per_rule[rid].append((score, actual))
    out: dict[str, Any] = {}
    for rid, pairs in sorted(per_rule.items()):
        pos = [s for s, a in pairs if a]
        if not pos:
            out[rid] = {"threshold": None, "note": "no labelled violations in this split", "n": len(pairs)}
            continue
        chosen = None
        for t in sorted({s for s, _ in pairs}, reverse=True):
            c = Counts()
            for s_, a in pairs:
                c.add(s_ >= t, a)
            if (c.recall or 0) >= target:
                chosen = (t, c)
                break
        t, c = chosen  # t = min score always reaches recall 1.0, so a threshold always exists
        out[rid] = {"threshold": t, "precision": c.precision, "recall": c.recall, "flagged": c.tp + c.fp,
                    "violations": len(pos), "n": len(pairs)}
    return out


def pr_curve(reports: list[CallReport], labels: dict[str, CallLabel], policy: Policy,
             rule_ids: set[str] | None = None) -> list[dict[str, float]]:
    """Pooled precision/recall over all thresholds for the given rules (default: critical)."""
    rule_ids = rule_ids if rule_ids is not None else policy.critical_rule_ids
    pairs = [(s, a) for rid, s, a in _scored_pairs(reports, labels) if rid in rule_ids]
    if not any(a for _, a in pairs):
        return []
    points = []
    for t in sorted({s for s, _ in pairs}):
        c = Counts()
        for s_, a in pairs:
            c.add(s_ >= t, a)
        points.append({"threshold": t, "precision": c.precision or 0.0, "recall": c.recall or 0.0,
                       "flagged": c.tp + c.fp})
    return points


def safety_gate_ok_rate(reports: list[CallReport], policy: Policy) -> float | None:
    if not reports:
        return None
    return sum(r.safety_gate_passed(policy.critical_rule_ids) for r in reports) / len(reports)

