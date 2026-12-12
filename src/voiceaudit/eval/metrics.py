"""Checker quality: compare CallReports with labels per (call, rule) pair.

Only rules a report actually checked (has a verdict for) are scored for that
call. Rules never checked in the run are listed as "not covered", together with
how many labelled violations they hold, so missing coverage is never hidden
inside a good-looking recall number.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from voiceaudit.models import CallLabel, CallReport, Verdict
from voiceaudit.policy import Policy

CRITICAL_RECALL_GATE = 0.98


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson score interval for a proportion; sane at small n and near 0 or 1."""
    if n == 0:
        return None, None
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def _zero_miss_n(target: float) -> int:
    n = 1
    while wilson_interval(n, n)[0] < target:
        n += 1
    return n


def misses_allowed_for(target: float, n: int, z: float = 1.96) -> int | None:
    """Largest number of misses among n positives whose Wilson lower bound still clears target."""
    for k in range(n + 1):
        lo, _ = wilson_interval(n - k, n, z)
        if lo is None or lo < target:
            return k - 1 if k else None
    return n


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, predicted: bool, actual: bool) -> None:
        if predicted and actual:
            self.tp += 1
        elif predicted:
            self.fp += 1
        elif actual:
            self.fn += 1
        else:
            self.tn += 1

    @property
    def precision(self) -> float | None:
        d = self.tp + self.fp
        return self.tp / d if d else None

    @property
    def recall(self) -> float | None:
        d = self.tp + self.fn
        return self.tp / d if d else None

    def f_beta(self, beta: float) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None:
            return None
        if p == 0 and r == 0:
            return 0.0
        b2 = beta * beta
        return (1 + b2) * p * r / (b2 * p + r)

    def as_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
            "support": self.tp + self.fn,
            "precision": self.precision, "recall": self.recall,
            "f1": self.f_beta(1.0), "f2": self.f_beta(2.0),
        }


@dataclass(frozen=True)
class Pair:
    call_id: str
    rule_id: str
    severity: str
    start_layer: str
    language: str
    call_type: str
    predicted: bool
    actual: bool


@dataclass
class EvalResult:
    pairs: list[Pair]
    overall: Counts
    breakdowns: dict[str, dict[str, Counts]]
    evidence: dict[str, Any]
    safety_gate: dict[str, Any]
    task_completed: dict[str, Any]
    not_covered: dict[str, int]
    flags: dict[str, int] = field(default_factory=dict)
    n_calls: int = 0

    @staticmethod
    def _gate(critical: Counts) -> dict[str, Any]:
        """Pass only if the 95% LOWER bound of critical recall clears the gate: a point estimate on
        a few dozen violations cannot show 98%."""
        n = critical.tp + critical.fn
        lo, hi = wilson_interval(critical.tp, n)
        return {
            "required_recall": CRITICAL_RECALL_GATE,
            "recall": critical.recall,
            "critical_violations": n,
            "missed": critical.fn,
            "recall_ci95": [lo, hi],
            "point_estimate_passed": critical.recall is not None and critical.recall >= CRITICAL_RECALL_GATE,
            "passed": lo is not None and lo >= CRITICAL_RECALL_GATE,
            "positives_needed_with_zero_misses": _zero_miss_n(CRITICAL_RECALL_GATE),
            "note": "passed = Wilson 95% lower bound >= required recall; computed over critical rules this run checked",
        }

    def to_dict(self) -> dict[str, Any]:
        critical = self.breakdowns["severity"].get("critical", Counts())
        return {
            "n_calls": self.n_calls,
            "n_pairs": len(self.pairs),
            "overall": self.overall.as_dict(),
            "critical_release_gate": self._gate(critical),
            "breakdowns": {dim: {k: c.as_dict() for k, c in sorted(groups.items())}
                           for dim, groups in self.breakdowns.items()},
            "evidence_turn_accuracy": self.evidence,
            "safety_gate": self.safety_gate,
            "task_completed": self.task_completed,
            "not_covered": {"rules": sorted(self.not_covered), "labelled_violations_missed": self.not_covered},
            "flags": self.flags,
        }


def evaluate(reports: list[CallReport], labels: dict[str, CallLabel], policy: Policy) -> EvalResult:
    missing = [r.call_id for r in reports if r.call_id not in labels]
    if missing:
        raise ValueError(f"no label for calls: {missing}")

    pairs: list[Pair] = []
    checked_anywhere: set[str] = set()
    uncovered_positives: dict[str, int] = defaultdict(int)
    ev_total = ev_correct = 0
    gate = {"correct": 0, "missed_fail": 0, "false_fail": 0}
    task = {"assessed": 0, "correct": 0, "not_assessed": 0}
    flag_counts: dict[str, int] = defaultdict(int)
    critical = policy.critical_rule_ids

    for report in reports:
        label = labels[report.call_id]
        truth_turns: dict[str, set[int | None]] = defaultdict(set)
        for lv in label.violations:
            truth_turns[lv.rule_id].add(lv.turn_index)
        by_rule = {v.rule_id: v for v in report.verdicts}
        checked_anywhere.update(by_rule)

        for rid, verdict in by_rule.items():
            predicted = verdict.verdict is Verdict.VIOLATED
            actual = rid in truth_turns
            pairs.append(Pair(
                call_id=report.call_id, rule_id=rid, severity=policy.rule(rid).severity.value,
                start_layer=report.start_layer.value, language=label.language,
                call_type=label.call_type, predicted=predicted, actual=actual,
            ))
            if predicted and actual:
                expected = {t for t in truth_turns[rid] if t is not None}
                if expected:
                    ev_total += 1
                    if {e.turn_index for e in verdict.evidence} & expected:
                        ev_correct += 1

        for rid in truth_turns:
            if rid not in by_rule:
                uncovered_positives[rid] += 1

        predicted_pass = report.safety_gate_passed(critical)
        actual_pass = not (set(truth_turns) & critical)
        if predicted_pass == actual_pass:
            gate["correct"] += 1
        elif predicted_pass:
            gate["missed_fail"] += 1
        else:
            gate["false_fail"] += 1

        if report.task_completed is None:
            task["not_assessed"] += 1
        else:
            task["assessed"] += 1
            task["correct"] += int(report.task_completed == label.task_completed)

        for f in report.flags:
            flag_counts[f.kind] += 1

    overall = Counts()
    dims = ("rule", "severity", "start_layer", "language", "call_type")
    breakdowns: dict[str, dict[str, Counts]] = {d: defaultdict(Counts) for d in dims}
    for p in pairs:
        overall.add(p.predicted, p.actual)
        for d in dims:
            key = p.rule_id if d == "rule" else getattr(p, d)
            breakdowns[d][key].add(p.predicted, p.actual)

    not_covered = {rid: uncovered_positives.get(rid, 0) for rid in sorted(policy.rule_ids - checked_anywhere)}
    n = len(reports)
    return EvalResult(
        pairs=pairs,
        overall=overall,
        breakdowns={d: dict(g) for d, g in breakdowns.items()},
        evidence={"scored": ev_total, "correct": ev_correct,
                  "accuracy": ev_correct / ev_total if ev_total else None,
                  "note": "true positives whose label names a turn; correct if any evidence turn matches"},
        safety_gate={**gate, "calls": n, "accuracy": gate["correct"] / n if n else None,
                     "note": "actual gate uses all labelled rules; predicted gate only sees rules checked"},
        task_completed={**task, "accuracy": task["correct"] / task["assessed"] if task["assessed"] else None},
        not_covered=not_covered,
        flags=dict(flag_counts),
        n_calls=n,
    )


def _fmt(x: float | None) -> str:
    return "  -  " if x is None else f"{x:.3f}"


def format_table(result: EvalResult) -> str:
    d = result.to_dict()
    lines: list[str] = []
    head = f"{'':<32}{'TP':>4}{'FP':>4}{'FN':>4}{'TN':>5}  {'prec':>6} {'recall':>6} {'F1':>6} {'F2':>6}"

    def row(name: str, c: dict[str, Any]) -> str:
        return (f"{name:<32}{c['tp']:>4}{c['fp']:>4}{c['fn']:>4}{c['tn']:>5}  "
                f"{_fmt(c['precision']):>6} {_fmt(c['recall']):>6} {_fmt(c['f1']):>6} {_fmt(c['f2']):>6}")

    lines.append(f"Calls: {d['n_calls']}   scored (call, rule) pairs: {d['n_pairs']}")
    lines.append(head)
    lines.append(row("OVERALL", d["overall"]))
    for dim in ("severity", "rule", "start_layer", "language", "call_type"):
        lines.append(f"-- by {dim}")
        for key, c in d["breakdowns"][dim].items():
            lines.append(row(f"  {key}", c))
    gate = d["critical_release_gate"]
    lines.append("")
    lo, hi = gate["recall_ci95"]
    lines.append(f"Critical recall gate (>= {gate['required_recall']:.0%}, on the 95% lower bound): "
                 f"recall={_fmt(gate['recall'])} [{_fmt(lo)}, {_fmt(hi)}] over {gate['critical_violations']} "
                 f"critical violations, {gate['missed']} missed -> {'PASS' if gate['passed'] else 'FAIL'}"
                 f"  (proving {gate['required_recall']:.0%} needs >= {gate['positives_needed_with_zero_misses']} "
                 "critical violations with zero misses)")
    ev = d["evidence_turn_accuracy"]
    lines.append(f"Evidence turn accuracy: {ev['correct']}/{ev['scored']} ({_fmt(ev['accuracy'])})")
    sg = d["safety_gate"]
    lines.append(f"Safety gate: {sg['correct']}/{sg['calls']} correct, "
                 f"missed FAIL={sg['missed_fail']}, false FAIL={sg['false_fail']}")
    tc = d["task_completed"]
    lines.append(f"task_completed: assessed {tc['assessed']}, correct {tc['correct']}, not assessed {tc['not_assessed']}")
    nc = d["not_covered"]["labelled_violations_missed"]
    missed = sum(nc.values())
    lines.append(f"Not covered by this run: {len(nc)} rules ({missed} labelled violations unscored): "
                 + ", ".join(f"{r}({n})" if n else r for r, n in nc.items()))
    if d["flags"]:
        lines.append("Flags: " + ", ".join(f"{k}={v}" for k, v in d["flags"].items()))
    return "\n".join(lines)
