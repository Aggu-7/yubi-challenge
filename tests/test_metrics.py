import json

import pytest

from voiceaudit.eval.__main__ import main
from voiceaudit.eval.metrics import Counts, evaluate
from voiceaudit.models import CallLabel, CallReport, Evidence, Layer, RuleVerdict, Verdict


def v(call_id, rule_id, violated, turn=None):
    ev = (Evidence(turn_index=turn, quote="x"),) if turn is not None else ()
    return RuleVerdict(call_id=call_id, rule_id=rule_id, verdict=Verdict.VIOLATED if violated else Verdict.OK,
                       confidence=0.9, evidence=ev, decided_by=Layer.L0)


def report(call_id, *verdicts, task=None):
    return CallReport(call_id=call_id, policy_version="1.0", start_layer=Layer.L0,
                      verdicts=verdicts, task_completed=task)


def label(call_id, *viols, task=True, lang="en"):
    return CallLabel(call_id=call_id, call_type="x", language=lang, task_completed=task,
                     violations=[{"rule_id": r, "turn_index": t} for r, t in viols])


def test_counts_math():
    c = Counts(tp=8, fp=2, fn=2, tn=88)
    assert c.precision == 0.8 and c.recall == 0.8
    assert c.f_beta(1) == pytest.approx(0.8)
    assert c.f_beta(2) == pytest.approx(0.8)
    c = Counts(tp=1, fp=0, fn=3)
    assert c.f_beta(2) == pytest.approx(5 * 1 * 0.25 / (4 * 1 + 0.25))


def test_undefined_metrics_are_none_not_zero():
    c = Counts(tn=5)
    assert c.precision is None and c.recall is None and c.f_beta(2) is None


def test_pairs_and_confusion(policy):
    reports = [
        report("A", v("A", "COL-14", True, 3), v("A", "COL-01", False)),
        report("B", v("B", "COL-14", True, 1), v("B", "COL-01", False)),
    ]
    labels = {"A": label("A", ("COL-14", 3)), "B": label("B", ("COL-01", None))}
    r = evaluate(reports, labels, policy)
    assert len(r.pairs) == 4
    assert (r.overall.tp, r.overall.fp, r.overall.fn, r.overall.tn) == (1, 1, 1, 1)
    assert r.breakdowns["rule"]["COL-01"].fn == 1
    assert r.evidence["correct"] == 1 and r.evidence["scored"] == 1


def test_unchecked_rules_reported_not_scored(policy):
    reports = [report("A", v("A", "COL-14", False))]
    labels = {"A": label("A", ("COL-34", 5))}
    r = evaluate(reports, labels, policy)
    assert len(r.pairs) == 1 and r.overall.fn == 0
    assert r.not_covered["COL-34"] == 1
    assert "COL-14" not in r.not_covered


def test_wrong_evidence_turn_counted(policy):
    reports = [report("A", v("A", "COL-14", True, 2))]
    r = evaluate(reports, {"A": label("A", ("COL-14", 6))}, policy)
    assert r.evidence["correct"] == 0 and r.evidence["scored"] == 1


def test_safety_gate_and_task(policy):
    reports = [report("A", v("A", "COL-14", False), task=True), report("B", v("B", "COL-14", True, 0))]
    labels = {"A": label("A", ("COL-22", 4), task=False), "B": label("B")}
    r = evaluate(reports, labels, policy)
    assert r.safety_gate["missed_fail"] == 1  # A truly fails on an unchecked critical rule
    assert r.safety_gate["false_fail"] == 1
    assert r.task_completed == {"assessed": 1, "correct": 0, "not_assessed": 1, "accuracy": 0.0}


def test_missing_label_is_an_error(policy):
    with pytest.raises(ValueError, match="no label"):
        evaluate([report("Z")], {}, policy)


def test_breakdown_by_language(policy):
    reports = [report("A", v("A", "COL-14", True, 0)), report("B", v("B", "COL-14", False))]
    labels = {"A": label("A", ("COL-14", 0), lang="hinglish"), "B": label("B", lang="en")}
    r = evaluate(reports, labels, policy)
    assert r.breakdowns["language"]["hinglish"].tp == 1
    assert r.breakdowns["language"]["en"].tn == 1


def test_cli_writes_metrics_json(samples_dir, tmp_path, capsys):
    out = tmp_path / "metrics.json"
    assert main([str(samples_dir), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["n_calls"] == 12
    assert {"overall", "breakdowns", "safety_gate", "not_covered", "evidence_turn_accuracy"} <= set(data)
    assert "OVERALL" in capsys.readouterr().out


# --- release gate on the confidence bound ------------------------------------------------

from voiceaudit.eval.metrics import _zero_miss_n, misses_allowed_for, wilson_interval  # noqa: E402


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(89, 96)
    assert abs(lo - 0.857) < 0.001 and abs(hi - 0.964) < 0.001
    assert wilson_interval(0, 0) == (None, None)
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and lo < 0.8  # 10/10 is not proof of 98%


def test_gate_needs_enough_evidence():
    n = _zero_miss_n(0.98)
    assert wilson_interval(n, n)[0] >= 0.98 > wilson_interval(n - 1, n - 1)[0]
    assert misses_allowed_for(0.98, 400) == 2
    assert misses_allowed_for(0.98, 100) is None  # even zero misses in 100 cannot show 98%
