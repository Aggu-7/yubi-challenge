import pytest

from voiceaudit.eval.analysis import calibration, consistency, ops_stats, percentile, score_histograms, threshold_search
from voiceaudit.models import CallLabel, CallReport, Evidence, Layer, RuleVerdict, Verdict


def rv(cid, rid, violated, conf):
    ev = (Evidence(turn_index=0, quote="x y"),) if violated else ()
    return RuleVerdict(call_id=cid, rule_id=rid, verdict=Verdict.VIOLATED if violated else Verdict.OK,
                       confidence=conf, evidence=ev, decided_by=Layer.L1)


def rep(cid, *verdicts, latency=10.0, tokens=100, start=Layer.L1):
    return CallReport(call_id=cid, policy_version="1.0", start_layer=start, verdicts=verdicts,
                      latency_ms=latency, tokens_used=tokens)


def lab(cid, *rules):
    return CallLabel(call_id=cid, call_type="x", language="en", task_completed=True,
                     violations=[{"rule_id": r} for r in rules])


def test_percentile_nearest_rank():
    vals = list(range(1, 101))
    assert percentile(vals, 50) == 50 and percentile(vals, 99) == 99 and percentile([], 50) is None


def test_ops_stats():
    reports = [rep("A", rv("A", "COL-14", False, 0.9), latency=10, tokens=100),
               rep("B", rv("B", "COL-14", False, 0.9), latency=30, tokens=300, start=Layer.L2)]
    ops = ops_stats(reports)
    assert ops["latency_ms"]["p50"] == 10 and ops["latency_ms"]["p99"] == 30
    assert ops["start_layer_split"] == {"layer1": 0.5, "layer2": 0.5}
    assert ops["llm_tokens_per_call"]["mean"] == 200


def test_consistency_flip_rate():
    from conftest import make_call

    call = make_call("Hello.")
    outputs = iter([True, False, True])
    audit = lambda c: rep(c.call_id, rv(c.call_id, "COL-14", next(outputs), 0.9))  # noqa: E731
    out = consistency(audit, [call], 3)
    assert out["flip_rate"] == 1.0 and out["by_rule"] == {"COL-14": 1.0}
    assert consistency(audit, [call], 1)["flip_rate"] is None


def test_histograms_and_calibration():
    reports = [rep("A", rv("A", "COL-14", True, 0.95)), rep("B", rv("B", "COL-14", False, 0.95)),
               rep("C", rv("C", "COL-14", True, 0.95))]
    labels = {"A": lab("A", "COL-14"), "B": lab("B"), "C": lab("C")}
    h = score_histograms(reports, labels)["by_rule"]["COL-14"]
    assert h["violated"][9] == 1 and h["clean"][9] == 1 and h["clean"][0] == 1
    cal = calibration(reports, labels)
    top = next(b for b in cal["curve"] if b["bin"][0] == 0.9)
    assert top["n"] == 2 and top["observed_rate"] == 0.5
    assert cal["ece"] == pytest.approx((2 / 3) * 0.45 + (1 / 3) * 0.05)


def test_threshold_search_prefers_recall(policy):
    scores = [("A", 0.9, True), ("B", 0.4, True), ("C", 0.3, False), ("D", 0.1, False)]
    reports = [rep(c, rv(c, "COL-14", s >= 0.5, s if s >= 0.5 else 1 - s)) for c, s, _ in scores]
    labels = {c: lab(c, *(["COL-14"] if a else [])) for c, _, a in scores}
    out = threshold_search(reports, labels, policy, {"COL-14"})
    assert out["COL-14"]["threshold"] == pytest.approx(0.4)
    assert out["COL-14"]["recall"] == 1.0


def _scored(policy, scores):
    reports = [rep(c, rv(c, "COL-14", sc >= 0.5, sc if sc >= 0.5 else 1 - sc)) for c, sc, _ in scores]
    labels = {c: lab(c, *(["COL-14"] if a else [])) for c, _, a in scores}
    return reports, labels


def test_recall_target_picks_most_precise_threshold_meeting_target(policy):
    scores = [("A", 0.9, True), ("B", 0.4, True), ("C", 0.6, False), ("D", 0.3, False), ("E", 0.1, False)]
    reports, labels = _scored(policy, scores)
    out = threshold_search(reports, labels, policy, {"COL-14"}, target_recall=0.98)["COL-14"]
    assert out["threshold"] == pytest.approx(0.4) and out["recall"] == 1.0
    assert out["flagged"] == 3 and out["precision"] == pytest.approx(2 / 3)
    half = threshold_search(reports, labels, policy, {"COL-14"}, target_recall=0.5)["COL-14"]
    assert half["threshold"] == pytest.approx(0.9) and half["precision"] == 1.0


def test_pr_curve_is_monotone_in_threshold(policy):
    from voiceaudit.eval.analysis import pr_curve

    scores = [("A", 0.9, True), ("B", 0.4, True), ("C", 0.6, False), ("D", 0.3, False)]
    reports, labels = _scored(policy, scores)
    pts = pr_curve(reports, labels, policy, {"COL-14"})
    assert [p["threshold"] for p in pts] == sorted(p["threshold"] for p in pts)
    assert pts[0]["recall"] == 1.0 and pts[0]["flagged"] == 4
    assert all(a["recall"] >= b["recall"] for a, b in zip(pts, pts[1:]))
