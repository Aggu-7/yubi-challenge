"""python -m voiceaudit.eval <data_dir>  ->  metrics table on stdout + out/metrics.json

<data_dir> holds calls/*.json and labels.json. Labels are read only here, after
the audit has produced its reports.

  --mode pipeline   full pipeline (Layer 0 + routed LLM layers), default
  --mode layer0     Layer 0 only (no AI)
  --config PATH     pipeline config (default config/default.yaml: fake provider, offline)
  --repeat N        audit every call N times and report the verdict flip rate
  --db PATH         also store results in SQLite (idempotent per call x rule)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from voiceaudit.config import load_config
from voiceaudit.eval.analysis import calibration, consistency, ops_stats, score_histograms, threshold_search
from voiceaudit.eval.metrics import evaluate, format_table
from voiceaudit.layers.layer0 import layer0_report
from voiceaudit.policy import DEFAULT_RULES_PATH, load_calls, load_labels, load_policy


def _fmt(x) -> str:
    return "-" if x is None else f"{x:.1f}" if isinstance(x, float) else str(x)


def format_ops(ops: dict, cons: dict | None, thresholds: dict) -> str:
    lines = [
        "",
        f"Latency ms: p50={_fmt(ops['latency_ms']['p50'])} p99={_fmt(ops['latency_ms']['p99'])}   "
        f"LLM tokens/call: mean={_fmt(ops['llm_tokens_per_call']['mean'])} p99={_fmt(ops['llm_tokens_per_call']['p99'])}   "
        f"transcript tokens: p50={_fmt(ops['transcript_tokens']['p50'])} p90={_fmt(ops['transcript_tokens']['p90'])}",
        "Start layer split: " + ", ".join(f"{k}={v:.0%}" for k, v in ops["start_layer_split"].items()),
        "Decided by: " + ", ".join(f"{k}={v:.0%}" for k, v in ops["decided_by_split"].items()),
        f"Escalations/call: {ops['escalations_per_call']:.2f} "
        + "(" + ", ".join(f"{k}={v}" for k, v in ops["escalation_reasons"].items()) + ")",
        f"Review queue: {ops['calls_with_review']} calls, {ops['review_items_per_call']:.2f} items/call",
    ]
    if cons and cons.get("flip_rate") is not None:
        lines.append(f"Judge consistency over {cons['repeats']} runs: flip rate {cons['flip_rate']:.3f} "
                     f"({cons['pairs']} pairs)")
    tuned = {r: t for r, t in thresholds.items() if t.get("threshold") is not None}
    if tuned:
        lines.append("F2-optimal thresholds (critical): "
                     + ", ".join(f"{r}={t['threshold']:.2f}" for r, t in tuned.items()))
    return "\n".join(lines)


def build_payload(reports, labels, policy, mode: str = "pipeline", cons: dict | None = None) -> dict:
    """Everything the metrics JSON (and the dashboard) needs, from finished reports."""
    result = evaluate(reports, labels, policy)
    return {
        "mode": mode,
        **result.to_dict(),
        "ops": ops_stats(reports),
        "consistency": cons,
        "score_histograms": score_histograms(reports, labels),
        "calibration": calibration(reports, labels),
        "thresholds_f2_critical": threshold_search(reports, labels, policy),
        "_result": result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m voiceaudit.eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path, nargs="?", default=Path("data/samples"))
    parser.add_argument("--policy", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--mode", choices=("pipeline", "layer0"), default="pipeline")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("out/metrics.json"))
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    policy = load_policy(args.policy)
    calls = load_calls(args.data_dir / "calls")
    if not calls:
        parser.error(f"no calls found in {args.data_dir / 'calls'}")

    if args.mode == "layer0":
        def audit(call):
            return layer0_report(call, policy)
    else:
        from voiceaudit.pipeline import Pipeline

        audit = Pipeline(policy, load_config(args.config)).audit

    reports = [audit(c) for c in calls]
    labels = load_labels(args.data_dir / "labels.json")
    cons = consistency(audit, calls, args.repeat) if args.repeat > 1 else None
    payload = build_payload(reports, labels, policy, args.mode, cons)
    result = payload.pop("_result")

    if args.db:
        from voiceaudit.store import Store

        store = Store(args.db)
        sev = {r.id: r.severity for r in policy.rules}
        for r in reports:
            store.save(r, sev, policy.critical_rule_ids)
        store.close()

    print(f"mode: {args.mode}")
    print(format_table(result))
    print(format_ops(payload["ops"], cons, payload["thresholds_f2_critical"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
