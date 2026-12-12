"""python -m voiceaudit.eval <data_dir>  ->  metrics table on stdout + out/metrics.json

<data_dir> holds calls/*.json and labels.json. Labels are never passed to the
pipeline: they are only compared with each report after the audit returned it.

  --mode pipeline   full pipeline (Layer 0 + routed LLM layers), default
  --mode layer0     Layer 0 only (no AI)
  --config PATH     pipeline config (default config/default.yaml: fake provider, offline)
  --repeat N        audit every call N times and report the verdict flip rate
  --db PATH         also store results in SQLite (idempotent per call x rule)
  --quiet           no per-call progress lines / LLM request log on stderr
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from voiceaudit.config import load_config
from voiceaudit.eval.analysis import (calibration, consistency, ops_stats, pr_curve, score_histograms,
                                      threshold_search)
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


def progress_line(i: int, n: int, report, label, critical: set[str], elapsed_s: float) -> str:
    """One line per audited call: what was found vs the answer key, so a long live run shows progress."""
    found = {v.rule_id for v in report.violations()}
    truth = {v.rule_id for v in label.violations} if label else set()
    missed, extra = sorted(truth - found), sorted(found - truth)
    crit_missed = [r for r in missed if r in critical]
    held = sum(1 for v in report.verdicts if v.decided_by == "human")
    parts = [f"[{i}/{n}] {report.call_id}", f"start={report.start_layer}",
             f"tokens={report.tokens_used}", f"{report.latency_ms / 1000:.0f}s",
             f"caught {len(truth & found)}/{len(truth)}"]
    if label is not None:
        parts.append(f"critical missed: {','.join(crit_missed) or 'none'}")
        if missed and missed != crit_missed:
            parts.append(f"other missed: {','.join(r for r in missed if r not in critical)}")
        parts.append(f"false flags: {','.join(extra) or 'none'}")
    if held:
        parts.append(f"held for human={held}")
    parts.append(f"elapsed {elapsed_s / 60:.1f} min")
    return " | ".join(parts)


def build_payload(reports, labels, policy, mode: str = "pipeline", cons: dict | None = None,
                  target_recall: float = 0.98) -> dict:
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
        "thresholds_recall_target": {"target": target_recall,
                                     "rules": threshold_search(reports, labels, policy, target_recall=target_recall)},
        "pr_curve_critical": pr_curve(reports, labels, policy),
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
    parser.add_argument("--target-recall", type=float, default=0.98,
                        help="recall target for the per-rule threshold search (critical rules)")
    parser.add_argument("--write-config", type=Path, default=None,
                        help="write a copy of --config with escalation.rule_low set to the recall-target "
                             "thresholds found on THIS data (run on the tune split only)")
    parser.add_argument("--quiet", action="store_true", help="no per-call progress or LLM request log")
    args = parser.parse_args(argv)
    if not args.quiet:
        logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="  %(asctime)s %(message)s",
                            datefmt="%H:%M:%S")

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

    labels = load_labels(args.data_dir / "labels.json")
    critical = policy.critical_rule_ids
    reports, t0 = [], time.monotonic()
    for i, call in enumerate(calls, 1):
        reports.append(audit(call))
        if not args.quiet:
            print(progress_line(i, len(calls), reports[-1], labels.get(call.call_id), critical,
                                time.monotonic() - t0), file=sys.stderr, flush=True)
    cons = consistency(audit, calls, args.repeat) if args.repeat > 1 else None
    payload = build_payload(reports, labels, policy, args.mode, cons, args.target_recall)
    result = payload.pop("_result")
    if args.write_config:
        import yaml

        cfg = load_config(args.config).model_dump(mode="json")
        esc = cfg["escalation"]
        default_low = esc["critical_low"] if esc["critical_low"] is not None else esc["low"]
        # only ever STRICTER than the current clean bar: a threshold above it would loosen the rule
        esc["rule_low"] = {
            rid: round(min(r["threshold"], default_low), 4)
            for rid, r in payload["thresholds_recall_target"]["rules"].items()
            if r.get("threshold") is not None and r["threshold"] < default_low}
        args.write_config.parent.mkdir(parents=True, exist_ok=True)
        header = (f"# Generated by `python -m voiceaudit.eval {args.data_dir} --target-recall {args.target_recall} "
                  f"--write-config`.\n# rule_low = per critical rule, the highest score threshold that reached "
                  f"{args.target_recall:.0%} recall on that data.\n")
        args.write_config.write_text(header + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"wrote {args.write_config}")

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
