"""Side-by-side comparison of two eval metrics.json files.

    python scripts/compare_runs.py OLD/metrics.json NEW/metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(p: str) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def f(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def row(name: str, a, b) -> None:
    print(f"  {name:<34} {f(a):>10} {f(b):>10}")


def main() -> None:
    old, new = load(sys.argv[1]), load(sys.argv[2])
    print(f"  {'metric':<34} {'old':>10} {'new':>10}")

    print("OVERALL")
    for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "f2"):
        row(k, old["overall"][k], new["overall"][k])

    print("CRITICAL RELEASE GATE")
    og, ng = old["critical_release_gate"], new["critical_release_gate"]
    for k in ("critical_violations", "missed", "recall"):
        row(k, og[k], ng[k])
    row("recall 95% CI low", og["recall_ci95"][0], ng["recall_ci95"][0])
    row("gate passed", og["passed"], ng["passed"])

    for dim in ("severity", "language", "call_type"):
        print(f"BY {dim.upper()} (precision / recall / f2)")
        keys = sorted(set(old["breakdowns"].get(dim, {})) | set(new["breakdowns"].get(dim, {})))
        for k in keys:
            o, n = old["breakdowns"][dim].get(k, {}), new["breakdowns"][dim].get(k, {})
            for m in ("precision", "recall", "f2"):
                row(f"{k} {m}", o.get(m), n.get(m))

    print("EVIDENCE / SAFETY GATE")
    for k, v in new["evidence_turn_accuracy"].items():
        if not isinstance(v, (dict, list)):
            row(f"evidence {k}", old["evidence_turn_accuracy"].get(k), v)
    for k, v in new["safety_gate"].items():
        if not isinstance(v, (dict, list)):
            row(f"safety {k}", old["safety_gate"].get(k), v)

    print("CALIBRATION")
    for k, v in (new.get("calibration") or {}).items():
        if not isinstance(v, (dict, list)):
            row(k, (old.get("calibration") or {}).get(k), v)

    print("COST / SPEED / ROUTING")
    oo, no = old["ops"], new["ops"]
    row("tokens per call mean", oo["llm_tokens_per_call"]["mean"], no["llm_tokens_per_call"]["mean"])
    row("tokens per call p50", oo["llm_tokens_per_call"]["p50"], no["llm_tokens_per_call"]["p50"])
    row("tokens per call p99", oo["llm_tokens_per_call"]["p99"], no["llm_tokens_per_call"]["p99"])
    row("latency p50 (s)", oo["latency_ms"]["p50"] / 1000, no["latency_ms"]["p50"] / 1000)
    row("latency p99 (s)", oo["latency_ms"]["p99"] / 1000, no["latency_ms"]["p99"] / 1000)
    row("escalations per call", oo["escalations_per_call"], no["escalations_per_call"])
    row("review items per call", oo["review_items_per_call"], no["review_items_per_call"])
    row("calls with review", oo["calls_with_review"], no["calls_with_review"])
    for k in sorted(set(oo["decided_by_split"]) | set(no["decided_by_split"])):
        row(f"decided by {k}", oo["decided_by_split"].get(k, 0.0), no["decided_by_split"].get(k, 0.0))
    for k in sorted(set(oo["escalation_reasons"]) | set(no["escalation_reasons"])):
        row(f"escalation: {k}", oo["escalation_reasons"].get(k, 0), no["escalation_reasons"].get(k, 0))

    print("PER-RULE ERRORS (fp/fn)")
    rules = sorted(set(old["breakdowns"]["rule"]) | set(new["breakdowns"]["rule"]))
    for r in rules:
        o, n = old["breakdowns"]["rule"].get(r, {}), new["breakdowns"]["rule"].get(r, {})
        if o.get("fp") or o.get("fn") or n.get("fp") or n.get("fn"):
            row(r, f"{o.get('fp', 0)}/{o.get('fn', 0)}", f"{n.get('fp', 0)}/{n.get('fn', 0)}")


if __name__ == "__main__":
    main()
