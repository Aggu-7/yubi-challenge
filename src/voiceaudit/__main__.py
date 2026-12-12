"""One-command end-to-end run (what `make run` / `docker run` execute).

    python -m voiceaudit run [--suite NAME ...] [--backend memory|redis] [--workers 4] [--out out]

For each suite: enqueue every call -> worker pool audits them (preprocess, Layer 0,
router, judges, escalation) -> SQLite store -> metrics against the labels (read only
here, never by the auditor) -> HTML dashboard. Default config uses the offline fake
provider: no API keys, no network.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from voiceaudit.config import load_config
from voiceaudit.policy import REPO_ROOT, load_calls, load_labels, load_policy

SUITES = {
    "samples": ("data/samples", "policy/rules_v1.yaml", "12 hand-written calls"),
    "meridian_test": ("data/synthetic/test", "policy/rules_v1.yaml", "held-out synthetic test split"),
    "meridian_hard": ("data/synthetic_hard/test", "policy/rules_v1.yaml", "held-out paraphrases of critical violations"),
    "northwind_v2": ("data/synthetic_v2/test", "policy/rules_v2_northwind.yaml", "second policy (generalisation)"),
}


def run_suite(name: str, out_dir: Path, backend_name: str, workers: int, config: Path | None) -> dict:
    from voiceaudit import dashboard
    from voiceaudit.eval.__main__ import build_payload
    from voiceaudit.pipeline import Pipeline
    from voiceaudit.queue import MemoryStream, QueueConfig, RedisStream, enqueue, run_pool
    from voiceaudit.store import Store

    data, policy_path, desc = SUITES[name]
    data_dir, policy = REPO_ROOT / data, load_policy(REPO_ROOT / policy_path)
    calls = load_calls(data_dir / "calls")
    suite_out = out_dir / name
    suite_out.mkdir(parents=True, exist_ok=True)
    # SQLite commits once per call; on a Docker bind mount (Windows/macOS hosts) each commit is slow,
    # so the store lives on local disk during the run and is copied to the output folder at the end
    work = Path(tempfile.mkdtemp(prefix="voiceaudit-"))
    db = work / "results.db"

    started = time.perf_counter()
    pipeline, store = Pipeline(policy, load_config(config)), Store(db)
    if backend_name == "redis":
        backend = RedisStream(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
        qcfg = QueueConfig(stream=f"voiceaudit:{name}:{int(time.time())}", dlq=f"voiceaudit:{name}:dlq")
    else:
        backend, qcfg = MemoryStream(), QueueConfig()
    enqueue(backend, calls, qcfg)
    pool = run_pool(backend, pipeline, store, workers, qcfg)
    dead = backend.entries(qcfg.dlq)

    reports = [r for c in calls if (r := store.load_report(c.call_id, policy.version)) is not None]
    labels_path = data_dir / "labels.json"
    metrics = None
    if labels_path.exists():
        payload = build_payload(reports, load_labels(labels_path), policy)
        payload.pop("_result")
        metrics = payload
        (suite_out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    page = dashboard.write(suite_out / "dashboard.html", store, policy, metrics,
                           title=f"Voice-agent audit: {name}", subtitle=f"{desc}, {len(calls)} calls")
    store.close()
    shutil.copyfile(db, suite_out / "results.db")
    shutil.rmtree(work, ignore_errors=True)
    wall = time.perf_counter() - started
    summary = {
        "suite": name, "calls": len(calls), "stored": len(reports), "dead_lettered": len(dead),
        "workers": workers, "wall_s": round(wall, 2), "calls_per_s": round(len(calls) / wall, 1),
        "dashboard": str(page),
    }
    if metrics:
        summary.update({
            "precision": round(metrics["overall"]["precision"] or 0, 3),
            "recall": round(metrics["overall"]["recall"] or 0, 3),
            "f2": round(metrics["overall"]["f2"] or 0, 3),
            "critical_recall": round(metrics["critical_release_gate"]["recall"] or 0, 3),
            "critical_gate": "PASS" if metrics["critical_release_gate"]["passed"] else "FAIL",
            "latency_ms_p50": metrics["ops"]["latency_ms"]["p50"],
            "latency_ms_p99": metrics["ops"]["latency_ms"]["p99"],
        })
    assert len(reports) + len(dead) == len(calls), "a call was lost"  # the queue's core invariant
    return summary


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m voiceaudit")
    p.add_argument("command", choices=("run",))
    p.add_argument("--suite", action="append", choices=sorted(SUITES), help="default: all suites")
    p.add_argument("--backend", choices=("memory", "redis"), default="memory")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    providers = sorted({lp.provider for lp in cfg.layers.values()})
    print(f"voiceaudit run: providers={providers} backend={args.backend} workers={args.workers}")
    t0 = time.perf_counter()
    summaries = []
    for name in args.suite or list(SUITES):
        s = run_suite(name, args.out, args.backend, args.workers, args.config)
        summaries.append(s)
        line = (f"[{name}] calls={s['calls']} stored={s['stored']} DLQ={s['dead_lettered']} "
                f"wall={s['wall_s']}s ({s['calls_per_s']} calls/s)")
        if "f2" in s:
            line += (f"  P={s['precision']} R={s['recall']} F2={s['f2']} critical recall={s['critical_recall']} "
                     f"gate={s['critical_gate']}  latency p50={s['latency_ms_p50']:.0f}ms p99={s['latency_ms_p99']:.0f}ms")
        print(line)
        print(f"         dashboard: {s['dashboard']}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"done in {time.perf_counter() - t0:.1f}s -> {args.out / 'run_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
