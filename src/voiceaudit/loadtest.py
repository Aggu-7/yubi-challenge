"""100k-call load test: queue -> workers -> Layer 0 + router + judge -> store, with the fake judge.

    python -m voiceaudit.loadtest --n 100000 --workers 4 --backend redis   # separate worker processes
    python -m voiceaudit.loadtest --n 2000 --workers 4                     # in-memory queue, threads

What it measures (everything except LLM inference, which the fake provider stands in for):
throughput, per-call latency p50/p99, and the queue invariant at scale: every call ends up
stored or dead-lettered, none lost. A progress line is printed for every ``--every``-th call.

Calls come from the synthetic generator (seeded, realistic call-type and length mix); ids are
re-numbered so 100k calls stay unique. With the Redis backend every worker is its own
process writing its own SQLite shard (SQLite allows one writer at a time; a production
deployment would write to one Postgres). With the memory backend workers are threads in
this process, which share one CPU lock, so that mode shows correctness, not scaling.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sqlite3
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from voiceaudit.queue.worker import QueueConfig

GEN_CHUNK = 2_000


# --- generation ---------------------------------------------------------------------------


def _gen_chunk(args: tuple[str, int, int, int]) -> list[str]:
    """Generate one chunk of calls; return them as JSON strings with globally unique ids."""
    from voiceaudit.datagen.__main__ import generate

    profile, chunk, n, seed = args
    _, accepted, _ = generate(profile, n, seed + chunk)
    out = []
    for k, b in enumerate(accepted):
        call = b.call
        call["metadata"]["call_id"] = f"LT{chunk:03d}-{k:05d}"
        out.append(json.dumps(call, ensure_ascii=False))
    return out


def generate_calls(profile: str, n: int, seed: int, procs: int) -> list[str]:
    chunks = [(profile, i, min(GEN_CHUNK, n - i * GEN_CHUNK), seed) for i in range((n + GEN_CHUNK - 1) // GEN_CHUNK)]
    calls: list[str] = []
    with ProcessPoolExecutor(max_workers=procs) as ex:
        for part in ex.map(_gen_chunk, chunks):
            calls.extend(part)
            print(f"  generated {len(calls):,}/{n:,}", flush=True)
    return calls[:n]


# --- workers ------------------------------------------------------------------------------


class _Tap:
    """Wraps the pipeline: keeps the last report so the progress line can describe the call."""

    def __init__(self, pipeline) -> None:
        self.inner, self.policy, self.last = pipeline, pipeline.policy, None

    def audit(self, call):
        self.last = self.inner.audit(call)
        return self.last


def progress_line(n_done: int, n_total: int, report, started: float) -> str:
    el = time.monotonic() - started
    found = [v.rule_id for v in report.violations()]
    return (f"[{n_done:>7,}/{n_total:,}] {report.call_id} start={report.start_layer} "
            f"violations={len(found)}{' ' + ','.join(found[:4]) if found else ''}"
            f"{'...' if len(found) > 4 else ''} | {report.latency_ms:.1f} ms | "
            f"{n_done / el:,.0f} calls/s overall | {el:,.0f}s")


def _worker_loop(name: str, backend, store, counter, lock, n_total: int, every: int, started: float,
                 stop, cfg: QueueConfig, config_path: str | None) -> dict:
    from voiceaudit.config import load_config
    from voiceaudit.pipeline import Pipeline
    from voiceaudit.policy import DEFAULT_RULES_PATH, load_policy
    from voiceaudit.queue.worker import Worker

    tap = _Tap(Pipeline(load_policy(DEFAULT_RULES_PATH), load_config(Path(config_path) if config_path else None)))
    w = Worker(name, backend, tap, store, cfg)
    while not stop.is_set():
        for m in w.poll(block_ms=200):
            if w.handle(m):
                with lock:
                    counter.value += 1
                    done = counter.value
                if done % every == 0 or done == n_total:
                    print(progress_line(done, n_total, tap.last, started), flush=True)
    s = w.stats
    return {"processed": s.processed, "failed_attempts": s.failed_attempts, "dead_lettered": s.dead_lettered,
            "reclaimed": s.reclaimed, "lost_leases": s.lost_leases, "errors": dict(s.errors)}


def _process_main(i: int, redis_url: str, shard: str, counter, lock, n_total: int, every: int, started: float,
                  stop, cfg: QueueConfig, config_path: str | None, results) -> None:
    from voiceaudit.queue.backend import RedisStream
    from voiceaudit.store import Store

    store = Store(shard)
    try:
        results.put((i, _worker_loop(f"worker-{i}", RedisStream(redis_url), store, counter, lock, n_total, every,
                                     started, stop, cfg, config_path)))
    finally:
        store.close()


# --- report -------------------------------------------------------------------------------


def summarize(shards: list[Path], expected_ids: set[str], dlq_ids: list[str], wall_s: float, n_workers: int,
              backend: str, gen_s: float) -> dict:
    rows, verdict_rows = [], Counter()
    seen: Counter = Counter()
    for p in shards:
        con = sqlite3.connect(p)
        for cid, layer, lat, tok, gate in con.execute(
                "SELECT call_id, start_layer, latency_ms, tokens_used, safety_gate_passed FROM calls"):
            seen[cid] += 1
            rows.append((cid, layer, lat, tok, gate))
        for sev, n in con.execute("SELECT severity, COUNT(*) FROM verdicts WHERE verdict='violated' GROUP BY severity"):
            verdict_rows[sev] += n
        con.close()
    stored = set(seen)
    lats = sorted(r[2] for r in rows)
    q = statistics.quantiles(lats, n=100) if len(lats) > 1 else [0.0] * 99
    n = len(expected_ids)
    lost = expected_ids - stored - set(dlq_ids)
    per_s = n / wall_s if wall_s else 0.0
    return {
        "calls": n, "backend": backend, "workers": n_workers, "generation_s": round(gen_s, 1),
        "wall_s": round(wall_s, 1), "calls_per_s": round(per_s, 1),
        "hours_for_100k": round(100_000 / per_s / 3600, 2) if per_s else None,
        "headroom_vs_100k_per_day": round(per_s * 86_400 / 100_000, 1) if per_s else None,
        "latency_ms": {"p50": round(q[49], 2), "p90": round(q[89], 2), "p99": round(q[98], 2),
                       "max": round(lats[-1], 2) if lats else 0.0},
        "invariant": {"stored": len(stored), "dead_lettered": len(dlq_ids), "lost": len(lost),
                      "stored_and_dead": len(stored & set(dlq_ids)),
                      "stored_in_two_shards": sum(1 for c in seen.values() if c > 1),
                      "unexpected_ids": len(stored - expected_ids)},
        "start_layer_split": {k: round(v / max(len(rows), 1), 3) for k, v in sorted(Counter(r[1] for r in rows).items())},
        "safety_gate_fail_rate": round(sum(1 for r in rows if not r[4]) / max(len(rows), 1), 3),
        "violations_per_1k_calls": {k: round(v * 1000 / max(len(rows), 1), 1) for k, v in sorted(verdict_rows.items())},
        "judge": "fake provider (deterministic keyword judge): LLM inference time and cost are NOT included",
    }


def format_summary(s: dict) -> str:
    inv, lat = s["invariant"], s["latency_ms"]
    ok = inv["lost"] == 0 and inv["stored_and_dead"] == 0 and inv["unexpected_ids"] == 0
    return "\n".join([
        f"== {s['calls']:,} calls, {s['workers']} workers ({s['backend']}), {s['wall_s']:,}s "
        f"-> {s['calls_per_s']:,} calls/s",
        f"   100k calls take {s['hours_for_100k']} h; capacity = {s['headroom_vs_100k_per_day']}x a 100k/day load",
        f"   latency per call: p50 {lat['p50']} ms, p90 {lat['p90']} ms, p99 {lat['p99']} ms, max {lat['max']} ms",
        f"   invariant {'HOLDS' if ok else 'BROKEN'}: stored {inv['stored']:,}, dead-lettered {inv['dead_lettered']}, "
        f"lost {inv['lost']}, stored+dead {inv['stored_and_dead']}, re-delivered to 2 shards "
        f"{inv['stored_in_two_shards']}",
        f"   start layer: {s['start_layer_split']}  safety-gate FAIL rate {s['safety_gate_fail_rate']:.1%}",
        f"   violations per 1k calls: {s['violations_per_1k_calls']}",
        f"   ({s['judge']})",
    ])


# --- main ---------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m voiceaudit.loadtest", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--backend", choices=("memory", "redis"), default="memory")
    p.add_argument("--redis-url", default=os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    p.add_argument("--profile", default="meridian_v1")
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--every", type=int, default=100, help="print a progress line every N calls")
    p.add_argument("--config", default=None, help="pipeline config (default: fake provider)")
    p.add_argument("--gen-procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", type=Path, default=Path("out/loadtest"))
    args = p.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("shard-*.db*"):
        old.unlink()
    suffix = os.urandom(3).hex()
    cfg = QueueConfig(stream=f"loadtest:{suffix}", dlq=f"loadtest:{suffix}:dlq", group="auditors",
                      max_deliveries=3, min_idle_ms=30_000, batch=16, block_ms=200)

    print(f"generating {args.n:,} calls ({args.profile}, seed {args.seed}, {args.gen_procs} processes)...", flush=True)
    t0 = time.monotonic()
    payloads = generate_calls(args.profile, args.n, args.seed, args.gen_procs)
    gen_s = time.monotonic() - t0
    ids = [json.loads(s)["metadata"]["call_id"] for s in payloads]
    assert len(set(ids)) == len(ids), "generated call ids must be unique"
    print(f"generated {len(payloads):,} calls in {gen_s:.0f}s", flush=True)

    if args.backend == "redis":
        from voiceaudit.queue.backend import RedisStream

        backend = RedisStream(args.redis_url)
    else:
        from voiceaudit.queue.backend import MemoryStream

        backend = MemoryStream()
    backend.ensure_group(cfg.stream, cfg.group)
    t0 = time.monotonic()
    backend.add_many(cfg.stream, [{"call_id": cid, "call": s} for cid, s in zip(ids, payloads)])
    print(f"enqueued {len(payloads):,} calls in {time.monotonic() - t0:.0f}s on {cfg.stream}", flush=True)
    del payloads

    n = len(ids)
    shards = [args.out / f"shard-{i}.db" for i in range(args.workers)]
    started = time.monotonic()
    if args.backend == "redis":
        ctx = mp.get_context("spawn")
        counter, lock, stop, results = ctx.Value("q", 0), ctx.Lock(), ctx.Event(), ctx.Queue()
        procs = [ctx.Process(target=_process_main, args=(i, args.redis_url, str(shards[i]), counter, lock, n,
                                                          args.every, started, stop, cfg, args.config, results))
                 for i in range(args.workers)]
        for pr in procs:
            pr.start()
        while not backend.backlog(cfg.stream, cfg.group).drained:
            time.sleep(0.2)
        wall = time.monotonic() - started
        stop.set()
        worker_stats = dict(results.get(timeout=60) for _ in procs)
        for pr in procs:
            pr.join(timeout=30)
    else:
        import threading

        from voiceaudit.store import Store

        store = Store(shards[0])
        shards = shards[:1]
        counter = type("C", (), {"value": 0})()
        lock, stop, out = threading.Lock(), threading.Event(), {}
        threads = [threading.Thread(target=lambda i=i: out.__setitem__(i, _worker_loop(
            f"worker-{i}", backend, store, counter, lock, n, args.every, started, stop, cfg, args.config)))
            for i in range(args.workers)]
        for t in threads:
            t.start()
        while not backend.backlog(cfg.stream, cfg.group).drained:
            time.sleep(0.2)
        wall = time.monotonic() - started
        stop.set()
        for t in threads:
            t.join()
        store.close()
        worker_stats = out

    dlq_ids = [m.fields.get("call_id") for m in backend.entries(cfg.dlq)]
    summary = summarize(shards, set(ids), dlq_ids, wall, args.workers, args.backend, gen_s)
    summary["worker_stats"] = worker_stats
    if args.backend == "redis":
        backend.r.delete(cfg.stream, cfg.dlq)  # don't leave 100k messages in the user's Redis
    print(format_summary(summary), flush=True)
    report = args.out / f"report_{args.backend}_{args.workers}w_{n}.json"
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {report}")
    return 0 if summary["invariant"]["lost"] == 0 and summary["invariant"]["stored_and_dead"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
