"""Queue CLI.

    python -m voiceaudit.queue run data/synthetic/test --workers 4            # in-memory, end to end
    python -m voiceaudit.queue run data/synthetic/test --backend redis        # same, through Redis
    python -m voiceaudit.queue enqueue data/synthetic/test --backend redis    # producer only
    python -m voiceaudit.queue worker --name w1 --backend redis               # long-running consumer
    python -m voiceaudit.queue dlq [--requeue] --backend redis                # inspect / retry dead letters
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from voiceaudit.config import load_config
from voiceaudit.policy import DEFAULT_RULES_PATH, load_calls, load_policy
from voiceaudit.queue.backend import MemoryStream, RedisStream, StreamBackend
from voiceaudit.queue.worker import QueueConfig, Worker, enqueue, requeue_dead_letters, run_pool


def _backend(args: argparse.Namespace) -> StreamBackend:
    if args.backend == "redis":
        return RedisStream(args.redis_url)
    return MemoryStream()


def _pipeline_and_store(args: argparse.Namespace):
    from voiceaudit.pipeline import Pipeline
    from voiceaudit.store import Store

    return Pipeline(load_policy(args.policy), load_config(args.config)), Store(args.db)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="voiceaudit.queue")
    p.add_argument("command", choices=("run", "enqueue", "worker", "dlq"))
    p.add_argument("data_dir", type=Path, nargs="?", default=Path("data/samples"))
    p.add_argument("--backend", choices=("memory", "redis"), default="memory")
    p.add_argument("--redis-url", default=os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    p.add_argument("--policy", type=Path, default=DEFAULT_RULES_PATH)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--db", type=Path, default=Path("out/results.db"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", default=f"worker-{os.getpid()}")
    p.add_argument("--max-deliveries", type=int, default=3)
    p.add_argument("--min-idle-ms", type=int, default=30_000)
    p.add_argument("--requeue", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cfg = QueueConfig(max_deliveries=args.max_deliveries, min_idle_ms=args.min_idle_ms)
    backend = _backend(args)

    if args.command == "enqueue":
        ids = enqueue(backend, load_calls(args.data_dir / "calls"), cfg)
        print(f"enqueued {len(ids)} calls on {cfg.stream}")
        return 0

    if args.command == "dlq":
        if args.requeue:
            print(f"requeued {requeue_dead_letters(backend, cfg)} dead letters")
        for m in backend.entries(cfg.dlq):
            print(f"{m.id}  {m.fields.get('call_id')}  deliveries={m.fields.get('deliveries')}  {m.fields.get('error')}")
        return 0

    pipeline, store = _pipeline_and_store(args)
    if args.command == "worker":
        w = Worker(args.name, backend, pipeline, store, cfg)
        print(f"{args.name} consuming {cfg.stream} (Ctrl+C to stop)")
        try:
            while True:
                w.step()
        except KeyboardInterrupt:
            print(f"\n{args.name}: processed={w.stats.processed} dead_lettered={w.stats.dead_lettered}")
        return 0

    calls = load_calls(args.data_dir / "calls")
    enqueue(backend, calls, cfg)
    res = run_pool(backend, pipeline, store, args.workers, cfg)
    dlq = backend.entries(cfg.dlq)
    stored = store.count_calls(pipeline.policy.version)
    print(f"enqueued={len(calls)} processed={res.processed} dead_lettered={len(dlq)} "
          f"retries={res.failed_attempts} reclaimed={res.reclaimed} stored_calls={stored}")
    print(f"workers={args.workers} wall={res.wall_s:.2f}s throughput={len(calls) / res.wall_s:.1f} calls/s "
          f"-> {len(calls) / res.wall_s * 86400:,.0f} calls/day at this rate")
    for m in dlq:
        print(f"  DLQ {m.fields.get('call_id')}: {m.fields.get('error')}")
    return 0 if len(dlq) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
