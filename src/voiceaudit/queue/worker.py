"""Producer, workers and dead-letter queue.

Delivery is at-least-once; results are exactly-once because the store is
idempotent on (call_id, rule_id, policy_version). A call redelivered after a crash
between "saved" and "acked" overwrites its own rows instead of adding new ones.

A failing message is NOT acked: it stays pending and is retried when a worker
reclaims it after ``min_idle_ms`` (the same path that rescues messages of a crashed
worker). After ``max_deliveries`` attempts, or at once if the payload cannot be
parsed, it is copied to the dead-letter stream with the error and then acked.
A call is therefore always in exactly one place: queued, pending, stored or DLQ.

While a worker audits a message it holds a lease: a heartbeat resets the
message's idle time every ``min_idle_ms / 3``, so only a dead or stalled worker's
messages are reclaimed. A worker acks or dead-letters only while it still owns the
message, and a call that is already stored is never dead-lettered.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from contextlib import contextmanager
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from pydantic import ValidationError

from voiceaudit.models import Call, Severity
from voiceaudit.pipeline import Pipeline
from voiceaudit.queue.backend import Message, StreamBackend
from voiceaudit.store import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueueConfig:
    stream: str = "voiceaudit:calls"
    group: str = "auditors"
    dlq: str = "voiceaudit:calls:dlq"
    max_deliveries: int = 3
    min_idle_ms: int = 30_000
    batch: int = 8
    block_ms: int = 500


def enqueue(backend: StreamBackend, calls: Iterable[Call], cfg: QueueConfig = QueueConfig()) -> list[str]:
    backend.ensure_group(cfg.stream, cfg.group)
    return backend.add_many(cfg.stream, [{"call_id": c.call_id, "call": c.model_dump_json()} for c in calls])


@dataclass
class WorkerStats:
    processed: int = 0
    failed_attempts: int = 0
    dead_lettered: int = 0
    reclaimed: int = 0
    lost_leases: int = 0
    errors: Counter = field(default_factory=Counter)


class Worker:
    def __init__(self, name: str, backend: StreamBackend, pipeline: Pipeline, store: Store,
                 cfg: QueueConfig = QueueConfig()) -> None:
        self.name, self.backend, self.pipeline, self.store, self.cfg = name, backend, pipeline, store, cfg
        policy = pipeline.policy
        self._severities = {r.id: r.severity for r in policy.rules}
        self._critical = {r.id for r in policy.rules if r.severity is Severity.CRITICAL}
        self.stats = WorkerStats()
        backend.ensure_group(cfg.stream, cfg.group)

    def poll(self, block_ms: int | None = None) -> list[Message]:
        """Stale messages first (a crashed worker's or a failed attempt's), then new ones."""
        c = self.cfg
        msgs = self.backend.claim_stale(c.stream, c.group, self.name, c.min_idle_ms, c.batch)
        self.stats.reclaimed += len(msgs)
        if len(msgs) < c.batch:
            msgs += self.backend.read(c.stream, c.group, self.name, c.batch - len(msgs),
                                      c.block_ms if block_ms is None else block_ms)
        return msgs

    def step(self, block_ms: int | None = None) -> int:
        msgs = self.poll(block_ms)
        for m in msgs:
            self.handle(m)
        return len(msgs)

    def handle(self, m: Message) -> bool:
        c = self.cfg
        try:
            call = Call.model_validate_json(m.fields["call"])
        except (KeyError, ValidationError, ValueError) as e:
            self._dead_letter(m, f"unparseable payload: {type(e).__name__}: {e}")
            return False
        try:
            with self._lease(m):
                report = self.pipeline.audit(call)
                self.store.save(report, self._severities, self._critical)
        except Exception as e:  # noqa: BLE001 - any failure is retried, then dead-lettered
            self.stats.failed_attempts += 1
            self.stats.errors[type(e).__name__] += 1
            if m.deliveries < c.max_deliveries:
                log.warning("%s: %s attempt %d failed: %s", self.name, call.call_id, m.deliveries, e)
            elif self._still_mine(m):
                if self.store.has_call(call.call_id, self.pipeline.policy.version):
                    self.backend.ack(c.stream, c.group, m.id)  # another attempt already stored it
                else:
                    self._dead_letter(m, "".join(traceback.format_exception_only(e)).strip())
            return False
        if self._still_mine(m):
            self.backend.ack(c.stream, c.group, m.id)
        self.stats.processed += 1
        return True

    def _still_mine(self, m: Message) -> bool:
        if self.backend.touch(self.cfg.stream, self.cfg.group, self.name, m.id):
            return True
        self.stats.lost_leases += 1  # reclaimed while we stalled: the new owner finishes it
        log.warning("%s: lost lease on %s", self.name, m.fields.get("call_id"))
        return False

    @contextmanager
    def _lease(self, m: Message) -> Iterator[None]:
        c, stop = self.cfg, threading.Event()

        def beat() -> None:
            while not stop.wait(c.min_idle_ms / 3000):
                if not self.backend.touch(c.stream, c.group, self.name, m.id):
                    return

        t = threading.Thread(target=beat, name=f"{self.name}-lease", daemon=True)
        t.start()
        try:
            yield
        finally:
            stop.set()
            t.join()

    def _dead_letter(self, m: Message, error: str) -> None:
        c = self.cfg
        self.backend.add(c.dlq, {**m.fields, "error": error[:2000], "deliveries": str(m.deliveries),
                                 "worker": self.name, "source_id": m.id})
        self.backend.ack(c.stream, c.group, m.id)
        self.stats.dead_lettered += 1
        log.error("%s: %s dead-lettered after %d deliveries: %s", self.name, m.fields.get("call_id"),
                  m.deliveries, error)


def requeue_dead_letters(backend: StreamBackend, cfg: QueueConfig = QueueConfig()) -> int:
    """Move DLQ entries back onto the main stream (after a fix or a quota reset)."""
    backend.ensure_group(cfg.stream, cfg.group)
    moved = 0
    for m in backend.entries(cfg.dlq):
        backend.add(cfg.stream, {"call_id": m.fields.get("call_id", ""), "call": m.fields.get("call", "")})
        backend.delete(cfg.dlq, m.id)
        moved += 1
    return moved


@dataclass
class PoolResult:
    workers: list[Worker]
    wall_s: float

    @property
    def processed(self) -> int:
        return sum(w.stats.processed for w in self.workers)

    @property
    def dead_lettered(self) -> int:
        return sum(w.stats.dead_lettered for w in self.workers)

    @property
    def failed_attempts(self) -> int:
        return sum(w.stats.failed_attempts for w in self.workers)

    @property
    def reclaimed(self) -> int:
        return sum(w.stats.reclaimed for w in self.workers)


def run_pool(backend: StreamBackend, pipeline: Pipeline, store: Store, n_workers: int = 4,
             cfg: QueueConfig = QueueConfig(), timeout_s: float | None = None) -> PoolResult:
    """Run ``n_workers`` threads until the stream is drained (nothing queued, nothing pending)."""
    workers = [Worker(f"worker-{i}", backend, pipeline, store, cfg) for i in range(n_workers)]
    stop = threading.Event()
    started = time.perf_counter()

    def loop(w: Worker) -> None:
        while not stop.is_set():
            w.step(block_ms=min(cfg.block_ms, 200))

    threads = [threading.Thread(target=loop, args=(w,), name=w.name, daemon=True) for w in workers]
    for t in threads:
        t.start()
    try:
        while not backend.backlog(cfg.stream, cfg.group).drained:
            if timeout_s is not None and time.perf_counter() - started > timeout_s:
                raise TimeoutError(f"queue not drained after {timeout_s}s: {backend.backlog(cfg.stream, cfg.group)}")
            time.sleep(0.02)
    finally:
        stop.set()
        for t in threads:
            t.join()
    return PoolResult(workers, time.perf_counter() - started)
