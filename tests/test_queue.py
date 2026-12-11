"""Queue invariants: no call lost, none counted twice, crashed work reclaimed, failures dead-lettered."""

import os
import random
import threading
import time

import pytest

from voiceaudit.config import load_config
from voiceaudit.pipeline import Pipeline
from voiceaudit.policy import REPO_ROOT, load_calls, load_policy
from voiceaudit.queue import MemoryStream, QueueConfig, RedisStream, Worker, enqueue, requeue_dead_letters, run_pool
from voiceaudit.store import Store


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture(scope="module")
def policy():
    return load_policy()


@pytest.fixture(scope="module")
def pipeline(policy):
    return Pipeline(policy, load_config())


@pytest.fixture(scope="module")
def calls():
    return load_calls(REPO_ROOT / "data" / "samples" / "calls")


class Flaky:
    """Pipeline proxy that fails chosen calls (always, or the first k attempts) or at random."""

    def __init__(self, inner, always=(), first_k=None, p_fail=0.0, seed=0):
        self.inner, self.policy = inner, inner.policy
        self.always, self.first_k = set(always), dict(first_k or {})
        self.p_fail, self.rng, self.lock = p_fail, random.Random(seed), threading.Lock()
        self.attempts: dict[str, int] = {}

    def audit(self, call):
        with self.lock:
            n = self.attempts[call.call_id] = self.attempts.get(call.call_id, 0) + 1
            roll = self.rng.random()
        if call.call_id in self.always or n <= self.first_k.get(call.call_id, 0) or roll < self.p_fail:
            raise RuntimeError(f"injected failure on {call.call_id} attempt {n}")
        return self.inner.audit(call)


def stored_ids(store, policy):
    with store._lock:
        return [r[0] for r in store.conn.execute("SELECT call_id FROM calls WHERE policy_version=?",
                                                 (policy.version,))]


def dlq_ids(backend, cfg):
    return [m.fields["call_id"] for m in backend.entries(cfg.dlq)]


# --- backend semantics ---------------------------------------------------------------


def test_each_new_message_goes_to_one_consumer():
    b, cfg = MemoryStream(), QueueConfig()
    b.ensure_group(cfg.stream, cfg.group)
    ids = [b.add(cfg.stream, {"n": str(i)}) for i in range(10)]
    got = b.read(cfg.stream, cfg.group, "a", 4) + b.read(cfg.stream, cfg.group, "b", 100)
    assert [m.id for m in got] == ids and all(m.deliveries == 1 for m in got)
    assert b.read(cfg.stream, cfg.group, "c", 10) == []
    assert b.backlog(cfg.stream, cfg.group).pending == 10


def test_claim_respects_idle_time_and_counts_deliveries():
    clock = Clock()
    b, cfg = MemoryStream(clock), QueueConfig()
    b.ensure_group(cfg.stream, cfg.group)
    b.add(cfg.stream, {"n": "1"})
    b.read(cfg.stream, cfg.group, "a", 1)
    clock.t = 0.5
    assert b.claim_stale(cfg.stream, cfg.group, "b", 1000, 10) == []
    clock.t = 1.0
    [m] = b.claim_stale(cfg.stream, cfg.group, "b", 1000, 10)
    assert m.deliveries == 2
    assert b.claim_stale(cfg.stream, cfg.group, "c", 1000, 10) == []  # idle clock restarted by the claim
    b.ack(cfg.stream, cfg.group, m.id)
    assert b.backlog(cfg.stream, cfg.group).drained


def test_blocking_read_wakes_on_add():
    b, cfg = MemoryStream(), QueueConfig()
    b.ensure_group(cfg.stream, cfg.group)
    threading.Timer(0.05, lambda: b.add(cfg.stream, {"n": "1"})).start()
    assert len(b.read(cfg.stream, cfg.group, "a", 1, block_ms=2000)) == 1


# --- invariants -------------------------------------------------------------------------


def test_pool_audits_every_call_exactly_once(policy, pipeline, calls):
    b, store, cfg = MemoryStream(), Store(), QueueConfig(block_ms=50)
    enqueue(b, calls, cfg)
    res = run_pool(b, pipeline, store, n_workers=4, cfg=cfg, timeout_s=60)
    ids = stored_ids(store, policy)
    assert sorted(ids) == sorted(c.call_id for c in calls)
    assert res.processed == len(calls) and res.dead_lettered == 0
    assert b.backlog(cfg.stream, cfg.group).drained


def test_crashed_worker_messages_are_reclaimed(policy, pipeline, calls):
    clock = Clock()
    b, store, cfg = MemoryStream(clock), Store(), QueueConfig(min_idle_ms=1000, batch=5, block_ms=0)
    enqueue(b, calls, cfg)
    dead = Worker("dies", b, pipeline, store, cfg)
    taken = dead.poll(block_ms=0)  # takes 5 messages, then crashes before handling them
    assert len(taken) == 5
    survivor = Worker("survivor", b, pipeline, store, cfg)
    while survivor.step(block_ms=0):
        pass
    assert b.backlog(cfg.stream, cfg.group).pending == 5  # not yet idle long enough to steal
    clock.t = 2.0
    while survivor.step(block_ms=0):
        pass
    assert survivor.stats.reclaimed == 5
    assert sorted(stored_ids(store, policy)) == sorted(c.call_id for c in calls)
    assert b.backlog(cfg.stream, cfg.group).drained


def test_redelivery_after_save_is_not_counted_twice(policy, pipeline, calls):
    """Crash between store.save and ack: the call is audited again but stored once."""
    clock = Clock()
    b, store, cfg = MemoryStream(clock), Store(), QueueConfig(min_idle_ms=1000, batch=1, block_ms=0)
    enqueue(b, calls[:3], cfg)
    w = Worker("w", b, pipeline, store, cfg)
    [m] = w.poll(block_ms=0)
    from voiceaudit.models import Call

    report = pipeline.audit(Call.model_validate_json(m.fields["call"]))
    store.save(report, w._severities, w._critical)  # saved ... then the worker dies before XACK
    before = store.violations_per_1k(policy.version)
    clock.t = 5.0
    while w.step(block_ms=0):
        pass
    assert w.stats.reclaimed == 1
    assert sorted(stored_ids(store, policy)) == sorted(c.call_id for c in calls[:3])
    single = Store()
    single.save(report, w._severities, w._critical)
    assert {k: v["count"] for k, v in single.violations_per_1k(policy.version).items()} == \
        {k: v["count"] for k, v in before.items()}
    with store._lock:
        dup = store.conn.execute("SELECT COUNT(*) FROM verdicts GROUP BY call_id, rule_id, policy_version "
                                 "HAVING COUNT(*) > 1").fetchall()
    assert dup == []


def test_transient_failure_is_retried_then_succeeds(policy, pipeline, calls):
    clock = Clock()
    flaky = Flaky(pipeline, first_k={calls[0].call_id: 2})
    b, store, cfg = MemoryStream(clock), Store(), QueueConfig(min_idle_ms=100, max_deliveries=3, block_ms=0)
    enqueue(b, calls, cfg)
    w = Worker("w", b, flaky, store, cfg)
    for _ in range(10):
        w.step(block_ms=0)
        clock.t += 1
    assert flaky.attempts[calls[0].call_id] == 3
    assert sorted(stored_ids(store, policy)) == sorted(c.call_id for c in calls)
    assert dlq_ids(b, cfg) == [] and b.backlog(cfg.stream, cfg.group).drained


def test_permanent_failure_goes_to_dlq_after_max_deliveries(policy, pipeline, calls):
    clock = Clock()
    bad = calls[1].call_id
    flaky = Flaky(pipeline, always={bad})
    b, store, cfg = MemoryStream(clock), Store(), QueueConfig(min_idle_ms=100, max_deliveries=3, block_ms=0)
    enqueue(b, calls, cfg)
    w = Worker("w", b, flaky, store, cfg)
    for _ in range(10):
        w.step(block_ms=0)
        clock.t += 1
    assert flaky.attempts[bad] == 3
    assert dlq_ids(b, cfg) == [bad]
    [dead] = b.entries(cfg.dlq)
    assert "injected failure" in dead.fields["error"] and dead.fields["deliveries"] == "3"
    assert bad not in stored_ids(store, policy)
    assert b.backlog(cfg.stream, cfg.group).drained


def test_unparseable_payload_dead_letters_immediately():
    b, cfg = MemoryStream(), QueueConfig(block_ms=0)
    b.ensure_group(cfg.stream, cfg.group)
    b.add(cfg.stream, {"call_id": "junk", "call": "{not json"})
    w = Worker("w", b, Pipeline(load_policy(), load_config()), Store(), cfg)
    w.step(block_ms=0)
    assert dlq_ids(b, cfg) == ["junk"] and w.stats.failed_attempts == 0
    assert b.backlog(cfg.stream, cfg.group).drained


def test_requeued_dead_letters_are_processed(policy, pipeline, calls):
    clock = Clock()
    flaky = Flaky(pipeline, always={calls[0].call_id})
    b, store, cfg = MemoryStream(clock), Store(), QueueConfig(min_idle_ms=10, max_deliveries=1, block_ms=0)
    enqueue(b, calls[:2], cfg)
    w = Worker("w", b, flaky, store, cfg)
    w.step(block_ms=0)
    assert dlq_ids(b, cfg) == [calls[0].call_id]
    flaky.always.clear()  # "the bug is fixed" / "quota reset"
    assert requeue_dead_letters(b, cfg) == 1 and b.entries(cfg.dlq) == []
    while w.step(block_ms=0):
        pass
    assert sorted(stored_ids(store, policy)) == sorted(c.call_id for c in calls[:2])


@pytest.mark.parametrize("seed", range(6))
def test_random_faults_never_lose_or_duplicate_calls(policy, pipeline, calls, seed):
    """Invariant under random failures and many workers: every call ends stored or in the DLQ, never both,
    never missing, never stored twice."""
    many = [c.model_copy(update={"metadata": c.metadata.model_copy(update={"call_id": f"{c.call_id}-{k}"})})
            for k in range(4) for c in calls]
    flaky = Flaky(pipeline, p_fail=0.3, seed=seed)
    b, store = MemoryStream(), Store()
    cfg = QueueConfig(min_idle_ms=150, max_deliveries=3, batch=4, block_ms=20)
    enqueue(b, many, cfg)
    run_pool(b, flaky, store, n_workers=4, cfg=cfg, timeout_s=60)
    stored, dead = stored_ids(store, policy), dlq_ids(b, cfg)
    want = sorted(c.call_id for c in many)
    assert len(stored) == len(set(stored))
    assert not set(stored) & set(dead)
    assert sorted(set(stored) | set(dead)) == want
    assert b.backlog(cfg.stream, cfg.group).drained


# --- real Redis (skipped unless REDIS_URL points at a running server) --------------------


def _redis_or_skip():
    url = os.environ.get("REDIS_URL")
    if not url:
        pytest.skip("REDIS_URL not set")
    try:
        backend = RedisStream(url)
        backend.r.ping()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Redis not reachable: {e}")
    return backend


def test_redis_backend_end_to_end(policy, pipeline, calls):
    b = _redis_or_skip()
    suffix = os.urandom(4).hex()
    cfg = QueueConfig(stream=f"test:{suffix}", dlq=f"test:{suffix}:dlq", block_ms=50, min_idle_ms=200)
    try:
        store = Store()
        enqueue(b, calls, cfg)
        res = run_pool(b, Flaky(pipeline, first_k={calls[0].call_id: 1}), store, 3, cfg, timeout_s=60)
        assert sorted(stored_ids(store, policy)) == sorted(c.call_id for c in calls)
        assert res.reclaimed >= 1
    finally:
        b.r.delete(cfg.stream, cfg.dlq)


class Slow:
    def __init__(self, inner, seconds):
        self.inner, self.policy, self.seconds = inner, inner.policy, seconds

    def audit(self, call):
        time.sleep(self.seconds)
        return self.inner.audit(call)


def test_lease_keeps_a_slow_audit_from_being_stolen(policy, pipeline, calls):
    """An audit 3x longer than min_idle is not reclaimed while its worker is alive."""
    b, store = MemoryStream(), Store()
    cfg = QueueConfig(min_idle_ms=100, batch=1, block_ms=0)
    enqueue(b, calls[:1], cfg)
    slow = Worker("slow", b, Slow(pipeline, 0.3), store, cfg)
    thief = Worker("thief", b, pipeline, store, cfg)
    [m] = slow.poll(block_ms=0)
    t = threading.Thread(target=slow.handle, args=(m,))
    t.start()
    stolen = 0
    while t.is_alive():
        stolen += len(thief.poll(block_ms=0))
        time.sleep(0.005)  # a real worker blocks between reads; a hot loop starves the heartbeat
    t.join()
    assert stolen == 0 and slow.stats.processed == 1 and slow.stats.lost_leases == 0
    assert b.backlog(cfg.stream, cfg.group).drained
