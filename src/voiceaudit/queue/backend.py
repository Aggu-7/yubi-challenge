"""Stream backends with Redis Streams consumer-group semantics.

Two backends share one small interface:

- ``MemoryStream``: in-process, thread-safe, injectable clock. Used by tests and by
  the one-command run (no Redis server needed).
- ``RedisStream``: the real thing (XADD / XREADGROUP / XACK / XAUTOCLAIM / XPENDING).

Semantics both follow (at-least-once delivery):

- ``read`` hands each new message to exactly one consumer and records it as pending
  for that consumer, with a delivery count of 1.
- A message stays pending until ``ack``. If its consumer dies, ``claim_stale``
  lets another consumer take it once it has been idle for ``min_idle_ms``; each
  claim increases the delivery count.
- Nothing is ever deleted by the backend: an unacked message is always either
  pending or claimable.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Message:
    id: str
    fields: dict[str, str]
    deliveries: int = 1


@dataclass(frozen=True)
class Backlog:
    undelivered: int  # never handed to any consumer
    pending: int      # delivered, not yet acked

    @property
    def drained(self) -> bool:
        return self.undelivered == 0 and self.pending == 0


class StreamBackend(ABC):
    @abstractmethod
    def ensure_group(self, stream: str, group: str) -> None: ...

    @abstractmethod
    def add(self, stream: str, fields: dict[str, str]) -> str: ...

    def add_many(self, stream: str, items: list[dict[str, str]]) -> list[str]:
        """Append several messages in order. Backends with a network hop batch the round trips."""
        return [self.add(stream, f) for f in items]

    @abstractmethod
    def read(self, stream: str, group: str, consumer: str, count: int, block_ms: int = 0) -> list[Message]: ...

    @abstractmethod
    def claim_stale(self, stream: str, group: str, consumer: str, min_idle_ms: int, count: int) -> list[Message]: ...

    @abstractmethod
    def touch(self, stream: str, group: str, consumer: str, msg_id: str) -> bool:
        """Heartbeat: reset the idle time of a message this consumer still owns. False if it was taken."""

    @abstractmethod
    def ack(self, stream: str, group: str, msg_id: str) -> None: ...

    @abstractmethod
    def backlog(self, stream: str, group: str) -> Backlog: ...

    @abstractmethod
    def entries(self, stream: str) -> list[Message]: ...

    @abstractmethod
    def delete(self, stream: str, msg_id: str) -> None: ...


# --- in-memory -----------------------------------------------------------------------


@dataclass
class _Pending:
    consumer: str
    delivered_at: float
    deliveries: int


@dataclass
class _Group:
    next_index: int = 0
    pending: dict[str, _Pending] = field(default_factory=dict)


@dataclass
class _Stream:
    ids: list[str] = field(default_factory=list)
    data: dict[str, dict[str, str]] = field(default_factory=dict)
    groups: dict[str, _Group] = field(default_factory=dict)
    seq: int = 0


class MemoryStream(StreamBackend):
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self._streams: dict[str, _Stream] = {}
        self._cond = threading.Condition()

    def _s(self, stream: str) -> _Stream:
        return self._streams.setdefault(stream, _Stream())

    def ensure_group(self, stream: str, group: str) -> None:
        with self._cond:
            self._s(stream).groups.setdefault(group, _Group())

    def add(self, stream: str, fields: dict[str, str]) -> str:
        with self._cond:
            s = self._s(stream)
            s.seq += 1
            msg_id = f"{s.seq}-0"
            s.ids.append(msg_id)
            s.data[msg_id] = dict(fields)
            self._cond.notify_all()
            return msg_id

    def read(self, stream: str, group: str, consumer: str, count: int, block_ms: int = 0) -> list[Message]:
        deadline = time.monotonic() + block_ms / 1000
        with self._cond:
            s = self._s(stream)
            g = s.groups[group]
            while g.next_index >= len(s.ids):
                left = deadline - time.monotonic()
                if left <= 0:
                    return []
                self._cond.wait(left)
            out = []
            while g.next_index < len(s.ids) and len(out) < count:
                msg_id = s.ids[g.next_index]
                g.next_index += 1
                if msg_id not in s.data:  # deleted before delivery
                    continue
                g.pending[msg_id] = _Pending(consumer, self.clock(), 1)
                out.append(Message(msg_id, dict(s.data[msg_id]), 1))
            return out

    def claim_stale(self, stream: str, group: str, consumer: str, min_idle_ms: int, count: int) -> list[Message]:
        with self._cond:
            s = self._s(stream)
            g = s.groups[group]
            now = self.clock()
            out = []
            for msg_id in sorted(g.pending, key=lambda i: int(i.split("-")[0])):
                if len(out) >= count:
                    break
                p = g.pending[msg_id]
                if (now - p.delivered_at) * 1000 >= min_idle_ms:
                    p.consumer, p.delivered_at, p.deliveries = consumer, now, p.deliveries + 1
                    out.append(Message(msg_id, dict(s.data[msg_id]), p.deliveries))
            return out

    def touch(self, stream: str, group: str, consumer: str, msg_id: str) -> bool:
        with self._cond:
            p = self._s(stream).groups[group].pending.get(msg_id)
            if p is None or p.consumer != consumer:
                return False
            p.delivered_at = self.clock()
            return True

    def ack(self, stream: str, group: str, msg_id: str) -> None:
        with self._cond:
            self._s(stream).groups[group].pending.pop(msg_id, None)

    def backlog(self, stream: str, group: str) -> Backlog:
        with self._cond:
            s = self._s(stream)
            g = s.groups[group]
            undelivered = sum(1 for i in s.ids[g.next_index:] if i in s.data)
            return Backlog(undelivered, len(g.pending))

    def entries(self, stream: str) -> list[Message]:
        with self._cond:
            s = self._s(stream)
            return [Message(i, dict(s.data[i])) for i in s.ids if i in s.data]

    def delete(self, stream: str, msg_id: str) -> None:
        with self._cond:
            s = self._s(stream)
            s.data.pop(msg_id, None)
            for g in s.groups.values():
                g.pending.pop(msg_id, None)


# --- Redis -----------------------------------------------------------------------------


class RedisStream(StreamBackend):
    """Redis Streams backend. Needs Redis >= 7 (XAUTOCLAIM, XINFO GROUPS lag)."""

    def __init__(self, url: str = "redis://localhost:6379/0", client=None) -> None:
        if client is None:
            import redis  # lazy: only needed when this backend is chosen

            client = redis.Redis.from_url(url, decode_responses=True)
        self.r = client

    def ensure_group(self, stream: str, group: str) -> None:
        import redis

        try:
            self.r.xgroup_create(stream, group, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    def add(self, stream: str, fields: dict[str, str]) -> str:
        return self.r.xadd(stream, fields)

    def add_many(self, stream: str, items: list[dict[str, str]], batch: int = 500) -> list[str]:
        # one round trip per batch instead of per message (a 100k enqueue went from ~45 min to seconds)
        ids: list[str] = []
        for i in range(0, len(items), batch):
            pipe = self.r.pipeline(transaction=False)
            for f in items[i:i + batch]:
                pipe.xadd(stream, f)
            ids.extend(pipe.execute())
        return ids

    def read(self, stream: str, group: str, consumer: str, count: int, block_ms: int = 0) -> list[Message]:
        resp = self.r.xreadgroup(group, consumer, {stream: ">"}, count=count, block=block_ms or None)
        return [Message(i, f, 1) for _, msgs in (resp or []) for i, f in msgs if f is not None]

    def claim_stale(self, stream: str, group: str, consumer: str, min_idle_ms: int, count: int) -> list[Message]:
        _, msgs, *_ = self.r.xautoclaim(stream, group, consumer, min_idle_time=min_idle_ms,
                                        start_id="0-0", count=count)
        out = []
        for msg_id, f in msgs:
            info = self.r.xpending_range(stream, group, min=msg_id, max=msg_id, count=1)
            out.append(Message(msg_id, f, int(info[0]["times_delivered"]) if info else 1))
        return out

    def touch(self, stream: str, group: str, consumer: str, msg_id: str) -> bool:
        info = self.r.xpending_range(stream, group, min=msg_id, max=msg_id, count=1)
        if not info or info[0]["consumer"] != consumer:
            return False
        # XCLAIM to ourselves with JUSTID resets idle time without bumping the delivery count
        self.r.xclaim(stream, group, consumer, min_idle_time=0, message_ids=[msg_id], justid=True)
        return True

    def ack(self, stream: str, group: str, msg_id: str) -> None:
        self.r.xack(stream, group, msg_id)

    def backlog(self, stream: str, group: str) -> Backlog:
        for g in self.r.xinfo_groups(stream):
            if g["name"] == group:
                return Backlog(int(g.get("lag") or 0), int(g["pending"]))
        raise KeyError(group)

    def entries(self, stream: str) -> list[Message]:
        return [Message(i, f) for i, f in self.r.xrange(stream)]

    def delete(self, stream: str, msg_id: str) -> None:
        self.r.xdel(stream, msg_id)
