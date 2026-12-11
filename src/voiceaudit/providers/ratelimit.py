"""Token-bucket rate limiter per provider bucket, plus 429 backoff.

- rpm / tpm: token buckets that refill continuously; a request waits until both
  have room (estimated tokens up front, corrected with the real count after).
- rpd / tpd: daily budgets. When exhausted we raise BudgetExhausted instead of
  sleeping for hours; the pipeline then escalates or queues the call for later.
- 429: honour Retry-After if given, else exponential backoff with jitter; the
  limiter is paused for that long so other workers sharing it back off too.

Clock and sleep are injectable, so tests run instantly and deterministically.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError, RateLimitError

DAY_S = 86_400.0


class BudgetExhausted(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class TokenBucket:
    def __init__(self, capacity: float, per_s: float, now: float) -> None:
        self.capacity = capacity
        self.per_s = per_s
        self.level = capacity
        self.updated = now

    def _refill(self, now: float) -> None:
        self.level = min(self.capacity, self.level + (now - self.updated) * self.per_s)
        self.updated = now

    def wait_time(self, amount: float, now: float) -> float:
        self._refill(now)
        if amount > self.capacity:
            return math.inf
        return 0.0 if self.level >= amount else (amount - self.level) / self.per_s

    def take(self, amount: float, now: float) -> None:
        self._refill(now)
        self.level -= amount  # may go negative after a correction; later requests wait


class DailyBudget:
    def __init__(self, limit: int, now: float) -> None:
        self.limit = limit
        self.used = 0.0
        self.window_start = now

    def _roll(self, now: float) -> None:
        if now - self.window_start >= DAY_S:
            self.window_start, self.used = now, 0.0

    def fits(self, amount: float, now: float) -> bool:
        self._roll(now)
        return self.used + amount <= self.limit

    def add(self, amount: float, now: float) -> None:
        self._roll(now)
        self.used += amount


class RateLimiter:
    def __init__(self, rpm: int | None = None, rpd: int | None = None, tpm: int | None = None,
                 tpd: int | None = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.clock, self.sleep = clock, sleep
        now = clock()
        self.rpm = TokenBucket(rpm, rpm / 60.0, now) if rpm else None
        self.tpm = TokenBucket(tpm, tpm / 60.0, now) if tpm else None
        self.rpd = DailyBudget(rpd, now) if rpd else None
        self.tpd = DailyBudget(tpd, now) if tpd else None
        self.paused_until = 0.0
        self._lock = threading.Lock()

    def acquire(self, est_tokens: int) -> None:
        while True:
            with self._lock:
                now = self.clock()
                if self.rpd and not self.rpd.fits(1, now):
                    raise BudgetExhausted(f"daily request budget ({self.rpd.limit}) used up")
                if self.tpd and not self.tpd.fits(est_tokens, now):
                    raise BudgetExhausted(f"daily token budget ({self.tpd.limit}) used up")
                waits = [max(0.0, self.paused_until - now)]
                if self.rpm:
                    waits.append(self.rpm.wait_time(1, now))
                if self.tpm:
                    waits.append(self.tpm.wait_time(est_tokens, now))
                wait = max(waits)
                if math.isinf(wait):
                    raise ProviderError(f"request of ~{est_tokens} tokens exceeds the per-minute token limit",
                                        retryable=False)
                if wait <= 0:
                    if self.rpm:
                        self.rpm.take(1, now)
                    if self.tpm:
                        self.tpm.take(est_tokens, now)
                    if self.rpd:
                        self.rpd.add(1, now)
                    if self.tpd:
                        self.tpd.add(est_tokens, now)
                    return
            self.sleep(wait)

    def settle(self, est_tokens: int, actual_tokens: int) -> None:
        """Correct token buckets once the real usage is known."""
        delta = actual_tokens - est_tokens
        if not delta:
            return
        with self._lock:
            now = self.clock()
            if self.tpm:
                self.tpm.take(delta, now)
            if self.tpd:
                self.tpd.add(delta, now)

    def pause(self, seconds: float) -> None:
        with self._lock:
            self.paused_until = max(self.paused_until, self.clock() + seconds)


def estimate_tokens(request: LLMRequest) -> int:
    return (len(request.system) + len(request.user)) // 4 + request.max_tokens


class RateLimitedProvider(Provider):
    """Wraps a provider: waits for the limiter, retries 429s with backoff."""

    def __init__(self, inner: Provider, limiter: RateLimiter, max_retries: int = 4,
                 base_delay_s: float = 1.0, max_delay_s: float = 60.0, seed: int = 0) -> None:
        super().__init__(inner.model)
        self.inner = inner
        self.name = inner.name
        self.limiter = limiter
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self._rng = random.Random(seed)
        self.retries = 0

    def backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.max_delay_s)
        raw = min(self.max_delay_s, self.base_delay_s * 2 ** attempt)
        return raw * (0.5 + self._rng.random() / 2)

    def complete(self, request: LLMRequest) -> LLMResponse:
        est = estimate_tokens(request)
        last: RateLimitError | None = None
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire(est)
            try:
                response = self.inner.complete(request)
            except RateLimitError as e:
                last = e
                self.retries += 1
                self.limiter.pause(self.backoff(attempt, e.retry_after_s))
                continue
            self.limiter.settle(est, response.total_tokens or est)
            return response
        raise RateLimitError(f"still rate limited after {self.max_retries} retries: {last}")
