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

import logging
import dataclasses
import math
import random
import threading
import time
from collections.abc import Callable

from voiceaudit.providers.base import (DailyLimitError, LLMRequest, LLMResponse, Provider, ProviderError,
                                       RateLimitError)

DAY_S = 86_400.0
MIN_REASONING_TOKENS = 512  # below this gpt-oss tends to return empty JSON (see audit log)
FIT_MARGIN_TOKENS = 300     # our chars/4 prompt estimate is rough; leave slack under the cap
LONG_WAIT_S = 30.0  # waits longer than this are logged, so a throttled run never looks frozen

log = logging.getLogger("voiceaudit.llm")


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
        self.blocked_until = 0.0  # set when the API reports its daily quota used up
        self._lock = threading.Lock()

    def acquire(self, est_tokens: int) -> float:
        """Block until the request fits; return the seconds spent waiting."""
        waited = 0.0
        while True:
            with self._lock:
                now = self.clock()
                if now < self.blocked_until:
                    raise BudgetExhausted(f"provider daily quota used up for {self.blocked_until - now:.0f}s more")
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
                    return waited
            self.sleep(wait)
            waited += wait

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

    def block(self, seconds: float) -> None:
        with self._lock:
            self.blocked_until = max(self.blocked_until, self.clock() + seconds)

    def pause(self, seconds: float) -> None:
        with self._lock:
            self.paused_until = max(self.paused_until, self.clock() + seconds)


def estimate_tokens(request: LLMRequest, extra_completion: int = 0) -> int:
    return (len(request.system) + len(request.user)) // 4 + request.max_tokens + extra_completion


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

    def extra_completion_tokens(self, request: LLMRequest) -> int:
        return self.inner.extra_completion_tokens(request)

    def max_request_tokens(self) -> int | None:
        if self.limiter.tpm is None:
            return self.inner.max_request_tokens()
        return int(self.limiter.tpm.capacity) - FIT_MARGIN_TOKENS

    def fit(self, request: LLMRequest) -> LLMRequest:
        """Shrink the reasoning budget so one request fits the per-minute token cap, or fail fast:
        a request over the cap is rejected by the API every time, so waiting or retrying is useless."""
        cap = self.limiter.tpm.capacity if self.limiter.tpm else None
        extra = self.inner.extra_completion_tokens(request)
        if cap is None or estimate_tokens(request, extra) <= cap - FIT_MARGIN_TOKENS:
            return request
        room = cap - FIT_MARGIN_TOKENS - estimate_tokens(request)
        if extra and room >= MIN_REASONING_TOKENS:
            log.warning("%s:%s request ~%d tokens > %d/min cap: reasoning budget cut %d -> %d", self.name,
                        self.model, estimate_tokens(request, extra), cap, extra, room)
            return dataclasses.replace(request, reasoning_tokens=int(room))
        raise ProviderError(f"request of ~{estimate_tokens(request, extra)} tokens cannot fit the "
                            f"{cap:.0f}/min token limit", retryable=False)

    def complete(self, request: LLMRequest) -> LLMResponse:
        tag = f"{self.name}:{self.model}"
        try:
            request = self.fit(request)
        except ProviderError as e:
            log.warning("%s refused before sending: %s", tag, e)
            raise
        est = estimate_tokens(request, self.inner.extra_completion_tokens(request))
        last: RateLimitError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                waited = self.limiter.acquire(est)
            except ProviderError as e:
                log.warning("%s refused before sending: %s", tag, e)
                raise
            if waited > LONG_WAIT_S:
                log.warning("%s waited %.0fs for the rate limiter", tag, waited)
            try:
                response = self.inner.complete(request)
            except RateLimitError as e:
                last = e
                self.retries += 1
                delay = self.backoff(attempt, e.retry_after_s)
                log.warning("%s HTTP 429, backing off %.0fs (retry %d/%d): %s", tag, delay, attempt + 1,
                            self.max_retries, str(e)[:160])
                self.limiter.pause(delay)
                continue
            except DailyLimitError as e:
                block = e.retry_in_s or 3600.0
                log.warning("%s daily quota used up; refusing it for %.0f min: %s", tag, block / 60, str(e)[:200])
                self.limiter.block(block)
                raise
            except ProviderError as e:
                log.warning("%s failed: %s", tag, e)
                raise
            self.limiter.settle(est, response.total_tokens or est)
            log.info("%s ok %d tokens %.1fs", tag, response.total_tokens or 0,
                     (response.latency_ms or 0) / 1000)
            return response
        raise RateLimitError(f"still rate limited after {self.max_retries} retries: {last}")
