import pytest

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError, RateLimitError
from voiceaudit.providers.ratelimit import BudgetExhausted, RateLimitedProvider, RateLimiter, estimate_tokens


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def limiter(clock, **kw):
    return RateLimiter(clock=clock.now, sleep=clock.sleep, **kw)


def test_rpm_spaces_requests():
    clock = FakeClock()
    rl = limiter(clock, rpm=30)
    for _ in range(30):
        rl.acquire(10)
    assert clock.t == 0
    rl.acquire(10)  # 31st waits for one token: 60/30 = 2 s
    assert clock.t == pytest.approx(2.0)


def test_tpm_waits_for_tokens():
    clock = FakeClock()
    rl = limiter(clock, tpm=6000)
    rl.acquire(6000)
    rl.acquire(3000)  # refill 100 tok/s -> 30 s
    assert clock.t == pytest.approx(30.0)


def test_oversized_request_rejected():
    clock = FakeClock()
    with pytest.raises(ProviderError, match="per-minute"):
        limiter(clock, tpm=1000).acquire(5000)


def test_daily_budgets_raise_instead_of_sleeping_for_hours():
    clock = FakeClock()
    rl = limiter(clock, rpd=2, tpd=10_000)
    rl.acquire(100)
    rl.acquire(100)
    with pytest.raises(BudgetExhausted):
        rl.acquire(100)
    clock.t += 86_400  # next day
    rl.acquire(100)


def test_settle_corrects_token_usage():
    clock = FakeClock()
    rl = limiter(clock, tpm=6000, tpd=10_000)
    rl.acquire(1000)
    rl.settle(1000, 6000)  # used far more than estimated
    rl.acquire(1000)  # 6000 of 6000 used -> bucket at 0 -> 1000 tokens of refill at 100/s = 10 s
    assert clock.t == pytest.approx(10.0)
    assert rl.tpd.used == 7000


class Flaky(Provider):
    name = "flaky"

    def __init__(self, failures, retry_after=None):
        super().__init__("m")
        self.failures = failures
        self.retry_after = retry_after
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        if self.calls <= self.failures:
            raise RateLimitError("429", self.retry_after)
        return LLMResponse(text="{}", provider=self.name, model=self.model, prompt_tokens=50, completion_tokens=5)


REQ = LLMRequest(system="s", user="u" * 400, max_tokens=100)


def test_backoff_retries_429_then_succeeds():
    clock = FakeClock()
    inner = Flaky(failures=2)
    p = RateLimitedProvider(inner, limiter(clock, rpm=60), base_delay_s=1.0)
    assert p.complete(REQ).text == "{}"
    assert inner.calls == 3 and p.retries == 2
    assert clock.t > 0  # it actually waited


def test_retry_after_header_is_honoured():
    clock = FakeClock()
    p = RateLimitedProvider(Flaky(failures=1, retry_after=7), limiter(clock))
    p.complete(REQ)
    assert clock.t == pytest.approx(7.0)


def test_gives_up_after_max_retries():
    clock = FakeClock()
    p = RateLimitedProvider(Flaky(failures=10), limiter(clock), max_retries=2)
    with pytest.raises(RateLimitError, match="still rate limited"):
        p.complete(REQ)


def test_backoff_grows_exponentially_and_is_capped():
    p = RateLimitedProvider(Flaky(0), limiter(FakeClock()), base_delay_s=1.0, max_delay_s=10.0)
    delays = [p.backoff(a, None) for a in range(6)]
    assert delays[0] <= 1.0 and delays[3] >= 4.0 and max(delays) <= 10.0


def test_estimate_includes_output_budget():
    assert estimate_tokens(REQ) == (1 + 400) // 4 + 100
