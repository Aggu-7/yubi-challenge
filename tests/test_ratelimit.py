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


class _OkProvider(Provider):
    name = "stub"

    def complete(self, request):
        return LLMResponse(text="{}", model=self.model, provider=self.name, prompt_tokens=5, completion_tokens=5)


def test_long_limiter_wait_is_logged_so_a_run_never_looks_frozen(caplog):
    clock = FakeClock()
    rl = limiter(clock, rpm=1)
    p = RateLimitedProvider(_OkProvider("m"), rl)
    req = LLMRequest(system="s", user="u", max_tokens=10)
    with caplog.at_level("INFO", logger="voiceaudit.llm"):
        p.complete(req)
        p.complete(req)  # waits 60 s for the next rpm token
    assert any("waited 60s" in r.getMessage() for r in caplog.records)
    assert sum("ok 10 tokens" in r.getMessage() for r in caplog.records) == 2


def test_budget_refusal_is_logged(caplog):
    clock = FakeClock()
    p = RateLimitedProvider(_OkProvider("m"), limiter(clock, rpd=1))
    req = LLMRequest(system="s", user="u", max_tokens=10)
    p.complete(req)
    with caplog.at_level("WARNING", logger="voiceaudit.llm"), pytest.raises(BudgetExhausted):
        p.complete(req)
    assert any("refused before sending" in r.getMessage() for r in caplog.records)


class _Reasoning(_OkProvider):
    """Adds 2,048 hidden-reasoning tokens unless the request sets its own budget (like Groq gpt-oss)."""

    def __init__(self, model):
        super().__init__(model)
        self.seen = []

    def extra_completion_tokens(self, request):
        return 2048 if request.reasoning_tokens is None else request.reasoning_tokens

    def complete(self, request):
        self.seen.append(request)
        return super().complete(request)


def test_reasoning_headroom_counts_toward_the_estimate():
    req = LLMRequest(system="", user="x" * 400, max_tokens=100)
    assert estimate_tokens(req, 2048) == estimate_tokens(req) + 2048


def test_request_over_tpm_cap_gets_a_smaller_reasoning_budget_not_endless_429s():
    clock = FakeClock()
    inner = _Reasoning("m")
    p = RateLimitedProvider(inner, limiter(clock, tpm=8000))
    req = LLMRequest(system="", user="x" * 4 * 5000, max_tokens=800)  # ~5,000 prompt + 800 + 2,048 > 8,000
    p.complete(req)
    sent = inner.seen[0]
    assert 512 <= sent.reasoning_tokens < 2048
    assert estimate_tokens(sent, sent.reasoning_tokens) <= 8000


def test_request_that_can_never_fit_fails_fast_without_sending():
    clock = FakeClock()
    inner = _Reasoning("m")
    p = RateLimitedProvider(inner, limiter(clock, tpm=8000))
    with pytest.raises(ProviderError) as e:
        p.complete(LLMRequest(system="", user="x" * 4 * 7500, max_tokens=800))
    assert not e.value.retryable and not inner.seen and clock.t == 0


def test_daily_quota_from_api_blocks_the_bucket_without_retrying():
    from voiceaudit.providers.base import DailyLimitError

    class Daily(_OkProvider):
        calls = 0

        def complete(self, request):
            Daily.calls += 1
            raise DailyLimitError("tokens per day", retry_in_s=600)

    clock = FakeClock()
    p = RateLimitedProvider(Daily("m"), limiter(clock, rpm=30))
    req = LLMRequest(system="s", user="u", max_tokens=10)
    with pytest.raises(DailyLimitError):
        p.complete(req)
    with pytest.raises(BudgetExhausted):  # second request is refused locally, never sent
        p.complete(req)
    assert Daily.calls == 1 and clock.t == 0
    clock.t = 601
    with pytest.raises(DailyLimitError):  # after the hint expires it tries again
        p.complete(req)
