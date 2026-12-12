"""Common provider interface. Every LLM backend turns an LLMRequest into an LLMResponse."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMRequest:
    system: str
    user: str
    temperature: float = 0.0
    max_tokens: int = 2048
    json_mode: bool = True
    seed: int | None = None
    # hidden-reasoning budget on top of max_tokens (reasoning models only); None = provider default
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ProviderError(RuntimeError):
    """A failed call. `retryable` says whether trying again later can help."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class RateLimitError(ProviderError):
    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message, retryable=True)
        self.retry_after_s = retry_after_s


class Provider(ABC):
    name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse: ...

    def extra_completion_tokens(self, request: LLMRequest) -> int:
        """Completion tokens the provider adds on top of request.max_tokens (e.g. reasoning headroom).
        The rate limiter counts them: Groq charges max_completion_tokens against the per-minute cap."""
        return 0

    def max_request_tokens(self) -> int | None:
        """Largest single request (prompt + completion budget) this provider accepts; None = no cap."""
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"


class DailyLimitError(ProviderError):
    """The provider's daily quota is used up. `retry_in_s` is the provider's hint, if any."""

    def __init__(self, message: str, retry_in_s: float | None = None) -> None:
        super().__init__(message, retryable=False)
        self.retry_in_s = retry_in_s


def _parse_retry_in(detail: str) -> float | None:
    """Groq says e.g. 'Please try again in 17m53.52s' (also 1h2m3s, 45.1s)."""
    m = re.search(r"try again in ((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?)", detail)
    if not m or not m.group(1):
        return None
    parts = re.findall(r"([\d.]+)([hms])", m.group(1))
    return sum(float(v) * {"h": 3600, "m": 60, "s": 1}[u] for v, u in parts) or None


# generic client name: some API edges (Cloudflare 1010) block the default "Python-urllib" agent
USER_AGENT = "voiceaudit/0.1"


def post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None,
              timeout_s: float = 120.0) -> tuple[dict[str, Any], float]:
    """POST JSON with the standard library; map HTTP failures to ProviderError. Returns (body, latency_ms)."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **(headers or {})})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        if e.code == 429 and "request too large" in detail.lower():
            # a single request bigger than the per-minute token cap: retrying can never succeed
            raise ProviderError(f"request too large for the per-minute token limit: {detail}",
                                retryable=False) from e
        if e.code == 429 and ("per day" in detail.lower() or "(rpd)" in detail.lower()):
            # a daily quota (e.g. Groq TPD): backing off for seconds cannot help, fail fast
            raise DailyLimitError(f"daily limit reached: {detail}", _parse_retry_in(detail)) from e
        if e.code == 429:
            retry_after = e.headers.get("retry-after") if e.headers else None
            raise RateLimitError(f"429 from {url}: {detail}",
                                 float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else None) from e
        raise ProviderError(f"HTTP {e.code} from {url}: {detail}", retryable=e.code >= 500) from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ProviderError(f"cannot reach {url}: {e}", retryable=True) from e
    except json.JSONDecodeError as e:
        raise ProviderError(f"non-JSON body from {url}: {e}", retryable=True) from e
    return body, (time.perf_counter() - start) * 1000
