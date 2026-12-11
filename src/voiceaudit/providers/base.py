"""Common provider interface. Every LLM backend turns an LLMRequest into an LLMResponse."""

from __future__ import annotations

import json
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

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"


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
