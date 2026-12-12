"""Groq (OpenAI-compatible chat API): gpt-oss-20b for Layer 2, gpt-oss-120b for Layer 3.

Key from GROQ_API_KEY (environment or .env). Never logged, never committed.
"""

from __future__ import annotations

import os

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError, post_json

API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"


REASONING_EFFORT = "low"
REASONING_HEADROOM_TOKENS = 2048


def is_reasoning_model(model: str) -> bool:
    return "gpt-oss" in model.lower()


class GroqProvider(Provider):
    name = "groq"

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, url: str = API_URL,
                 timeout_s: float = 60.0) -> None:
        super().__init__(model)
        self._key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.url = url
        self.timeout_s = timeout_s

    def extra_completion_tokens(self, request: LLMRequest) -> int:
        if not is_reasoning_model(self.model):
            return 0
        return REASONING_HEADROOM_TOKENS if request.reasoning_tokens is None else request.reasoning_tokens

    def complete(self, request: LLMRequest) -> LLMResponse:  # noqa: C901
        if not self._key:
            raise ProviderError("GROQ_API_KEY is not set (put it in .env)", retryable=False)
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": request.system},
                         {"role": "user", "content": request.user}],
            "temperature": request.temperature,
            "max_completion_tokens": request.max_tokens,
        }
        if is_reasoning_model(self.model):
            # gpt-oss writes hidden reasoning that counts against max_completion_tokens; with only
            # the answer's budget the JSON came back empty (HTTP 400 json_validate_failed)
            payload["reasoning_effort"] = REASONING_EFFORT
            payload["max_completion_tokens"] = request.max_tokens + self.extra_completion_tokens(request)
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if request.seed is not None:
            payload["seed"] = request.seed
        body, latency_ms = post_json(self.url, payload, {"Authorization": f"Bearer {self._key}"}, self.timeout_s)
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected Groq response shape: {str(body)[:200]}", retryable=True) from e
        usage = body.get("usage") or {}
        return LLMResponse(text=text, provider=self.name, model=self.model,
                           prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                           completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                           latency_ms=latency_ms)
