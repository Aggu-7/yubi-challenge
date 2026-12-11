"""Google Gemini (free tier), used only as the Layer 3 tiebreaker.

Key from GEMINI_API_KEY (environment or .env), sent in a header, never in the URL.
"""

from __future__ import annotations

import os

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError, post_json

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-3.5-flash"


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, root: str = API_ROOT,
                 timeout_s: float = 60.0) -> None:
        super().__init__(model)
        self._key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.root = root.rstrip("/")
        self.timeout_s = timeout_s

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self._key:
            raise ProviderError("GEMINI_API_KEY is not set (put it in .env)", retryable=False)
        config: dict = {"temperature": request.temperature, "maxOutputTokens": request.max_tokens}
        if request.json_mode:
            config["responseMimeType"] = "application/json"
        if request.seed is not None:
            config["seed"] = request.seed
        payload = {
            "systemInstruction": {"parts": [{"text": request.system}]},
            "contents": [{"role": "user", "parts": [{"text": request.user}]}],
            "generationConfig": config,
        }
        body, latency_ms = post_json(f"{self.root}/{self.model}:generateContent", payload,
                                     {"x-goog-api-key": self._key}, self.timeout_s)
        try:
            parts = body["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected Gemini response shape: {str(body)[:200]}", retryable=True) from e
        usage = body.get("usageMetadata") or {}
        return LLMResponse(text=text, provider=self.name, model=self.model,
                           prompt_tokens=int(usage.get("promptTokenCount", 0) or 0),
                           completion_tokens=int(usage.get("candidatesTokenCount", 0) or 0),
                           latency_ms=latency_ms)
