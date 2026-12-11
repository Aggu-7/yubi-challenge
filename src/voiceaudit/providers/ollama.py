"""Local Llama 3.1 8B through Ollama (Layer 1). No keys, no rate limits.

Setup: install Ollama, then `ollama pull llama3.1:8b`. Host from OLLAMA_HOST
(default http://localhost:11434).
"""

from __future__ import annotations

import os

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError, post_json

DEFAULT_MODEL = "llama3.1:8b"


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, model: str = DEFAULT_MODEL, host: str | None = None, timeout_s: float = 180.0) -> None:
        super().__init__(model)
        host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not host.startswith("http"):
            host = f"http://{host}"
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s

    def complete(self, request: LLMRequest) -> LLMResponse:
        options: dict = {"temperature": request.temperature, "num_predict": request.max_tokens,
                         "num_ctx": 8192}
        if request.seed is not None:
            options["seed"] = request.seed
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "stream": False,
            "options": options,
        }
        if request.json_mode:
            payload["format"] = "json"
        try:
            body, latency_ms = post_json(f"{self.host}/api/chat", payload, timeout_s=self.timeout_s)
        except ProviderError as e:
            if "404" in str(e) and "not found" in str(e).lower():
                raise ProviderError(f"{e} (run: ollama pull {self.model})", retryable=False) from e
            raise
        try:
            text = body["message"]["content"]
        except (KeyError, TypeError) as e:
            raise ProviderError(f"unexpected Ollama response shape: {str(body)[:200]}", retryable=True) from e
        return LLMResponse(
            text=text, provider=self.name, model=self.model,
            prompt_tokens=int(body.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(body.get("eval_count", 0) or 0),
            latency_ms=latency_ms,
        )
