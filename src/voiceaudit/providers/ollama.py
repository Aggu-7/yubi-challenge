"""Local Llama 3.1 8B through Ollama (Layer 1). No keys, no rate limits.

Setup: install Ollama, then `ollama pull llama3.1:8b`. Host from OLLAMA_HOST
(default http://localhost:11434).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import urllib.request

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError, post_json

DEFAULT_MODEL = "llama3.1:8b"

log = logging.getLogger(__name__)

CPU_WARNING = (
    "Ollama is running {model} on the CPU ({share:.0%} of it in GPU memory). Expect minutes per request "
    "and 15-20 min per call. Without a GPU, use config/live_groq_l1.yaml (Layer 1 on Groq) instead."
)


def gpu_share(models: list[dict], model: str) -> float | None:
    """Fraction of `model` held in GPU memory, from Ollama's /api/ps; None if it is not loaded."""
    for m in models:
        if m.get("name") == model or m.get("model") == model:
            size = m.get("size") or 0
            return (m.get("size_vram") or 0) / size if size else None
    return None


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, model: str = DEFAULT_MODEL, host: str | None = None, timeout_s: float = 600.0) -> None:
        super().__init__(model)
        host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not host.startswith("http"):
            host = f"http://{host}"
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s
        self._device_checked = False
        self._lock = threading.Lock()
        self.on_cpu: bool | None = None

    def check_device(self) -> bool | None:
        """Ask Ollama where the model is loaded; warn once if it is (mostly) on the CPU."""
        try:
            req = urllib.request.Request(f"{self.host}/api/ps", headers={"User-Agent": "voiceaudit/0.1"})
            with urllib.request.urlopen(req, timeout=5) as r:
                share = gpu_share(json.load(r).get("models", []), self.model)
        except Exception:  # noqa: BLE001 - a diagnostics probe must never break a run
            return None
        if share is None:
            return None
        self.on_cpu = share < 0.5
        if self.on_cpu:
            msg = CPU_WARNING.format(model=self.model, share=share)
            log.warning(msg)
        return self.on_cpu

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
        with self._lock:
            first, self._device_checked = not self._device_checked, True
        if first:
            self.check_device()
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
